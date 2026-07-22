"""RegulationCheck MCP Server — FastMCP implementation.

Doc 9 Section 9.3: Wraps all compliance tools with FastMCP so any MCP-compatible
client (Claude Desktop, another LangGraph agent, a CLI) can discover and call them.

FastMCP uses @mcp.tool() decorators — much cleaner than the raw Server API.

Run standalone (stdio transport, for Claude Desktop / MCP inspector):
    cd regulation-check-engine
    python -m app.tools.mcp_server

Tools exposed:
    search_regulation            — vector search across DPDP / Labour Codes / GDPR
    check_sdf_status             — Significant Data Fiduciary check (DPDP Act S.10)
    calculate_ctc_compliance     — Code on Wages 50% basic-salary rule
    check_esic_registration      — ESIC + EPF applicability by headcount
    check_data_transfer_legality — GDPR Chapter V transfer mechanism check
    get_lawful_basis             — GDPR Art.6 lawful basis recommender
    search_company_documents     — hybrid search over uploaded company docs
    get_tenant_profile           — live company profile from DB
    get_compliance_score         — 0-100 score from a list of finding severities
"""
import logging
from typing import Annotated

from mcp.server.fastmcp import FastMCP

logger = logging.getLogger(__name__)

mcp = FastMCP("regulationcheck-compliance")


def _log_call(tool: str, **kwargs) -> None:
    """Print a one-liner whenever an MCP tool is invoked."""
    args_str = ", ".join(f"{k}={v!r}" for k, v in kwargs.items())
    print(f"[MCP] {tool}({args_str})", flush=True)


# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

_SDF_INDUSTRIES = {
    "fintech", "banking", "healthcare", "insurance", "telecom",
    "ecommerce", "social media", "edtech", "gaming", "payments",
}

_ADEQUATE_COUNTRIES = {
    "andorra", "argentina", "canada", "faroe islands", "guernsey", "israel",
    "isle of man", "japan", "jersey", "new zealand", "south korea", "switzerland",
    "uk", "united kingdom", "uruguay", "eu", "eea",
}

_LAWFUL_BASES = {
    "consent":              "Freely given, specific, informed, unambiguous — Art. 6(1)(a)",
    "contract":             "Necessary for performance of a contract — Art. 6(1)(b)",
    "legal_obligation":     "Compliance with a legal obligation — Art. 6(1)(c)",
    "vital_interests":      "Protection of vital interests — Art. 6(1)(d)",
    "public_task":          "Performance of a task in the public interest — Art. 6(1)(e)",
    "legitimate_interests": "Legitimate interests, unless overridden by data subject rights — Art. 6(1)(f)",
}

_SEVERITY_WEIGHTS = {"critical": 25, "high": 15, "medium": 8, "low": 3}
_ESIC_MIN_EMPLOYEES = 10
_EPF_MIN_EMPLOYEES = 20
_ESIC_WAGE_CEILING = 21_000


# ---------------------------------------------------------------------------
# Internal helper — shared by search_regulation + search_company_documents
# ---------------------------------------------------------------------------

async def _vector_search(
    query: str,
    tenant_id: str,
    prefix: str = "",
    top_k: int = 5,
) -> list[dict]:
    """Embed query and run hybrid vector + BM25 search."""
    from app.ingest.embedder import embed_query
    from app.retrieval.hybrid import hybrid_search

    full_query = f"{prefix}: {query}" if prefix else query
    embedding = await embed_query(full_query)
    chunks = await hybrid_search(
        query=full_query,
        query_embedding=embedding,
        tenant_id=tenant_id,
        top_k=top_k * 2,
    )
    return [
        {
            "content": (c.get("content") or "")[:900],
            "source": c.get("source", ""),
            "section": c.get("section_heading", ""),
            "page": c.get("start_page"),
            "score": round(c.get("score", 0), 4),
        }
        for c in chunks[:top_k]
    ]


# ---------------------------------------------------------------------------
# Tool 1 — Regulation Search
# ---------------------------------------------------------------------------

@mcp.tool()
async def search_regulation(
    query: Annotated[str, "Keyword or question, e.g. 'DPO appointment requirements'"],
    tenant_id: Annotated[str, "Tenant UUID — scopes retrieval to this company's index"],
    law: Annotated[str, "Which regulation: dpdp | labour | gdpr | all"] = "all",
) -> list[dict]:
    """Search Indian and EU regulatory text by keyword.

    Covers DPDP Act 2023, India Labour Codes (Wages / IR / Social Security / OSH),
    and GDPR 2016/679. Returns top 5 matching chunks with content and source info.
    """
    _log_call("search_regulation", query=query, law=law, tenant_id=tenant_id)
    prefixes = {
        "dpdp":   "DPDP Act 2023 Digital Personal Data Protection",
        "labour": "India Labour Codes Code on Wages Industrial Relations Social Security OSH",
        "gdpr":   "GDPR General Data Protection Regulation EU 2016/679",
        "all":    "",
    }
    chunks = await _vector_search(query, tenant_id, prefix=prefixes.get(law, ""), top_k=5)

    if law != "all":
        kw_map = {
            "dpdp":   ("dpdp", "digital personal data", "data protection"),
            "labour": ("labour", "wages", "esic", "epf", "industrial", "social security", "osh"),
            "gdpr":   ("gdpr", "general data protection", "2016/679"),
        }
        keywords = kw_map.get(law, ())
        filtered = [c for c in chunks if any(kw in (c.get("source") or "").lower() for kw in keywords)]
        chunks = filtered or chunks   # fall back to unfiltered if nothing matches

    return chunks


# ---------------------------------------------------------------------------
# Tool 2 — DPDP: Significant Data Fiduciary check
# ---------------------------------------------------------------------------

@mcp.tool()
def check_sdf_status(
    industry: Annotated[str, "Company sector, e.g. 'fintech', 'healthcare', 'ecommerce'"],
    processes_sensitive_data: Annotated[bool, "True if company handles biometric, health, children's, or financial data"] = False,
    estimated_users: Annotated[int, "Approximate number of data principals (users/customers)"] = 0,
) -> dict:
    """Determine whether a company qualifies as a Significant Data Fiduciary (SDF).

    SDFs face enhanced obligations under DPDP Act 2023 Sections 10-11:
    mandatory DPO, annual audit, DPIA, and Significant Harm Impact Assessment.
    """
    _log_call("check_sdf_status", industry=industry, processes_sensitive_data=processes_sensitive_data, estimated_users=estimated_users)
    reasons = []
    if industry.lower() in _SDF_INDUSTRIES:
        reasons.append(f"Industry '{industry}' is high-risk under DPDP Act")
    if processes_sensitive_data:
        reasons.append("Processes sensitive personal data (biometric/health/financial/children's)")
    if estimated_users > 1_000_000:
        reasons.append(f"High data principal volume ({estimated_users:,} users)")

    if reasons:
        return {
            "likely_sdf": True,
            "confidence": "high" if len(reasons) >= 2 else "medium",
            "reasons": reasons,
            "obligations": [
                "Appoint a Data Protection Officer (DPO) resident in India — DPDP Act S.10(2)",
                "Conduct Data Protection Impact Assessments (DPIA) — DPDP Act S.10(3)",
                "Annual data audit by an independent Data Auditor — DPDP Act S.10(5)",
                "Significant Harm Impact Assessment — DPDP Act S.11",
                "Algorithmic accountability reporting — DPDP Act S.10(4)",
            ],
        }

    return {
        "likely_sdf": False,
        "confidence": "medium",
        "reasons": ["No strong SDF indicators found"],
        "obligations": [
            "Standard Data Fiduciary obligations — DPDP Act Sections 4–9",
            "Appoint a Grievance Officer — DPDP Act S.13",
            "Publish privacy notice before collecting personal data — DPDP Act S.5",
        ],
    }


# ---------------------------------------------------------------------------
# Tool 3 — Labour: CTC structure compliance
# ---------------------------------------------------------------------------

@mcp.tool()
def calculate_ctc_compliance(
    basic_salary: Annotated[float, "Monthly basic salary in INR"],
    total_ctc: Annotated[float, "Total monthly Cost to Company in INR"],
    allowances: Annotated[float, "Total monthly allowances excluding basic (INR)"] = 0.0,
) -> dict:
    """Check if a CTC structure complies with Code on Wages 2019.

    Basic salary must be ≥ 50% of total CTC. Suppressing basic through
    excessive allowances reduces EPF and gratuity entitlements illegally.
    """
    _log_call("calculate_ctc_compliance", basic_salary=basic_salary, total_ctc=total_ctc, allowances=allowances)
    if total_ctc <= 0:
        return {"error": "total_ctc must be greater than zero"}

    ratio = basic_salary / total_ctc
    compliant = ratio >= 0.50
    epf = basic_salary * 0.12
    gratuity = (basic_salary * 15) / 26 / 12

    return {
        "compliant": compliant,
        "basic_ratio_pct": round(ratio * 100, 1),
        "required_ratio_pct": 50.0,
        "assessment": (
            f"Basic is {ratio * 100:.1f}% of CTC — "
            + (
                "COMPLIANT under Code on Wages 2019."
                if compliant
                else f"NON-COMPLIANT. Recommended minimum basic: ₹{total_ctc * 0.50:,.0f}/month."
            )
        ),
        "epf_impact": {
            "employer_contribution": f"₹{epf:,.0f}/month (12% of basic)",
            "employee_contribution": f"₹{epf:,.0f}/month (12% of basic)",
            "note": "Inflating allowances to suppress basic illegally reduces EPF and gratuity.",
        },
        "gratuity_accrual_monthly": f"₹{gratuity:,.0f}",
        "allowances_provided": f"₹{allowances:,.0f}/month",
    }


# ---------------------------------------------------------------------------
# Tool 4 — Labour: ESIC + EPF registration
# ---------------------------------------------------------------------------

@mcp.tool()
def check_esic_registration(
    employee_count: Annotated[int, "Total headcount including contract workers"],
    average_monthly_wage: Annotated[float, "Average gross monthly wage per employee (INR). 0 if unknown."] = 0.0,
    state: Annotated[str, "State of establishment, e.g. 'Maharashtra'"] = "",
) -> dict:
    """Check ESIC and EPF registration requirements under Social Security Code 2020.

    ESIC threshold: 10 employees. EPF threshold: 20 employees.
    Returns applicability verdicts, wage ceilings, and contribution rates.
    """
    _log_call("check_esic_registration", employee_count=employee_count, average_monthly_wage=average_monthly_wage, state=state)
    esic_ok = employee_count >= _ESIC_MIN_EMPLOYEES
    epf_ok = employee_count >= _EPF_MIN_EMPLOYEES
    under_ceiling = average_monthly_wage <= _ESIC_WAGE_CEILING if average_monthly_wage > 0 else True

    return {
        "state": state or "not specified",
        "esic": {
            "applicable": esic_ok,
            "threshold": f"{_ESIC_MIN_EMPLOYEES} employees",
            "employees_under_wage_ceiling": under_ceiling,
            "assessment": f"ESIC {'IS' if esic_ok else 'is NOT'} applicable ({employee_count} employees).",
            "rates": (
                {"employer": "3.25% of gross wages", "employee": "0.75% of gross wages"}
                if esic_ok else {}
            ),
        },
        "epf": {
            "applicable": epf_ok,
            "threshold": f"{_EPF_MIN_EMPLOYEES} employees",
            "assessment": f"EPF {'IS' if epf_ok else 'is NOT'} applicable ({employee_count} employees).",
            "rates": (
                {"employer": "12% of basic (3.67% EPF + 8.33% EPS)", "employee": "12% of basic"}
                if epf_ok else {}
            ),
        },
    }


# ---------------------------------------------------------------------------
# Tool 5 — GDPR: cross-border transfer legality
# ---------------------------------------------------------------------------

@mcp.tool()
def check_data_transfer_legality(
    destination_country: Annotated[str, "Country where data will be sent, e.g. 'India', 'USA', 'UK'"],
    transfer_mechanism: Annotated[str, "Proposed safeguard, e.g. 'SCCs', 'BCRs'. Empty for recommendation."] = "",
    data_categories: Annotated[str, "Type of data: personal | sensitive | children"] = "personal",
) -> dict:
    """Check if a cross-border data transfer is GDPR-compliant (Chapter V).

    Returns whether an adequacy decision exists, which safeguards are needed,
    and whether a Transfer Impact Assessment (TIA) is required.
    """
    _log_call("check_data_transfer_legality", destination_country=destination_country, data_categories=data_categories)
    is_adequate = destination_country.lower().strip() in _ADEQUATE_COUNTRIES
    is_sensitive = data_categories.lower() in ("sensitive", "special", "children")

    if is_adequate:
        return {
            "transfer_legal": True,
            "basis": "Adequacy decision — no additional safeguards required (GDPR Art. 45)",
            "risk_level": "high" if is_sensitive else "low",
        }

    return {
        "transfer_legal": False,
        "basis": "No adequacy decision — safeguards required (GDPR Art. 46)",
        "recommended_mechanism": transfer_mechanism or "Standard Contractual Clauses (SCCs)",
        "available_mechanisms": [
            "Standard Contractual Clauses (SCCs) — Art. 46(2)(c)",
            "Binding Corporate Rules (BCRs) for intra-group transfers — Art. 46(2)(b)",
            "Approved certification mechanisms — Art. 46(2)(f)",
        ],
        "tia_required": True,
        "tia_note": (
            "A Transfer Impact Assessment is required before relying on SCCs. "
            "Assess whether destination-country laws undermine the SCCs' protections."
        ),
        "risk_level": "critical" if is_sensitive else "high",
    }


# ---------------------------------------------------------------------------
# Tool 6 — GDPR: lawful basis recommender
# ---------------------------------------------------------------------------

@mcp.tool()
def get_lawful_basis(
    processing_purpose: Annotated[str, "Why data is being processed, e.g. 'sending marketing emails'"],
    data_category: Annotated[str, "Type of data: personal | sensitive | children"] = "personal",
    involves_children: Annotated[bool, "True if data subjects include persons under 16"] = False,
) -> dict:
    """Identify the correct GDPR Art. 6 lawful basis for a processing activity.

    Returns the recommended basis, documentation checklist, and special category
    flags if Art. 9 conditions also apply.
    """
    _log_call("get_lawful_basis", processing_purpose=processing_purpose, data_category=data_category, involves_children=involves_children)
    purpose = processing_purpose.lower()

    if any(kw in purpose for kw in ("marketing", "newsletter", "consent", "opt-in", "profiling")):
        basis = "consent"
    elif any(kw in purpose for kw in ("contract", "service", "order", "delivery", "account")):
        basis = "contract"
    elif any(kw in purpose for kw in ("tax", "legal", "regulatory", "compliance", "audit")):
        basis = "legal_obligation"
    elif any(kw in purpose for kw in ("fraud", "security", "analytics", "research")):
        basis = "legitimate_interests"
    else:
        basis = "legitimate_interests"

    is_special = data_category.lower() in ("sensitive", "special", "health", "biometric")

    docs = [
        "Record in Art. 30 Register of Processing Activities (RoPA)",
        "Update Privacy Notice / Privacy Policy",
        "Conduct DPIA if processing is high-risk (Art. 35)",
    ]
    if basis == "consent":
        docs.append("Implement consent withdrawal mechanism (Art. 7)")
    if basis == "legitimate_interests":
        docs.append("Complete a Legitimate Interests Assessment (LIA) balancing test")
    if involves_children:
        docs.append("Obtain parental/guardian consent for under-16s (Art. 8)")

    result: dict = {
        "recommended_basis": basis,
        "description": _LAWFUL_BASES.get(basis, ""),
        "documentation_required": docs,
    }
    if is_special:
        result["special_category_note"] = (
            "Art. 9 special category data requires BOTH an Art. 6 basis AND an Art. 9(2) condition "
            "(explicit consent, employment law, vital interests, legal claims, etc.)"
        )
    return result


# ---------------------------------------------------------------------------
# Tool 7 — Document Search
# ---------------------------------------------------------------------------

@mcp.tool()
async def search_company_documents(
    query: Annotated[str, "What to look for, e.g. 'data retention policy' or 'consent mechanism'"],
    tenant_id: Annotated[str, "Tenant UUID — scopes search to this company's documents"],
    source_filter: Annotated[str, "Optional: narrow by source keyword, e.g. 'dpdp', 'labour'"] = "",
) -> list[dict]:
    """Search company-uploaded policy documents and the regulatory knowledge base.

    Uses hybrid vector + BM25 search. Returns the top 5 matching chunks with
    content, source name, section heading, and relevance score.
    """
    _log_call("search_company_documents", query=query, tenant_id=tenant_id, source_filter=source_filter)
    chunks = await _vector_search(query, tenant_id, top_k=5)
    if source_filter:
        filtered = [c for c in chunks if source_filter.lower() in (c.get("source") or "").lower()]
        chunks = filtered or chunks
    return chunks


# ---------------------------------------------------------------------------
# Tool 8 — Tenant Profile
# ---------------------------------------------------------------------------

@mcp.tool()
async def get_tenant_profile(
    tenant_id: Annotated[str, "Tenant UUID"],
    field: Annotated[str, "Specific field to retrieve, e.g. 'employee_count'. Empty for full profile."] = "",
) -> dict:
    """Fetch a company's live profile from the database.

    Returns industry, employee count, jurisdiction, data types processed,
    city, state, and any custom profile fields set for this tenant.
    """
    _log_call("get_tenant_profile", tenant_id=tenant_id, field=field)
    from app.tools.profile_lookup import _fetch_profile_from_db

    profile = await _fetch_profile_from_db(tenant_id) or {}
    if field and field in profile:
        return {field: profile[field]}
    return profile


# ---------------------------------------------------------------------------
# Tool 9 — Compliance Scoring
# ---------------------------------------------------------------------------

@mcp.tool()
def get_compliance_score(
    domain: Annotated[str, "Regulatory domain: dpdp | labour | gdpr | overall"],
    finding_severities: Annotated[
        list[str],
        "Severity of each finding identified, e.g. ['critical', 'high', 'medium', 'low']",
    ],
) -> dict:
    """Compute a 0-100 compliance score from a list of finding severities.

    Deductions per finding: critical=25pts, high=15pts, medium=8pts, low=3pts.
    Returns score, severity band (green ≥75 / amber ≥50 / red <50), and breakdown.
    """
    _log_call("get_compliance_score", domain=domain, finding_severities=finding_severities)
    breakdown: dict[str, int] = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    deduction = 0
    for s in finding_severities:
        lvl = s.lower().strip()
        if lvl in _SEVERITY_WEIGHTS:
            breakdown[lvl] += 1
            deduction += _SEVERITY_WEIGHTS[lvl]

    score = max(0, 100 - deduction)
    band = "green" if score >= 75 else "amber" if score >= 50 else "red"

    return {
        "domain": domain,
        "score": score,
        "severity_band": band,
        "gap_count": len(finding_severities),
        "breakdown": breakdown,
        "interpretation": (
            f"{domain.upper()} score: {score}/100 ({band.upper()}). "
            f"{breakdown['critical']} critical, {breakdown['high']} high, "
            f"{breakdown['medium']} medium, {breakdown['low']} low gaps."
        ),
    }


# ---------------------------------------------------------------------------
# Entry point — stdio transport (Claude Desktop / MCP Inspector compatible)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import logging as _logging
    _logging.basicConfig(level=_logging.INFO)
    print("[MCP] RegulationCheck compliance server starting (stdio transport)...", flush=True)
    print("[MCP] Tools: search_regulation, check_sdf_status, calculate_ctc_compliance,", flush=True)
    print("[MCP]        check_esic_registration, check_data_transfer_legality, get_lawful_basis,", flush=True)
    print("[MCP]        search_company_documents, get_tenant_profile, get_compliance_score", flush=True)
    mcp.run()
