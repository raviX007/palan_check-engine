"""GDPR tools for the GDPR domain agent."""
import logging

from langchain_core.tools import tool

from app.ingest.embedder import embed_query
from app.retrieval.hybrid import hybrid_search

logger = logging.getLogger(__name__)

# Countries with EU adequacy decisions (as of 2024)
_ADEQUATE_COUNTRIES = {
    "andorra", "argentina", "canada", "faroe islands", "guernsey", "israel",
    "isle of man", "japan", "jersey", "new zealand", "south korea", "switzerland",
    "uk", "united kingdom", "uruguay", "eu", "eea",
}

_LAWFUL_BASES = {
    "consent": "Freely given, specific, informed, unambiguous indication of agreement — Art. 6(1)(a)",
    "contract": "Necessary for performance of a contract to which the data subject is party — Art. 6(1)(b)",
    "legal_obligation": "Compliance with a legal obligation of the controller — Art. 6(1)(c)",
    "vital_interests": "Protection of vital interests of the data subject or another natural person — Art. 6(1)(d)",
    "public_task": "Performance of a task in the public interest or official authority — Art. 6(1)(e)",
    "legitimate_interests": (
        "Legitimate interests of the controller or third party, unless overridden by data subject rights — Art. 6(1)(f). "
        "NOT available to public authorities."
    ),
}


def build_gdpr_tools(tenant_id: str, tenant_profile: dict):
    """Return GDPR tools scoped to the current tenant."""

    @tool
    async def search_gdpr_regulation(query: str) -> list[dict]:
        """Search GDPR articles, recitals, and supervisory authority guidance.

        Use this to find obligations, definitions, rights of data subjects,
        DPO requirements, breach notification rules, and transfer mechanisms.

        Args:
            query: What to look for, e.g. 'data subject access rights', 'DPO appointment criteria',
                   'breach notification 72 hours', 'standard contractual clauses'

        Returns:
            Relevant GDPR articles with content and references
        """
        prefixed = f"GDPR General Data Protection Regulation EU 2016/679: {query}"
        try:
            embedding = await embed_query(prefixed)
            chunks = await hybrid_search(
                query=prefixed,
                query_embedding=embedding,
                tenant_id=tenant_id,
                top_k=10,
            )
            gdpr_chunks = [
                c for c in chunks
                if any(kw in (c.get("source") or "").lower()
                       for kw in ("gdpr", "general data protection", "2016/679", "regulation eu"))
            ]
            results = gdpr_chunks[:5] if gdpr_chunks else chunks[:5]
            return [
                {
                    "content": (c.get("content") or "")[:900],
                    "source": c.get("source", ""),
                    "section": c.get("section_heading", ""),
                    "page": c.get("start_page"),
                }
                for c in results
            ]
        except Exception as e:
            logger.error("[search_gdpr_regulation] failed: %s", e)
            return []

    @tool
    def check_data_transfer_legality(
        destination_country: str,
        transfer_mechanism: str = "",
        data_categories: str = "personal",
    ) -> dict:
        """Check if transferring personal data to a destination country is GDPR-compliant.

        Chapter V of GDPR restricts transfers of personal data to third countries
        unless adequate protection is ensured.

        Args:
            destination_country: Country where data will be transferred, e.g. 'India', 'USA', 'UK'
            transfer_mechanism: Proposed safeguard, e.g. 'SCCs', 'BCRs', 'adequacy_decision'.
                                 Leave empty to get a recommendation.
            data_categories: Type of data being transferred — 'personal', 'sensitive',
                             or 'children' (influences risk level)

        Returns:
            Transfer legality verdict, required mechanisms, and TIA recommendation
        """
        is_adequate = destination_country.lower().strip() in _ADEQUATE_COUNTRIES
        is_sensitive = data_categories.lower() in ("sensitive", "special", "children")

        if is_adequate:
            return {
                "transfer_legal": True,
                "destination": destination_country,
                "basis": "Adequacy decision — no additional safeguards required (GDPR Art. 45)",
                "risk_level": "high" if is_sensitive else "low",
                "notes": (
                    "Transfers to UK and EEA rely on adequacy decisions which can be revoked. "
                    "Monitor for any adequacy status changes."
                    if destination_country.lower() in ("uk", "united kingdom")
                    else "Country has a valid EU adequacy decision."
                ),
            }

        recommended = transfer_mechanism or "Standard Contractual Clauses (SCCs)"
        return {
            "transfer_legal": False,
            "destination": destination_country,
            "basis": "No adequacy decision — additional safeguards required (GDPR Art. 46)",
            "recommended_mechanism": recommended,
            "available_mechanisms": [
                "Standard Contractual Clauses (SCCs) — most practical, GDPR Art. 46(2)(c)",
                "Binding Corporate Rules (BCRs) — for intra-group transfers, Art. 46(2)(b)",
                "Approved codes of conduct or certification mechanisms — Art. 46(2)(e/f)",
            ],
            "tia_required": True,
            "tia_note": (
                "A Transfer Impact Assessment (TIA) is required before relying on SCCs. "
                "Assess whether destination country laws undermine the SCCs' protections."
            ),
            "risk_level": "critical" if is_sensitive else "high",
        }

    @tool
    def get_lawful_basis_requirements(
        processing_purpose: str,
        data_category: str = "personal",
        involves_children: bool = False,
    ) -> dict:
        """Identify the correct GDPR lawful basis for a processing activity.

        Every processing activity must have a lawful basis under GDPR Art. 6.
        Special category data (Art. 9) additionally requires one of ten conditions.

        Args:
            processing_purpose: Description of why data is being processed, e.g.
                                 'sending marketing emails', 'processing payroll',
                                 'fraud detection analytics', 'user account management'
            data_category: Type of data — 'personal', 'sensitive' (special categories under Art. 9),
                           or 'children'
            involves_children: True if processing involves data of persons under 16

        Returns:
            Recommended lawful basis, documentation requirements, and risk flags
        """
        purpose_lower = processing_purpose.lower()

        if any(kw in purpose_lower for kw in ("marketing", "newsletter", "consent", "opt-in", "profiling")):
            basis = "consent"
        elif any(kw in purpose_lower for kw in ("contract", "service", "order", "delivery", "subscription", "account")):
            basis = "contract"
        elif any(kw in purpose_lower for kw in ("tax", "legal", "regulatory", "compliance", "audit", "reporting")):
            basis = "legal_obligation"
        elif any(kw in purpose_lower for kw in ("fraud", "security", "analytics", "research", "improvement")):
            basis = "legitimate_interests"
        elif any(kw in purpose_lower for kw in ("emergency", "vital", "safety", "medical emergency")):
            basis = "vital_interests"
        else:
            basis = "legitimate_interests"

        is_special_category = data_category.lower() in ("sensitive", "special", "health", "biometric")

        documentation = [
            "Record in Article 30 Register of Processing Activities (RoPA)",
            "Update Privacy Notice / Privacy Policy",
            "Conduct DPIA if processing is high-risk (Art. 35)",
        ]
        if basis == "consent":
            documentation.append("Implement consent collection mechanism with withdrawal option (Art. 7)")
        if basis == "legitimate_interests":
            documentation.append(
                "Complete a Legitimate Interests Assessment (LIA) balancing test before processing"
            )
        if involves_children:
            documentation.append(
                "Obtain parental/guardian consent for children under 16 (or lower age set by member state) — Art. 8"
            )

        result = {
            "recommended_basis": basis,
            "description": _LAWFUL_BASES.get(basis, ""),
            "documentation_required": documentation,
        }

        if is_special_category:
            result["special_category_condition"] = (
                "Art. 9 special category data requires BOTH a Art. 6 lawful basis AND one Art. 9(2) condition: "
                "explicit consent, employment law obligation, vital interests, public interest, "
                "legal claims, public health, research/statistics, or other Art. 9(2) grounds."
            )

        return result

    return [search_gdpr_regulation, check_data_transfer_legality, get_lawful_basis_requirements]
