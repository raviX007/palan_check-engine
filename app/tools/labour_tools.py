"""India Labour Code tools for the Labour domain agent."""
import logging

from langchain_core.tools import tool

from app.ingest.embedder import embed_query
from app.retrieval.hybrid import hybrid_search

logger = logging.getLogger(__name__)

_ESIC_MIN_EMPLOYEES = 10
_ESIC_WAGE_CEILING = 21_000       # monthly gross wage ceiling (INR)
_EPF_MIN_EMPLOYEES = 20
_EPF_WAGE_CEILING = 15_000        # monthly basic wage ceiling for mandatory EPF
_GRATUITY_MIN_YEARS = 5           # continuous service years required for gratuity


def build_labour_tools(tenant_id: str, tenant_profile: dict):
    """Return India Labour Code tools scoped to the current tenant."""

    @tool
    async def search_labour_codes(query: str, code: str = "") -> list[dict]:
        """Search India's four Labour Codes for specific provisions.

        The four codes are:
        - Code on Wages 2019 (minimum wage, overtime, equal pay)
        - Industrial Relations Code 2020 (unions, retrenchment, strikes)
        - Social Security Code 2020 (PF, ESI, gratuity, maternity)
        - OSH Code 2020 (occupational safety, working hours, leaves)

        Args:
            query: What to look for, e.g. 'minimum wage computation', 'gratuity eligibility',
                   'notice period for retrenchment', 'maternity leave entitlement'
            code: Narrow search to a specific code — 'wages', 'ir', 'social_security', or 'osh'.
                  Leave empty to search all four codes.

        Returns:
            Relevant sections from the Labour Codes
        """
        code_map = {
            "wages": "Code on Wages 2019",
            "ir": "Industrial Relations Code 2020",
            "social_security": "Social Security Code 2020",
            "osh": "OSH Code 2020",
        }
        prefix = f"{code_map.get(code.lower(), 'India Labour Code')}: {query}"
        try:
            embedding = await embed_query(prefix)
            chunks = await hybrid_search(
                query=prefix,
                query_embedding=embedding,
                tenant_id=tenant_id,
                top_k=10,
            )
            labour_chunks = [
                c for c in chunks
                if any(kw in (c.get("source") or "").lower()
                       for kw in ("labour", "wages", "esic", "epf", "industrial",
                                  "social security", "osh", "code on"))
            ]
            results = labour_chunks[:5] if labour_chunks else chunks[:5]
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
            logger.error("[search_labour_codes] failed: %s", e)
            return []

    @tool
    def calculate_ctc_compliance(
        basic_salary: float,
        total_ctc: float,
        allowances: float = 0.0,
    ) -> dict:
        """Check if a CTC structure complies with the Code on Wages 2019.

        Under Code on Wages S.2(y), 'wages' must include basic + dearness allowance and
        must not be suppressed below 50% of total CTC through excessive allowances.

        Args:
            basic_salary: Monthly basic salary (INR)
            total_ctc: Total monthly Cost to Company (INR)
            allowances: Total monthly allowances excluding basic (INR, optional)

        Returns:
            Compliance verdict, basic-to-CTC ratio, and EPF/gratuity impact analysis
        """
        if total_ctc <= 0:
            return {"error": "total_ctc must be greater than zero"}

        basic_ratio = basic_salary / total_ctc
        compliant = basic_ratio >= 0.50

        epf_employer = basic_salary * 0.12
        epf_employee = basic_salary * 0.12
        gratuity_monthly = (basic_salary * 15) / 26 / 12  # accrual per month

        return {
            "compliant": compliant,
            "basic_ratio_pct": round(basic_ratio * 100, 1),
            "required_ratio_pct": 50.0,
            "assessment": (
                f"Basic salary is {basic_ratio * 100:.1f}% of total CTC — "
                + (
                    "COMPLIANT. Meets the 50% threshold under Code on Wages 2019."
                    if compliant
                    else (
                        f"NON-COMPLIANT. Basic must be ≥ 50% of CTC. "
                        f"Current: ₹{basic_salary:,.0f} / ₹{total_ctc:,.0f}. "
                        f"Recommended minimum basic: ₹{total_ctc * 0.50:,.0f}/month."
                    )
                )
            ),
            "epf_impact": {
                "employer_contribution": f"₹{epf_employer:,.0f}/month (12% of basic)",
                "employee_contribution": f"₹{epf_employee:,.0f}/month (12% of basic)",
                "note": "EPF computed on basic salary; inflating allowances reduces EPF liability illegally.",
            },
            "gratuity_accrual": f"₹{gratuity_monthly:,.0f}/month based on current basic",
        }

    @tool
    def check_esic_registration(
        employee_count: int,
        average_monthly_wage: float = 0.0,
        state: str = "",
    ) -> dict:
        """Check ESIC (Employees' State Insurance) and EPF (Provident Fund) registration requirements.

        Args:
            employee_count: Total headcount including contract workers
            average_monthly_wage: Average gross monthly wage per employee (INR). 0 if unknown.
            state: State of establishment, e.g. 'Maharashtra', 'Karnataka' (optional)

        Returns:
            Applicability verdict, thresholds, contribution rates, and penalty exposure
        """
        esic_applicable = employee_count >= _ESIC_MIN_EMPLOYEES
        epf_applicable = employee_count >= _EPF_MIN_EMPLOYEES

        employees_under_esic_ceiling = (
            average_monthly_wage <= _ESIC_WAGE_CEILING
            if average_monthly_wage > 0
            else True  # assume worst-case if wage unknown
        )

        result: dict = {
            "esic": {
                "applicable": esic_applicable,
                "threshold": f"{_ESIC_MIN_EMPLOYEES} employees",
                "wage_ceiling": f"₹{_ESIC_WAGE_CEILING:,}/month gross",
                "employees_under_ceiling": employees_under_esic_ceiling,
                "assessment": (
                    f"ESIC {'IS' if esic_applicable else 'is NOT'} applicable "
                    f"({employee_count} employees; threshold = {_ESIC_MIN_EMPLOYEES})."
                ),
                "contribution_rates": (
                    {
                        "employer": "3.25% of gross wages",
                        "employee": "0.75% of gross wages (waived if wage ≤ ₹176/day)",
                    }
                    if esic_applicable
                    else {}
                ),
            },
            "epf": {
                "applicable": epf_applicable,
                "threshold": f"{_EPF_MIN_EMPLOYEES} employees",
                "wage_ceiling": f"₹{_EPF_WAGE_CEILING:,}/month basic (mandatory ceiling)",
                "assessment": (
                    f"EPF {'IS' if epf_applicable else 'is NOT'} applicable "
                    f"({employee_count} employees; threshold = {_EPF_MIN_EMPLOYEES})."
                ),
                "contribution_rates": (
                    {
                        "employer": "12% of basic wages (3.67% → EPF, 8.33% → EPS)",
                        "employee": "12% of basic wages",
                    }
                    if epf_applicable
                    else {}
                ),
            },
            "penalty_exposure": (
                "Prosecution under ESI Act + EPF & MP Act; arrears, interest, and damages applicable."
                if (esic_applicable or epf_applicable)
                else "No ESIC/EPF registration required at current headcount."
            ),
        }
        return result

    return [search_labour_codes, calculate_ctc_compliance, check_esic_registration]
