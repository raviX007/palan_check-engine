"""DPDP Act 2023 tools for the DPDP domain agent."""
import logging

from langchain_core.tools import tool

from app.ingest.embedder import embed_query
from app.retrieval.hybrid import hybrid_search

logger = logging.getLogger(__name__)

_SDF_INDUSTRIES = {
    "fintech", "banking", "healthcare", "insurance", "telecom",
    "ecommerce", "social media", "edtech", "gaming", "payments",
}

_SENSITIVE_DATA_TYPES = {
    "biometric_data", "health_data", "financial_data", "children_data",
    "precise_geolocation", "government_id", "password_data", "racial_data",
}


def build_dpdp_tools(tenant_id: str, tenant_profile: dict):
    """Return DPDP-specific tools scoped to the current tenant."""

    @tool
    async def search_dpdp_act(query: str) -> list[dict]:
        """Search the DPDP Act 2023 and DPDP Rules 2025 for specific provisions.

        Use this to find obligations, definitions, exemptions, and penalty clauses
        relevant to the user's question.

        Args:
            query: What to look for, e.g. 'DPO appointment requirements',
                   'consent notice obligations', 'data retention limits', 'grievance redressal'

        Returns:
            List of matching DPDP Act sections with content and source references
        """
        prefixed = f"DPDP Act 2023 Digital Personal Data Protection: {query}"
        try:
            embedding = await embed_query(prefixed)
            chunks = await hybrid_search(
                query=prefixed,
                query_embedding=embedding,
                tenant_id=tenant_id,
                top_k=10,
            )
            # Prefer chunks explicitly from DPDP sources; fall back to all results
            dpdp = [
                c for c in chunks
                if any(kw in (c.get("source") or "").lower()
                       for kw in ("dpdp", "digital personal data", "data protection"))
            ]
            results = dpdp[:5] if dpdp else chunks[:5]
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
            logger.error("[search_dpdp_act] failed: %s", e)
            return []

    @tool
    def check_sdf_status(
        industry: str,
        processes_sensitive_data: bool = False,
        estimated_users: int = 0,
    ) -> dict:
        """Determine whether a company qualifies as a Significant Data Fiduciary (SDF).

        SDFs have enhanced obligations under DPDP Act Sections 10–11:
        mandatory DPO, annual data audit, DPIA, and Significant Harm Impact Assessment.

        Args:
            industry: Company's industry sector, e.g. 'fintech', 'healthcare', 'ecommerce'
            processes_sensitive_data: True if company handles biometric, health, children's,
                                       or financial data
            estimated_users: Approximate number of data principals (users / customers)

        Returns:
            SDF likelihood, confidence level, reasons, and resulting obligations
        """
        profile_data_types = tenant_profile.get("data_types") or {}
        has_sensitive = processes_sensitive_data or any(
            profile_data_types.get(k) for k in _SENSITIVE_DATA_TYPES
        )
        is_sdf_industry = industry.lower() in _SDF_INDUSTRIES
        high_volume = estimated_users > 1_000_000

        reasons = []
        if is_sdf_industry:
            reasons.append(f"Industry '{industry}' is classified as high-risk under DPDP Act")
        if has_sensitive:
            reasons.append("Processes sensitive personal data (biometric/health/financial/children's)")
        if high_volume:
            reasons.append(f"High data principal volume ({estimated_users:,} users)")

        if reasons:
            confidence = "high" if len(reasons) >= 2 else "medium"
            return {
                "likely_sdf": True,
                "confidence": confidence,
                "reasons": reasons,
                "obligations": [
                    "Appoint a Data Protection Officer (DPO) resident in India — DPDP Act S.10(2)",
                    "Conduct Data Protection Impact Assessments (DPIA) — DPDP Act S.10(3)",
                    "Annual data audit by an independent Data Auditor — DPDP Act S.10(5)",
                    "Significant Harm Impact Assessment — DPDP Act S.11",
                    "Algorithmic accountability — DPDP Act S.10(4)",
                ],
            }

        return {
            "likely_sdf": False,
            "confidence": "medium",
            "reasons": ["No strong SDF indicators found based on provided profile"],
            "obligations": [
                "Standard Data Fiduciary obligations apply — DPDP Act Sections 4–9",
                "Appoint a Grievance Officer — DPDP Act S.13",
                "Publish privacy notice before collecting personal data — DPDP Act S.5",
            ],
        }

    return [search_dpdp_act, check_sdf_status]
