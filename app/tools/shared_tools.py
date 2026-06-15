"""Shared tools available to all domain agents."""
import logging

from langchain_core.tools import tool

logger = logging.getLogger(__name__)

# Points deducted per finding by severity
_SEVERITY_WEIGHTS = {"critical": 25, "high": 15, "medium": 8, "low": 3}


@tool
def get_compliance_score(domain: str, finding_severities: list[str]) -> dict:
    """Compute a compliance score for a regulatory domain from identified findings.

    Call this after you have identified all findings for the domain. Pass every
    finding's severity so the score reflects the full risk picture.

    Args:
        domain: The regulatory domain being scored — 'dpdp', 'labour', or 'gdpr'
        finding_severities: List of severity strings for each finding identified,
                            e.g. ['critical', 'high', 'medium', 'low', 'low']

    Returns:
        Dict with score (0-100), gap_count, severity band (green/amber/red),
        and a breakdown by severity level
    """
    breakdown: dict[str, int] = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    deduction = 0
    for s in finding_severities:
        level = s.lower().strip()
        if level in _SEVERITY_WEIGHTS:
            breakdown[level] += 1
            deduction += _SEVERITY_WEIGHTS[level]

    score = max(0, 100 - deduction)

    if score >= 75:
        band = "green"
    elif score >= 50:
        band = "amber"
    else:
        band = "red"

    return {
        "domain": domain,
        "score": score,
        "gap_count": len(finding_severities),
        "severity_band": band,
        "breakdown": breakdown,
        "interpretation": (
            f"{domain.upper()} compliance score: {score}/100 ({band.upper()}). "
            f"{breakdown['critical']} critical, {breakdown['high']} high, "
            f"{breakdown['medium']} medium, {breakdown['low']} low findings."
        ),
    }


@tool
def generate_citation(law: str, section: str, relevance: str) -> dict:
    """Generate a structured citation for a regulation reference found during analysis.

    Args:
        law: Full name of the law, e.g. 'DPDP Act 2023', 'Code on Wages 2019', 'GDPR'
        section: Section or article reference, e.g. 'Section 10(2)' or 'Article 37'
        relevance: One sentence explaining why this provision is relevant to the query

    Returns:
        Structured citation dict ready for inclusion in the compliance report
    """
    return {
        "law": law,
        "section": section,
        "relevance": relevance,
        "formatted": f"{law}, {section} — {relevance}",
    }


SHARED_TOOLS = [get_compliance_score, generate_citation]
