import json
import logging
import re

from app.graph.state import AgentState
from app.llm.provider import get_chat_model
from app.prompts.langfuse_prompts import get_prompt

logger = logging.getLogger(__name__)

_SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}


def _parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text.strip())


def _deduplicate_citations(citations: list) -> list:
    seen: set = set()
    result = []
    for c in citations:
        key = str(c) if isinstance(c, str) else c.get("text", str(c))
        if key not in seen:
            seen.add(key)
            result.append(c)
    return result


async def synthesize(state: AgentState) -> dict:
    domain_responses = state.get("domain_responses") or []

    # Aggregate citations + findings from all domain agents
    raw_citations: list = []
    raw_findings: list = []
    for r in domain_responses:
        raw_citations.extend(r.get("citations") or [])
        raw_findings.extend(r.get("findings") or [])

    citations = _deduplicate_citations(raw_citations)
    dict_findings = [f for f in raw_findings if isinstance(f, dict)]
    findings = sorted(dict_findings, key=lambda f: _SEVERITY_ORDER.get(f.get("severity", "low"), 4))

    if not domain_responses:
        return {
            "final_answer": "No relevant compliance information found for your query.",
            "citations": [],
            "findings": [],
            "agent_trace": [],
            "warnings": [{"code": "NO_DOMAIN_ANALYSIS", "message": "No compliance domain (DPDP, Labour, GDPR) could be matched to your query. Try rephrasing or check that your documents have been uploaded.", "severity": "warning"}],
        }

    if len(domain_responses) == 1:
        # Single domain — use its analysis directly, no extra LLM call
        raw = domain_responses[0].get("analysis", "")
        return {
            "final_answer": raw if isinstance(raw, str) else str(raw),
            "citations": citations,
            "findings": findings,
            "agent_trace": [],
            "warnings": [],
        }

    # Multi-domain — synthesize with LLM
    llm = get_chat_model()
    profile = state.get("tenant_profile") or {}

    prompt = get_prompt(
        "regulationcheck/synthesis",
        fallback_file="synthesis.txt",
        domain_responses=json.dumps(domain_responses, indent=2),
        query=state["query"],
        company_name=profile.get("company_name", "the company"),
        jurisdiction=profile.get("jurisdiction", "IN"),
    )

    response = await llm.ainvoke(prompt)
    try:
        data = _parse_json(response.content)
        return {
            "final_answer": data.get("final_answer") if isinstance(data.get("final_answer"), str) else str(data.get("final_answer") or ""),
            "citations": _deduplicate_citations(data.get("citations") or citations),
            "findings": sorted(
                [f for f in (data.get("findings") or findings) if isinstance(f, dict)],
                key=lambda f: _SEVERITY_ORDER.get(f.get("severity", "low"), 4),
            ),
            "agent_trace": [],
            "warnings": [],
        }
    except Exception:
        logger.warning("[synthesis] JSON parse failed, using raw response")
        return {
            "final_answer": response.content,
            "citations": citations,
            "findings": findings,
            "agent_trace": [],
            "warnings": [],
        }
