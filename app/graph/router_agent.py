import json
import logging
import re

from app.graph.state import AgentState
from app.llm.provider import get_fast_model
from app.prompts.langfuse_prompts import get_prompt

logger = logging.getLogger(__name__)


def _parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text.strip())


async def route_query(state: AgentState) -> dict:
    llm = get_fast_model()

    jurisdiction = (state.get("tenant_profile") or {}).get("jurisdiction", "IN")
    prompt = get_prompt(
        "regulationcheck/router",
        fallback_file="router.txt",
        query=state["query"],
        jurisdiction=jurisdiction,
    )

    response = await llm.ainvoke(prompt)
    try:
        data = _parse_json(response.content)
        domains = [d for d in data.get("domains", []) if d in ("dpdp", "labour", "gdpr")]
        confidence = float(data.get("confidence", 0.5))
        logger.info("[router] domains=%s confidence=%.2f", domains, confidence)
        return {"domains": domains, "router_confidence": confidence}
    except Exception:
        logger.warning("[router] JSON parse failed, defaulting to all domains")
        return {"domains": ["dpdp", "labour", "gdpr"], "router_confidence": 0.5}
