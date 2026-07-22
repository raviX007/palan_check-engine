"""GDPR A2A server — exposes the GDPR compliance agent as a standalone A2A service.

Run with:
    python -m app.a2a.servers.gdpr_server
or via Docker on port 8004.

Agent card published at: GET http://localhost:8004/.well-known/agent.json
Task endpoint         : POST http://localhost:8004/tasks
"""
from __future__ import annotations

from typing import Any

import uvicorn

from app.a2a.server_base import build_a2a_app
from app.a2a.types import AgentCard, AgentSkill
from app.graph.gdpr_agent import analyze_gdpr

_CARD = AgentCard(
    name="RegulationCheck GDPR Agent",
    description=(
        "Analyses company compliance against EU GDPR (General Data Protection Regulation) "
        "(EU) 2016/679. Covers lawful basis, data subject rights, DPA obligations, "
        "cross-border transfer rules, and the EU AI Act where applicable."
    ),
    url="http://localhost:8004",
    skills=[
        AgentSkill(
            id="gdpr-gap-analysis",
            name="GDPR Gap Analysis",
            description="Identifies GDPR compliance gaps in company data processing practices.",
        ),
        AgentSkill(
            id="lawful-basis-check",
            name="Lawful Basis Assessment",
            description="Evaluates whether data processing activities have a valid lawful basis.",
        ),
        AgentSkill(
            id="cross-border-transfer",
            name="Cross-Border Transfer Review",
            description="Checks legality of personal data transfers to third countries.",
        ),
    ],
)


async def _execute(query: str, tenant_id: str, tenant_profile: dict[str, Any]) -> dict[str, Any]:
    """Build a minimal AgentState and run the GDPR agent."""
    state = {
        "query": query,
        "tenant_id": tenant_id,
        "tenant_profile": tenant_profile,
        "domains": ["gdpr"],
        "domain_responses": [],
        "conversation_history": [],
        "retrieved_chunks": [],
        "reranked_chunks": [],
        "warnings": [],
    }
    result = await analyze_gdpr(state)  # type: ignore[arg-type]
    responses = result.get("domain_responses", [])
    return responses[0] if responses else {
        "domain": "gdpr", "analysis": "", "citations": [], "findings": []
    }


app = build_a2a_app(_CARD, _execute)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8004, reload=False)
