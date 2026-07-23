"""DPDP A2A server — exposes the DPDP compliance agent as a standalone A2A service.

Run with:
    python -m app.a2a.servers.dpdp_server
or via Docker on port 8002.

Agent card published at: GET http://localhost:8002/.well-known/agent.json
Task endpoint         : POST http://localhost:8002/tasks
"""
from __future__ import annotations

from typing import Any

import uvicorn

from app.a2a.server_base import build_a2a_app
from app.a2a.types import AgentCard, AgentSkill
from app.graph.dpdp_agent import analyze_dpdp

_CARD = AgentCard(
    name="RegulationCheck DPDP Agent",
    description=(
        "Analyses company compliance against India's Digital Personal Data Protection "
        "Act 2023 (DPDP Act) and DPDP Rules 2025. Uses tool-calling to retrieve relevant "
        "regulation sections and company documents before generating findings."
    ),
    url="http://localhost:8002",
    skills=[
        AgentSkill(
            id="dpdp-gap-analysis",
            name="DPDP Gap Analysis",
            description="Identifies compliance gaps between company practices and DPDP Act requirements.",
        ),
        AgentSkill(
            id="dpo-assessment",
            name="DPO / SDF Assessment",
            description="Determines if a company qualifies as a Significant Data Fiduciary and must appoint a DPO.",
        ),
        AgentSkill(
            id="consent-review",
            name="Consent Mechanism Review",
            description="Evaluates whether existing consent flows meet DPDP Act standards.",
        ),
    ],
)


async def _execute(query: str, tenant_id: str, tenant_profile: dict[str, Any]) -> dict[str, Any]:
    """Build a minimal AgentState and run the DPDP agent."""
    state = {
        "query": query,
        "tenant_id": tenant_id,
        "tenant_profile": tenant_profile,
        "domains": ["dpdp"],
        "domain_responses": [],
        "conversation_history": [],
        "retrieved_chunks": [],
        "reranked_chunks": [],
        "warnings": [],
    }
    result = await analyze_dpdp(state)  # type: ignore[arg-type]
    responses = result.get("domain_responses", [])
    return responses[0] if responses else {
        "domain": "dpdp", "analysis": "", "citations": [], "findings": []
    }


app = build_a2a_app(_CARD, _execute)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002, reload=False)
