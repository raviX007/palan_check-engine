"""Labour A2A server — exposes the Labour compliance agent as a standalone A2A service.

Run with:
    python -m app.a2a.servers.labour_server
or via Docker on port 8003.

Agent card published at: GET http://localhost:8003/.well-known/agent.json
Task endpoint         : POST http://localhost:8003/tasks
"""
from __future__ import annotations

from typing import Any

import uvicorn

from app.a2a.server_base import build_a2a_app
from app.a2a.types import AgentCard, AgentSkill
from app.graph.labour_agent import analyze_labour

_CARD = AgentCard(
    name="RegulationCheck Labour Agent",
    description=(
        "Analyses company compliance against India's four Labour Codes: "
        "Code on Wages 2019, Industrial Relations Code 2020, "
        "Code on Social Security 2020 (EPF, ESIC, gratuity, maternity), "
        "and Occupational Safety Health and Working Conditions Code 2020."
    ),
    url="http://localhost:8003",
    skills=[
        AgentSkill(
            id="labour-gap-analysis",
            name="Labour Code Gap Analysis",
            description="Identifies non-compliance gaps across all four Indian Labour Codes.",
        ),
        AgentSkill(
            id="ctc-compliance",
            name="CTC Structure Compliance",
            description="Verifies whether the CTC structure meets the ≥50% basic wage rule.",
        ),
        AgentSkill(
            id="epf-esic-check",
            name="EPF / ESIC Registration Check",
            description="Determines EPF and ESIC registration obligations based on headcount.",
        ),
    ],
)


async def _execute(query: str, tenant_id: str, tenant_profile: dict[str, Any]) -> dict[str, Any]:
    """Build a minimal AgentState and run the Labour agent."""
    state = {
        "query": query,
        "tenant_id": tenant_id,
        "tenant_profile": tenant_profile,
        "domains": ["labour"],
        "domain_responses": [],
        "conversation_history": [],
        "retrieved_chunks": [],
        "reranked_chunks": [],
        "warnings": [],
    }
    result = await analyze_labour(state)  # type: ignore[arg-type]
    responses = result.get("domain_responses", [])
    return responses[0] if responses else {
        "domain": "labour", "analysis": "", "citations": [], "findings": []
    }


app = build_a2a_app(_CARD, _execute)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8003, reload=False)
