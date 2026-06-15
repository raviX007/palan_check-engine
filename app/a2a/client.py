"""A2A client — used by the orchestrator to call remote domain agents.

Flow:
  1. Orchestrator calls get_domain_client("dpdp")
  2. Client hits  GET  http://localhost:8002/.well-known/agent.json  (discovery)
  3. Client hits  POST http://localhost:8002/tasks  with the query + tenant context
  4. Parses the response Task, returns domain result dict

The URLs are controlled by config (DPDP_AGENT_URL, LABOUR_AGENT_URL, GDPR_AGENT_URL)
so they can point at different hosts in production.
"""
from __future__ import annotations

import logging
import uuid
from typing import Any

import httpx

from app.a2a.types import AgentCard

logger = logging.getLogger(__name__)


class A2AClient:
    """Minimal A2A client: discover + send tasks to a single remote agent."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    async def get_agent_card(self) -> AgentCard:
        """Fetch the agent card from the well-known discovery URL."""
        async with httpx.AsyncClient(timeout=10) as http:
            resp = await http.get(f"{self.base_url}/.well-known/agent.json")
            resp.raise_for_status()
            return AgentCard(**resp.json())

    async def send_task(
        self,
        query: str,
        tenant_id: str = "",
        tenant_profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Submit a compliance task and return the domain result dict.

        The result is extracted from artifacts[0].parts[0].data in the
        completed Task returned by the A2A server.

        Raises:
            httpx.ConnectError    if the agent server is not reachable
            RuntimeError          if the server returns a JSON-RPC error
        """
        task_id = str(uuid.uuid4())
        payload = {
            "jsonrpc": "2.0",
            "method": "tasks/send",
            "id": task_id,
            "params": {
                "id": task_id,
                "message": {
                    "role": "user",
                    "parts": [{"type": "text", "text": query}],
                },
                "metadata": {
                    "tenant_id": tenant_id,
                    "tenant_profile": tenant_profile or {},
                },
            },
        }

        logger.info("[a2a:client] → %s  query=%.80s", self.base_url, query)

        async with httpx.AsyncClient(timeout=120) as http:
            resp = await http.post(f"{self.base_url}/tasks", json=payload)
            resp.raise_for_status()
            body: dict = resp.json()

        if body.get("error"):
            raise RuntimeError(f"A2A error from {self.base_url}: {body['error']}")

        # Navigate: result.artifacts[0].parts[0].data
        task = body.get("result", {})
        artifacts = task.get("artifacts", [])
        if artifacts:
            parts = artifacts[0].get("parts", [])
            if parts and parts[0].get("type") == "data":
                return parts[0]["data"]

        return {}


def get_domain_client(domain: str) -> A2AClient:
    """Return an A2AClient pre-configured for the given compliance domain."""
    from app.config import get_settings
    settings = get_settings()
    urls = {
        "dpdp":   settings.DPDP_AGENT_URL,
        "labour": settings.LABOUR_AGENT_URL,
        "gdpr":   settings.GDPR_AGENT_URL,
    }
    url = urls.get(domain)
    if not url:
        raise ValueError(f"No A2A URL configured for domain '{domain}'")
    return A2AClient(url)
