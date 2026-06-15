"""Shared A2A server factory.

Every domain agent calls build_a2a_app(card, executor) and gets a
FastAPI app with two endpoints wired up:

  GET  /.well-known/agent.json  — agent discovery (the AgentCard)
  POST /tasks                   — JSON-RPC 2.0 task submission

The `executor` argument is the only thing that differs per domain agent:
  async def executor(query, tenant_id, tenant_profile) -> dict
"""
from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.a2a.types import (
    AgentCard,
    DataPart,
    JsonRpcResponse,
    Message,
    Task,
    TaskArtifact,
    TaskStatus,
    TextPart,
)

logger = logging.getLogger(__name__)

# Signature: (query, tenant_id, tenant_profile) -> domain result dict
DomainExecutor = Callable[
    [str, str, dict[str, Any]],
    Awaitable[dict[str, Any]],
]


def build_a2a_app(card: AgentCard, executor: DomainExecutor) -> FastAPI:
    """Return a FastAPI app that implements the A2A server contract."""

    app = FastAPI(title=card.name, description=card.description)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------
    # Discovery endpoint
    # ------------------------------------------------------------------
    @app.get("/.well-known/agent.json", summary="A2A Agent Card")
    async def agent_card_endpoint() -> dict:
        """Returns the agent card so other agents can discover this agent's
        capabilities, endpoint URL, and authentication requirements."""
        return card.model_dump()

    # ------------------------------------------------------------------
    # Task submission endpoint (JSON-RPC 2.0)
    # ------------------------------------------------------------------
    @app.post("/tasks", summary="Submit a compliance analysis task")
    async def handle_task(request: Request) -> JSONResponse:
        """Accepts a JSON-RPC 2.0 request with method=tasks/send.

        Request body params:
          id              — task id (string)
          message.parts   — [{"type":"text","text":"<query>"}]
          metadata        — {"tenant_id": "...", "tenant_profile": {...}}

        Returns a JSON-RPC response whose result is a completed Task with
        the domain analysis in artifacts[0].parts[0].data.
        """
        body = await request.json()
        rpc_id: str = str(body.get("id", "unknown"))
        params: dict = body.get("params", {})

        # Extract the user query from the message parts
        raw_message = params.get("message", {})
        parts = raw_message.get("parts", [])
        query = next((p["text"] for p in parts if p.get("type") == "text"), "")

        # Extract tenant context passed by the orchestrator
        metadata: dict[str, Any] = params.get("metadata", {})
        tenant_id: str = metadata.get("tenant_id", "")
        tenant_profile: dict = metadata.get("tenant_profile", {})

        logger.info("[a2a:%s] task received  tenant=%s  query=%.80s", card.name, tenant_id, query)

        try:
            domain_result = await executor(query, tenant_id, tenant_profile)

            task = Task(
                id=params.get("id", rpc_id),
                message=Message(parts=[TextPart(text=query)]),
                status=TaskStatus(state="completed"),
                artifacts=[TaskArtifact(parts=[DataPart(data=domain_result)])],
                metadata=metadata,
            )

            logger.info("[a2a:%s] task completed", card.name)
            return JSONResponse(
                JsonRpcResponse(id=rpc_id, result=task.model_dump()).model_dump()
            )

        except Exception as exc:
            logger.exception("[a2a:%s] executor failed: %s", card.name, exc)
            return JSONResponse(
                status_code=500,
                content=JsonRpcResponse(
                    id=rpc_id,
                    error={"code": -32603, "message": str(exc)},
                ).model_dump(),
            )

    return app
