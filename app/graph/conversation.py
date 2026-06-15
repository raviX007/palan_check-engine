"""Conversation orchestrator — wires short-term and long-term memory together.

Doc 8 Section 8.5 Practical Flow:
  1. Load long-term context (tenant profile + recent topics) from PostgreSQL
  2. Inject it as system messages into the initial conversation_history
  3. Run the graph with a thread_id so MemorySaver checkpoints state in-process
  4. Save the user query and assistant answer back to PostgreSQL for future sessions

Usage (non-streaming, e.g. for tests or report generation):
    result = await start_conversation(
        query="Does NovaPay need a DPO?",
        tenant_id="11111111-...",
        user_id="user-uuid",
        conversation_id="conv-uuid",   # same ID across turns to continue the conversation
    )
    print(result["final_answer"])

The streaming endpoint in main.py uses the graph directly with the same thread_id
pattern — this module is the non-streaming reference implementation.
"""
import json
import logging
import uuid

from app.graph.compliance_graph import compliance_graph
from app.memory.conversation_store import (
    ensure_conversation,
    load_long_term_context,
    save_messages,
)

logger = logging.getLogger(__name__)


def _build_initial_history(tenant_profile: dict, recent_topics: list[str]) -> list[dict]:
    """Build system messages that inject long-term context into a new conversation.

    These are prepended to conversation_history so every node can see who it's
    talking to, without the user having to re-explain their company.
    """
    profile_summary = (
        f"{tenant_profile.get('name', 'the company')} — "
        f"{tenant_profile.get('industry', 'unknown industry')}, "
        f"{tenant_profile.get('employee_count', '?')} employees, "
        f"jurisdiction: {tenant_profile.get('jurisdiction', 'IN')}"
    )
    messages: list[dict] = [
        {"role": "system", "content": f"Company profile: {profile_summary}"},
    ]
    if recent_topics:
        topics_str = "; ".join(recent_topics[:5])
        messages.append({"role": "system", "content": f"Previously discussed: {topics_str}"})
    return messages


async def start_conversation(
    query: str,
    tenant_id: str,
    user_id: str,
    conversation_id: str | None = None,
) -> dict:
    """Run one compliance query with full memory support.

    - First call with a new conversation_id: loads long-term context from DB and
      injects it as system messages (cold start).
    - Subsequent calls with the same conversation_id/thread_id: MemorySaver
      restores the full state from the previous turn (warm resume).

    Args:
        query:           The user's compliance question.
        tenant_id:       UUID string of the company.
        user_id:         UUID string of the requesting user.
        conversation_id: Persistent conversation ID. Generates a new one if omitted.

    Returns:
        {
            "conversation_id": str,
            "final_answer": str,
            "citations": list,
            "findings": list,
            "domains": list,
        }
    """
    if not conversation_id:
        conversation_id = str(uuid.uuid4())

    # Ensure the conversation row exists in the DB (idempotent)
    await ensure_conversation(conversation_id, tenant_id, user_id)

    # Load long-term context from PostgreSQL
    long_term = await load_long_term_context(tenant_id)
    tenant_profile: dict = long_term["tenant_profile"]
    recent_topics: list[str] = long_term["recent_topics"]

    # Build initial state — only set fields that belong to the NEW turn.
    # MemorySaver will merge these on top of the previous checkpoint (same thread_id).
    # conversation_history uses add reducer, so we only pass the NEW messages here;
    # the checkpointer appends them to the accumulated history from prior turns.
    initial_state = {
        "query": query,
        "tenant_id": tenant_id,
        "tenant_profile": tenant_profile,
        # On first turn: inject long-term context as system messages + user message.
        # On subsequent turns: just the user message (system context already in checkpoint).
        "conversation_history": (
            _build_initial_history(tenant_profile, recent_topics)
            + [{"role": "user", "content": query}]
        ),
        # Reset per-turn working fields
        "domains": [],
        "domain_responses": [],
        "warnings": [],
    }

    # thread_id = conversation_id — same ID resumes the same checkpoint
    config = {"configurable": {"thread_id": conversation_id}}

    logger.info("[conversation] invoking graph thread=%s query=%.60s", conversation_id, query)
    result = await compliance_graph.ainvoke(initial_state, config=config)

    final_answer: str = result.get("final_answer", "")
    citations: list = result.get("citations") or []

    # Append assistant reply to conversation_history in checkpoint by saving it
    # to the DB — future sessions load this via load_long_term_context (recent_topics)
    # and via load_history (full message replay).
    await save_messages(
        conversation_id=conversation_id,
        user_text=query,
        assistant_text=final_answer,
        citations=citations,
    )

    logger.info("[conversation] done thread=%s domains=%s", conversation_id, result.get("domains"))

    return {
        "conversation_id": conversation_id,
        "final_answer": final_answer,
        "citations": citations,
        "findings": result.get("findings") or [],
        "domains": result.get("domains") or [],
    }
