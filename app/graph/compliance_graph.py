import logging

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from app.graph.state import AgentState
from app.graph.router_agent import route_query
from app.graph.retriever import retrieve_chunks
from app.graph.reranker import rerank_chunks
from app.graph.dpdp_agent import analyze_dpdp
from app.graph.labour_agent import analyze_labour
from app.graph.gdpr_agent import analyze_gdpr
from app.graph.synthesis_agent import synthesize

logger = logging.getLogger(__name__)

# Short-term memory: persists full AgentState between turns on the same thread_id.
# Swap MemorySaver for PostgresSaver in production:
#   from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
#   checkpointer = AsyncPostgresSaver.from_conn_string(DATABASE_URL)
_checkpointer = MemorySaver()


def route_to_agents(state: AgentState) -> list[str]:
    agents = []
    if "dpdp" in state["domains"]:
        agents.append("dpdp_agent")
    if "labour" in state["domains"]:
        agents.append("labour_agent")
    if "gdpr" in state["domains"]:
        agents.append("gdpr_agent")
    return agents if agents else ["synthesis"]


# ---------------------------------------------------------------------------
# A2A-aware domain node wrappers
#
# When A2A_MODE=True  → delegates to the remote A2A server for that domain.
# When A2A_MODE=False → runs in-process (same behaviour as before).
# If the A2A server is unreachable at runtime → falls back to in-process so
# the graph never hard-fails just because a domain server isn't running.
# ---------------------------------------------------------------------------

async def _call_via_a2a(domain: str, state: AgentState) -> dict:
    """Try to delegate to the remote A2A server; fall back to in-process."""
    from app.a2a.client import get_domain_client
    import httpx

    client = get_domain_client(domain)
    try:
        result = await client.send_task(
            query=state["query"],
            tenant_id=state["tenant_id"],
            tenant_profile=state.get("tenant_profile") or {},
        )
        logger.info("[a2a] %s agent responded via A2A", domain)
        return {"domain_responses": [result]}
    except (httpx.ConnectError, httpx.TimeoutException) as exc:
        logger.warning("[a2a] %s server unreachable (%s) — falling back to in-process", domain, exc)
        return None  # type: ignore[return-value]


async def dpdp_node(state: AgentState) -> dict:
    from app.config import get_settings
    if get_settings().A2A_MODE:
        result = await _call_via_a2a("dpdp", state)
        if result is not None:
            return result
    return await analyze_dpdp(state)


async def labour_node(state: AgentState) -> dict:
    from app.config import get_settings
    if get_settings().A2A_MODE:
        result = await _call_via_a2a("labour", state)
        if result is not None:
            return result
    return await analyze_labour(state)


async def gdpr_node(state: AgentState) -> dict:
    from app.config import get_settings
    if get_settings().A2A_MODE:
        result = await _call_via_a2a("gdpr", state)
        if result is not None:
            return result
    return await analyze_gdpr(state)


# ---------------------------------------------------------------------------
# Graph definition — structure is identical; only the domain node functions
# changed from direct calls to A2A-aware wrappers above.
# ---------------------------------------------------------------------------

graph = StateGraph(AgentState)

graph.add_node("router", route_query)
graph.add_node("retriever", retrieve_chunks)
graph.add_node("reranker", rerank_chunks)
graph.add_node("dpdp_agent", dpdp_node)
graph.add_node("labour_agent", labour_node)
graph.add_node("gdpr_agent", gdpr_node)
graph.add_node("synthesis", synthesize)

graph.set_entry_point("router")
graph.add_edge("router", "retriever")
graph.add_edge("retriever", "reranker")
graph.add_conditional_edges("reranker", route_to_agents)
graph.add_edge("dpdp_agent", "synthesis")
graph.add_edge("labour_agent", "synthesis")
graph.add_edge("gdpr_agent", "synthesis")
graph.add_edge("synthesis", END)

compliance_graph = graph.compile(checkpointer=_checkpointer)
