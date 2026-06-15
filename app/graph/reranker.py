"""Cohere cross-encoder reranker with graceful fallback to RRF order."""
import logging

import cohere

from app.config import get_settings
from app.graph.state import AgentState
from app.utils.retry import retry_cohere
from app.utils.circuit_breaker import cohere_breaker, CircuitOpenError
from app.tracing.langfuse_spans import observe, update_span_metadata

logger = logging.getLogger(__name__)

RERANK_MODEL = "rerank-english-v3.0"
TOP_N = 5


@retry_cohere
def _rerank_with_cohere(query: str, chunks: list[dict], top_n: int) -> list[dict]:
    """Call Cohere rerank API. Returns top_n chunks sorted by relevance score."""
    settings = get_settings()
    if not settings.COHERE_API_KEY:
        raise ValueError("COHERE_API_KEY not set")

    co = cohere.Client(api_key=settings.COHERE_API_KEY)
    documents = [c.get("content", "") for c in chunks]

    response = co.rerank(
        model=RERANK_MODEL,
        query=query,
        documents=documents,
        top_n=top_n,
    )

    return [chunks[item.index] for item in response.results]


@observe(name="cohere-rerank")
async def rerank_chunks(state: AgentState) -> dict:
    chunks = state.get("retrieved_chunks") or []
    query = state.get("query", "")

    if not chunks:
        return {"reranked_chunks": [], "warnings": []}

    try:
        reranked = cohere_breaker.call_sync(_rerank_with_cohere, query, chunks, TOP_N)
        update_span_metadata({"input_count": len(chunks), "output_count": len(reranked), "fallback": False})
        logger.info("[reranker] cohere reranked %d → %d chunks", len(chunks), len(reranked))
        return {"reranked_chunks": reranked, "warnings": []}
    except CircuitOpenError:
        logger.warning("[reranker] cohere circuit open, using RRF top-%d", TOP_N)
        update_span_metadata({"fallback": True, "reason": "circuit_open"})
        return {
            "reranked_chunks": chunks[:TOP_N],
            "warnings": [{"code": "RERANKER_UNAVAILABLE", "message": "The search ranking service is temporarily unavailable. Results may be less precisely ordered.", "severity": "info"}],
        }
    except Exception as e:
        logger.warning("[reranker] cohere failed (%s), using RRF top-%d", e, TOP_N)
        update_span_metadata({"fallback": True, "reason": str(e)})
        return {
            "reranked_chunks": chunks[:TOP_N],
            "warnings": [{"code": "RERANKER_UNAVAILABLE", "message": "The search ranking service is temporarily unavailable. Results may be less precisely ordered.", "severity": "info"}],
        }
