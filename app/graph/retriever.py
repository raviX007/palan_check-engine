import logging

from app.graph.state import AgentState
from app.ingest.embedder import embed_query
from app.retrieval.hybrid import hybrid_search
from app.utils.circuit_breaker import openai_breaker, qdrant_breaker, CircuitOpenError

logger = logging.getLogger(__name__)


async def retrieve_chunks(state: AgentState) -> dict:
    query = state["query"]
    tenant_id = state["tenant_id"]

    try:
        embedding = await openai_breaker.call(embed_query, query)
    except CircuitOpenError as e:
        logger.error("[retriever] OpenAI circuit open: %s", e)
        return {
            "retrieved_chunks": [],
            "warnings": [{"code": "EMBEDDING_SERVICE_UNAVAILABLE", "message": "The search embedding service is temporarily unavailable. Document retrieval was skipped — the response is based on general knowledge only.", "severity": "warning"}],
        }

    try:
        chunks = await qdrant_breaker.call(hybrid_search, query=query, query_embedding=embedding, tenant_id=tenant_id, top_k=15)
    except CircuitOpenError as e:
        logger.error("[retriever] Qdrant circuit open: %s", e)
        return {
            "retrieved_chunks": [],
            "warnings": [{"code": "VECTOR_DB_UNAVAILABLE", "message": "The document search service is temporarily unavailable. The response may not reflect your uploaded policy documents.", "severity": "warning"}],
        }

    if not chunks:
        logger.warning("[retriever] no chunks found for tenant %s", tenant_id)
        return {
            "retrieved_chunks": [],
            "warnings": [{"code": "NO_CHUNKS_RETRIEVED", "message": "No relevant sections were found in your policy documents for this query. The response is based on general compliance knowledge only.", "severity": "warning"}],
        }

    logger.info("[retriever] fetched %d chunks for tenant %s", len(chunks), tenant_id)
    return {"retrieved_chunks": chunks, "warnings": []}
