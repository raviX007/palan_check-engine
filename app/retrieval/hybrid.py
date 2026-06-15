"""Reciprocal Rank Fusion of vector, BM25, and graph search results."""
import asyncio

from app.retrieval.vector_search import vector_search
from app.retrieval.bm25_search import bm25_search
from app.retrieval.graph_search import graph_search
from app.tracing.langfuse_spans import observe, update_span_metadata


def reciprocal_rank_fusion(result_lists: list[list[dict]], k: int = 60) -> list[dict]:
    scores: dict[str, float] = {}
    docs: dict[str, dict] = {}

    for result_list in result_lists:
        for rank, doc in enumerate(result_list):
            chunk_id = doc["chunk_id"]
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
            docs[chunk_id] = doc

    return sorted(docs.values(), key=lambda d: scores[d["chunk_id"]], reverse=True)


@observe(name="hybrid-search")
async def hybrid_search(query: str, query_embedding: list[float], tenant_id: str, top_k: int = 10) -> list[dict]:
    vector_results, bm25_results, graph_results = await asyncio.gather(
        vector_search(query_embedding, tenant_id),
        bm25_search(query, tenant_id),
        graph_search(query, tenant_id),
    )
    fused = reciprocal_rank_fusion([vector_results, bm25_results, graph_results])[:top_k]
    update_span_metadata({"result_count": len(fused), "tenant_id": tenant_id})
    return fused
