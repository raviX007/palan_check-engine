"""Qdrant vector search — tenant docs OR regulatory docs (OR filter)."""
from app.ingest.qdrant_store import search_tenant_context


async def vector_search(query_embedding: list[float], tenant_id: str, top_k: int = 20) -> list[dict]:
    return search_tenant_context(query_embedding, tenant_id, top_k)
