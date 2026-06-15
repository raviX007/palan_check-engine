"""Semantic cache backed by Redis LangCache.

LangCache handles its own embeddings and vector similarity internally.
We call its REST API — no local vector computation needed.

Cache is skipped silently when LANGCACHE_API_URL / LANGCACHE_CACHE_ID
/ LANGCACHE_API_KEY are not configured, so the pipeline never breaks in
local dev without a Redis Cloud account.
"""
import logging

import httpx

from app.config import get_settings
from app.tracing.langfuse_spans import update_span_metadata

logger = logging.getLogger(__name__)


def _is_configured() -> bool:
    s = get_settings()
    return bool(s.LANGCACHE_API_URL and s.LANGCACHE_CACHE_ID and s.LANGCACHE_API_KEY)


def _headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {get_settings().LANGCACHE_API_KEY}",
        "Content-Type": "application/json",
    }


async def cache_lookup(query: str) -> dict | None:
    """Check LangCache for a semantically similar previous query.

    Returns {"answer": str, "from_cache": True} on hit, None on miss.
    Swallows all errors so a cache failure never blocks the pipeline.
    """
    if not _is_configured():
        return None

    settings = get_settings()
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(
                f"{settings.LANGCACHE_API_URL}/caches/{settings.LANGCACHE_CACHE_ID}/search",
                headers=_headers(),
                json={"query": query, "threshold": settings.LANGCACHE_SIMILARITY_THRESHOLD},
            )
        if resp.status_code == 200:
            data = resp.json()
            hits = data.get("hits") or []
            if hits:
                hit = hits[0]
                update_span_metadata({
                    "cache_hit": True,
                    "similarity_score": round(hit.get("similarity", 0), 4),
                    "original_query": hit.get("prompt", ""),
                })
                return {"answer": hit["response"], "from_cache": True}
    except Exception as e:
        logger.warning("[cache] lookup failed: %s", e)

    update_span_metadata({"cache_hit": False})
    return None


async def cache_store(query: str, answer: str) -> None:
    """Store a query-answer pair in LangCache for future reuse.

    Swallows all errors — a store failure must never affect the response.
    """
    if not _is_configured():
        return

    settings = get_settings()
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            await client.post(
                f"{settings.LANGCACHE_API_URL}/caches/{settings.LANGCACHE_CACHE_ID}/entries",
                headers=_headers(),
                json={"prompt": query, "response": answer},
            )
    except Exception as e:
        logger.warning("[cache] store failed: %s", e)
