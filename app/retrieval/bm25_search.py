"""PostgreSQL full-text search (ts_rank, BM25-equivalent) across tenant + regulatory docs."""
import logging

import asyncpg
from app.config import get_settings

logger = logging.getLogger(__name__)


async def bm25_search(query: str, tenant_id: str, top_k: int = 20) -> list[dict]:
    settings = get_settings()
    dsn = settings.DATABASE_URL.replace("postgresql+asyncpg://", "postgresql://")
    try:
        conn = await asyncpg.connect(dsn, ssl="require")
    except Exception as e:
        logger.warning("[bm25] could not connect to DB: %s", e)
        return []
    try:
        rows = await conn.fetch(
            """
            SELECT
                ds.id::text              AS chunk_id,
                ds.section_heading,
                ds.section_content       AS content,
                d.filename               AS source,
                d.id::text               AS document_id,
                ds.start_page,
                ts_rank(
                    to_tsvector('english', ds.section_content),
                    plainto_tsquery('english', $1)
                ) AS score
            FROM document_sections ds
            JOIN documents d ON d.id = ds.document_id
            WHERE (d.tenant_id::text = $2 OR d.doc_type = 'regulatory')
              AND to_tsvector('english', ds.section_content) @@ plainto_tsquery('english', $1)
            ORDER BY score DESC
            LIMIT $3
            """,
            query, tenant_id, top_k,
        )
        return [
            {
                "chunk_id": r["chunk_id"],
                "content": r["content"],
                "source": r["source"],
                "score": float(r["score"]),
                "section_heading": r["section_heading"],
                "start_page": r["start_page"],
                "document_id": r["document_id"],
            }
            for r in rows
        ]
    finally:
        await conn.close()
