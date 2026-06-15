"""Persistent conversation storage backed by PostgreSQL.

Short-term memory is handled by LangGraph's MemorySaver checkpointer (in-process,
keyed by thread_id). This module handles long-term memory:
- load_long_term_context(): loads tenant profile + recent topics at session start
- load_history(): loads previous messages for a conversation
- save_messages(): appends user/assistant turns to the DB
"""
import json
import logging
import uuid

import asyncpg

from app.config import get_settings

logger = logging.getLogger(__name__)


async def _pool() -> asyncpg.Pool:
    settings = get_settings()
    dsn = settings.DATABASE_URL.replace("postgresql+asyncpg://", "postgresql://")
    return await asyncpg.create_pool(dsn, ssl="require")


async def load_long_term_context(tenant_id: str) -> dict:
    """Load persistent context from PostgreSQL for a tenant.

    Returns:
        {
            "tenant_profile": {name, slug, jurisdiction, employee_count, ...},
            "recent_topics": ["Asked about DPO requirements", ...],   # last 5 conversation titles
        }

    Called at the START of every new conversation so the agent knows who it's
    talking to without the user having to re-explain their company.
    """
    pool = await _pool()
    try:
        async with pool.acquire() as conn:
            # 1. Company profile (always available)
            tenant_row = await conn.fetchrow(
                """
                SELECT name, slug, jurisdiction, employee_count,
                       city, state, industry, data_types, profile
                FROM tenants WHERE id = $1
                """,
                uuid.UUID(tenant_id),
            )

            if not tenant_row:
                logger.warning("[memory] tenant %s not found, returning empty context", tenant_id)
                return {"tenant_profile": {"id": tenant_id}, "recent_topics": []}

            tenant_profile = {
                "id": tenant_id,
                "name": tenant_row["name"],
                "slug": tenant_row["slug"],
                "jurisdiction": tenant_row["jurisdiction"],
                "employee_count": tenant_row["employee_count"],
                "city": tenant_row["city"],
                "state": tenant_row["state"],
                "industry": tenant_row["industry"],
                "data_types": dict(tenant_row["data_types"] or {}),
                **(dict(tenant_row["profile"] or {})),
            }

            # 2. Titles of the last 5 conversations (what has been discussed before)
            recent_rows = await conn.fetch(
                """
                SELECT title FROM conversations
                WHERE tenant_id = $1 AND title IS NOT NULL
                ORDER BY created_at DESC
                LIMIT 5
                """,
                uuid.UUID(tenant_id),
            )
            recent_topics = [r["title"] for r in recent_rows]

            logger.info(
                "[memory] loaded long-term context for tenant %s: %d recent topics",
                tenant_id, len(recent_topics),
            )
            return {"tenant_profile": tenant_profile, "recent_topics": recent_topics}

    except Exception:
        logger.exception("[memory] load_long_term_context failed for tenant %s", tenant_id)
        return {"tenant_profile": {"id": tenant_id}, "recent_topics": []}
    finally:
        await pool.close()


async def ensure_conversation(conversation_id: str, tenant_id: str, user_id: str) -> None:
    """Upsert a conversation row so foreign-key inserts in save_message() succeed."""
    pool = await _pool()
    try:
        async with pool.acquire() as conn:
            # Resolve user_id: if blank/invalid, fall back to tenant's first user
            resolved_user: uuid.UUID | None = None
            try:
                resolved_user = uuid.UUID(user_id)
            except (ValueError, AttributeError):
                row = await conn.fetchrow(
                    "SELECT id FROM users WHERE tenant_id = $1 ORDER BY created_at LIMIT 1",
                    uuid.UUID(tenant_id),
                )
                if row:
                    resolved_user = row["id"]

            if resolved_user is None:
                logger.warning("[memory] no user found for tenant %s — skipping conversation upsert", tenant_id)
                return

            await conn.execute(
                """
                INSERT INTO conversations (id, tenant_id, user_id)
                VALUES ($1, $2, $3)
                ON CONFLICT (id) DO NOTHING
                """,
                uuid.UUID(conversation_id),
                uuid.UUID(tenant_id),
                resolved_user,
            )
    except Exception:
        logger.exception("[memory] ensure_conversation failed")
    finally:
        await pool.close()


async def load_history(conversation_id: str, limit: int = 10) -> list[dict]:
    """Return the last *limit* messages for a conversation, oldest first.

    Each item is {"role": "user"|"assistant", "content": "..."}.
    Returns [] on any error so the caller can proceed without history.
    """
    pool = await _pool()
    try:
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT role, content FROM messages
                WHERE conversation_id = $1
                ORDER BY created_at DESC
                LIMIT $2
                """,
                uuid.UUID(conversation_id),
                limit,
            )
            history = [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]
            logger.info("[memory] loaded %d history messages for conversation %s", len(history), conversation_id)
            return history
    except Exception:
        logger.exception("[memory] load_history failed for %s", conversation_id)
        return []
    finally:
        await pool.close()


async def save_messages(
    conversation_id: str,
    user_text: str,
    assistant_text: str,
    citations: list | None = None,
) -> None:
    """Append the user question and assistant answer to the conversation."""
    pool = await _pool()
    try:
        async with pool.acquire() as conn:
            cid = uuid.UUID(conversation_id)
            await conn.executemany(
                """
                INSERT INTO messages (id, conversation_id, role, content, citations)
                VALUES ($1, $2, $3, $4, $5)
                """,
                [
                    (uuid.uuid4(), cid, "user", user_text, None),
                    (uuid.uuid4(), cid, "assistant", assistant_text,
                     json.dumps(citations) if citations else None),
                ],
            )
            logger.info("[memory] saved 2 messages for conversation %s", conversation_id)
    except Exception:
        logger.exception("[memory] save_messages failed for %s", conversation_id)
    finally:
        await pool.close()
