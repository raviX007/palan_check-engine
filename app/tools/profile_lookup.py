"""Fetch tenant profile from Neon DB with fallback to in-memory state."""
import logging

import asyncpg
from langchain_core.tools import tool

from app.config import get_settings

logger = logging.getLogger(__name__)


async def _fetch_profile_from_db(tenant_id: str) -> dict | None:
    settings = get_settings()
    if not settings.DATABASE_URL:
        return None
    dsn = settings.DATABASE_URL.replace("postgresql+asyncpg://", "postgresql://")
    try:
        conn = await asyncpg.connect(dsn, ssl="require")
    except Exception as e:
        logger.warning("[profile_lookup] DB connect failed: %s", e)
        return None
    try:
        row = await conn.fetchrow(
            """
            SELECT name, slug, jurisdiction, employee_count, city, state, industry, data_types, profile
            FROM tenants
            WHERE id::text = $1
            LIMIT 1
            """,
            tenant_id,
        )
        if row is None:
            return None
        return {
            "company_name": row["name"],
            "slug": row["slug"],
            "jurisdiction": row["jurisdiction"],
            "employee_count": row["employee_count"],
            "city": row["city"],
            "state": row["state"],
            "industry": row["industry"],
            "data_types": dict(row["data_types"]) if row["data_types"] else {},
            **(dict(row["profile"]) if row["profile"] else {}),
        }
    except Exception as e:
        logger.warning("[profile_lookup] query failed: %s", e)
        return None
    finally:
        await conn.close()


def build_profile_lookup_tool(tenant_id: str, tenant_profile: dict):
    """Return a get_tenant_profile tool.

    Tries the Neon DB first; falls back to the profile already in AgentState
    so the tool never hard-fails during a compliance run.
    """

    @tool
    async def get_tenant_profile(field: str = "") -> dict:
        """Get the company's profile information needed for compliance analysis.

        Fetches live data from the database; falls back to cached state if DB is unavailable.

        Args:
            field: Specific field to retrieve — 'company_name', 'industry', 'employee_count',
                   'jurisdiction', 'city', 'state', 'data_types', etc.
                   Leave empty to get the full profile.

        Returns:
            The requested field value or the full profile dict
        """
        profile = await _fetch_profile_from_db(tenant_id) or tenant_profile or {}
        if field and field in profile:
            return {field: profile[field]}
        return profile

    return get_tenant_profile
