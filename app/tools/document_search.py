"""Search company-uploaded docs and regulatory chunks via hybrid search."""
import logging

from langchain_core.tools import tool

from app.ingest.embedder import embed_query
from app.retrieval.hybrid import hybrid_search

logger = logging.getLogger(__name__)


def build_document_search_tool(tenant_id: str):
    """Return a tenant-scoped search_company_documents tool."""

    @tool
    async def search_company_documents(query: str, source_filter: str = "") -> list[dict]:
        """Search company-uploaded policy documents and regulatory knowledge base.

        Args:
            query: What to look for, e.g. 'privacy policy consent clause' or 'data retention period'
            source_filter: Optional keyword to narrow results by source name, e.g. 'dpdp', 'labour', 'gdpr'

        Returns:
            List of relevant document chunks with content, source, section, and page info
        """
        try:
            embedding = await embed_query(query)
            chunks = await hybrid_search(
                query=query,
                query_embedding=embedding,
                tenant_id=tenant_id,
                top_k=8,
            )
            if source_filter:
                filtered = [c for c in chunks if source_filter.lower() in (c.get("source") or "").lower()]
                chunks = filtered or chunks  # fall back to unfiltered if nothing matches
            return [
                {
                    "content": (c.get("content") or "")[:1000],
                    "source": c.get("source", ""),
                    "section": c.get("section_heading", ""),
                    "page": c.get("start_page"),
                    "score": round(c.get("score", 0), 4),
                }
                for c in chunks[:5]
            ]
        except Exception as e:
            logger.error("[search_company_documents] failed: %s", e)
            return []

    return search_company_documents
