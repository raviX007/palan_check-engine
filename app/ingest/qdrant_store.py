"""Qdrant vector store operations."""

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    PayloadSchemaType,
)
from app.config import get_settings

COLLECTION = "regulation_check_sections"
VECTOR_SIZE = 1536


def _client() -> QdrantClient:
    settings = get_settings()
    return QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY, timeout=120)


def ensure_collection() -> None:
    """Create collection and required payload indexes if they don't exist."""
    client = _client()
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION not in existing:
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
    for field in ("document_id", "tenant_id", "doc_type"):
        client.create_payload_index(
            collection_name=COLLECTION,
            field_name=field,
            field_schema=PayloadSchemaType.KEYWORD,
        )


def upsert_sections(
    sections: list,            # list[SectionData]
    augmented_texts: list[str],
    embeddings: list[list[float]],
    document_id: str,
    tenant_id: str,
    filename: str,
    doc_type: str,
    jurisdiction: str | None,
    chunk_meta: list[dict | None] | None = None,
) -> None:
    client = _client()
    ensure_collection()

    points = []
    for i, (section, augmented_text, vector) in enumerate(zip(sections, augmented_texts, embeddings)):
        meta = chunk_meta[i] if chunk_meta else None
        payload: dict = {
            "section_id": str(section.id),
            "document_id": document_id,
            "tenant_id": tenant_id,
            "filename": filename,
            "doc_type": doc_type,
            "jurisdiction": jurisdiction,
            "section_heading": section.section_heading,
            "section_content_augmented": augmented_text,
            "section_order": section.section_order,
            "section_level": section.section_level,
            "parent_section_id": str(section.parent_section_id) if section.parent_section_id else None,
            "start_page": section.start_page,
            "end_page": section.end_page,
            "block_types": section.block_types,
            "is_chunk": meta is not None,
        }
        if meta:
            payload["chunk_index"] = meta["chunk_index"]
            payload["chunk_count"] = meta["chunk_count"]
            payload["source_section_id"] = meta["source_section_id"]
        points.append(PointStruct(id=str(section.id), vector=vector, payload=payload))

    batch_size = 25
    for i in range(0, len(points), batch_size):
        client.upsert(collection_name=COLLECTION, points=points[i : i + batch_size])


def delete_document_sections(document_id: str) -> None:
    """Remove all vectors for a document (e.g. on document delete)."""
    client = _client()
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION not in existing:
        return
    ensure_collection()
    client.delete(
        collection_name=COLLECTION,
        points_selector=Filter(
            must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
        ),
    )


def search_tenant_context(
    query_vector: list[float],
    tenant_id: str,
    top_k: int = 20,
) -> list[dict]:
    """Search vectors for tenant's own docs OR any regulatory doc (OR logic)."""
    ensure_collection()  # creates doc_type index if missing
    client = _client()
    query_filter = Filter(
        should=[
            FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id)),
            FieldCondition(key="doc_type", match=MatchValue(value="regulatory")),
        ]
    )
    results = client.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        query_filter=query_filter,
        limit=top_k,
        with_payload=True,
    ).points
    return [
        {
            "chunk_id": r.payload["section_id"],
            "content": r.payload.get("section_content_augmented", ""),
            "source": r.payload.get("filename", ""),
            "score": r.score,
            "section_heading": r.payload.get("section_heading"),
            "start_page": r.payload.get("start_page"),
            "document_id": r.payload.get("document_id", ""),
        }
        for r in results
    ]


def search(
    query_vector: list[float],
    tenant_id: str | None = None,
    doc_type: str | None = None,
    jurisdiction: str | None = None,
    top_k: int = 10,
) -> list[dict]:
    """Vector similarity search with optional payload filters."""
    client = _client()

    must = []
    if tenant_id:
        must.append(FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id)))
    if doc_type:
        must.append(FieldCondition(key="doc_type", match=MatchValue(value=doc_type)))
    if jurisdiction:
        must.append(FieldCondition(key="jurisdiction", match=MatchValue(value=jurisdiction)))

    query_filter = Filter(must=must) if must else None

    results = client.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        query_filter=query_filter,
        limit=top_k,
        with_payload=True,
    ).points

    return [
        {
            "section_id": r.payload["section_id"],
            "document_id": r.payload["document_id"],
            "section_heading": r.payload.get("section_heading"),
            "section_content_augmented": r.payload.get("section_content_augmented"),
            "start_page": r.payload.get("start_page"),
            "filename": r.payload.get("filename"),
            "score": r.score,
        }
        for r in results
    ]
