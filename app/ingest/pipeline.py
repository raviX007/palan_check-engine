"""
Ingest pipeline: PDF bytes → save to disk → Marker → sections → Gemini embeddings → Qdrant + PostgreSQL.

Called by POST /ingest. Runs async so the HTTP response returns immediately
while processing continues in the background.
"""

import logging
import re
import uuid
from pathlib import Path

import asyncpg
import tiktoken
from app.config import get_settings
from app.ingest.marker_client import extract
from app.ingest.chunker import chunk_marker_json, SectionData
from app.ingest.augmenter import augment_sections
from app.ingest.embedder import embed_texts_batch
from app.ingest import qdrant_store
from app.guards.output_guard import register_section, save_registry

logger = logging.getLogger(__name__)

UPLOAD_DIR = Path(get_settings().UPLOAD_DIR)
MAX_TOKENS = 7_500     # hard limit is 8192; leave headroom for edge cases
CHUNK_OVERLAP_TOKENS = 100

_TOKENIZER = tiktoken.get_encoding("cl100k_base")  # encoding used by text-embedding-3-small

# Matches "Section 6(1)", "Article 17", "Rule 12A", "Sec. 3B(2)", etc.
_SECTION_REF_RE = re.compile(
    r"(?:Section|Article|Sec\.?|Art\.?|Rule|Regulation)\s*([\d]+(?:[A-Za-z])?(?:\([^)]{1,10}\))*)",
    re.IGNORECASE,
)


def _detect_law(filename: str, jurisdiction: str | None) -> str:
    """Map a regulatory document filename to the law key used in the registry."""
    name = filename.lower().replace("-", "_").replace(" ", "_")
    if any(kw in name for kw in ("dpdp", "digital_personal", "data_protection")):
        return "dpdp"
    if any(kw in name for kw in ("gdpr", "general_data_protection")):
        return "gdpr"
    if any(kw in name for kw in ("wages", "code_on_wages")):
        return "labour_wages"
    if any(kw in name for kw in ("industrial_relation", "ir_code", "industrial_relations")):
        return "labour_ir"
    if any(kw in name for kw in ("social_security",)):
        return "labour_social_security"
    if any(kw in name for kw in ("osh", "occupational_safety", "occupational_health")):
        return "labour_osh"
    # Fall back to jurisdiction hint
    if jurisdiction == "EU":
        return "gdpr"
    if jurisdiction == "IN":
        return "dpdp"
    return "unknown"


def _index_sections_in_registry(sections: list[SectionData], law_key: str) -> int:
    """Extract section/article refs from headings and add them to the output-guard registry.

    Only headings are scanned — they reliably identify which section we're inside,
    whereas body text may *mention* other sections without defining them.
    Returns the number of unique refs registered.
    """
    count = 0
    for s in sections:
        if not s.section_heading:
            continue
        for match in _SECTION_REF_RE.finditer(s.section_heading):
            register_section(law_key, match.group(1))
            count += 1
    return count


def _split_text(text: str) -> list[str]:
    """Split text into chunks that each fit within MAX_TOKENS.
    Tries paragraph boundaries first; falls back to token-level slicing."""
    token_ids = _TOKENIZER.encode(text)
    if len(token_ids) <= MAX_TOKENS:
        return [text]

    chunks: list[str] = []
    paragraphs = text.split("\n\n")
    current_ids: list[int] = []

    for para in paragraphs:
        para_ids = _TOKENIZER.encode(para + "\n\n")
        if len(current_ids) + len(para_ids) > MAX_TOKENS and current_ids:
            chunks.append(_TOKENIZER.decode(current_ids))
            current_ids = current_ids[-CHUNK_OVERLAP_TOKENS:]
        # If a single paragraph is itself over the limit, slice it by tokens
        if len(para_ids) > MAX_TOKENS:
            for start in range(0, len(para_ids), MAX_TOKENS - CHUNK_OVERLAP_TOKENS):
                chunks.append(_TOKENIZER.decode(para_ids[start : start + MAX_TOKENS]))
        else:
            current_ids.extend(para_ids)

    if current_ids:
        chunks.append(_TOKENIZER.decode(current_ids))
    return chunks or [_TOKENIZER.decode(token_ids[:MAX_TOKENS])]


def _expand_oversized_sections(
    sections: list,
    augmented_texts: list[str],
) -> tuple[list, list[str], list[dict | None]]:
    """
    For any section whose augmented text exceeds MAX_TOKENS, log it and
    replace it with N overlapping chunk entries (each gets a deterministic UUID).
    Sections within the limit pass through unchanged.

    Returns (sections, texts, chunk_meta) where chunk_meta[i] is None for an
    original section or {"chunk_index": i, "chunk_count": n, "source_section_id": str}
    for a split chunk.
    """
    out_sections: list = []
    out_texts: list[str] = []
    out_meta: list[dict | None] = []

    for section, text in zip(sections, augmented_texts):
        token_count = len(_TOKENIZER.encode(text))
        if token_count <= MAX_TOKENS:
            out_sections.append(section)
            out_texts.append(text)
            out_meta.append(None)
            continue

        chunks = _split_text(text)
        logger.warning(
            "[ingest] section %s (%r) is %d tokens — splitting into %d chunks for embedding",
            section.id,
            section.section_heading or "<no heading>",
            token_count,
            len(chunks),
        )
        for i, chunk in enumerate(chunks):
            out_sections.append(SectionData(
                id=uuid.uuid5(section.id, str(i)),
                section_heading=section.section_heading,
                section_content=section.section_content,
                section_order=section.section_order,
                section_level=section.section_level,
                parent_section_id=section.parent_section_id,
                start_page=section.start_page,
                end_page=section.end_page,
                block_types=section.block_types,
            ))
            out_texts.append(chunk)
            out_meta.append({
                "chunk_index": i,
                "chunk_count": len(chunks),
                "source_section_id": str(section.id),
            })

    return out_sections, out_texts, out_meta


async def _get_pg_pool():
    settings = get_settings()
    dsn = settings.DATABASE_URL.replace("postgresql+asyncpg://", "postgresql://")
    # Strip query params (sslmode, channel_binding, etc.) — asyncpg raises a
    # ValueError if sslmode appears in the DSN AND ssl= is passed as a kwarg.
    dsn = dsn.split("?")[0]
    return await asyncpg.create_pool(dsn, ssl="require")


async def run(
    document_id: str,
    file_bytes: bytes,
    filename: str,
    doc_type: str,
    jurisdiction: str | None,
    tenant_id: str,
) -> None:
    settings = get_settings()
    logger.info(f"[ingest] starting {filename} (doc={document_id})")

    # ── 1. Save PDF to disk ───────────────────────────────────────────
    if doc_type == "regulatory":
        dest_dir = UPLOAD_DIR / "regulatory" / (jurisdiction or "unknown")
    else:
        dest_dir = UPLOAD_DIR / tenant_id
    dest_dir.mkdir(parents=True, exist_ok=True)

    suffix = Path(filename).suffix.lower() or ".pdf"
    pdf_path = dest_dir / f"{document_id}{suffix}"
    pdf_path.write_bytes(file_bytes)
    logger.info(f"[ingest] saved PDF to {pdf_path}")

    try:
        # ── 2. Marker extraction ──────────────────────────────────────
        logger.info(f"[ingest] calling Marker API for {filename}")
        marker_result = await extract(pdf_path, settings.MARKER_API_KEY)
        page_count = marker_result.get("page_count") or 0

        # ── 3. Build sections ─────────────────────────────────────────
        sections: list[SectionData] = chunk_marker_json(marker_result)
        logger.info(f"[ingest] {len(sections)} sections from {filename}")

        if not sections:
            # Fallback: use the top-level markdown string as one big section.
            # This handles scanned PDFs or documents where Marker's block-level
            # JSON has empty text but the markdown output still has content.
            fallback_md = (marker_result.get("markdown") or "").strip()
            if fallback_md:
                logger.warning("[ingest] block-level parse yielded 0 sections; using top-level markdown fallback")
                sections = [SectionData(
                    id=uuid.uuid4(),
                    section_heading=None,
                    section_content=fallback_md,
                    section_order=0,
                    section_level=None,
                    parent_section_id=None,
                    start_page=1,
                    end_page=page_count or 1,
                    block_types=["text"],
                )]
            else:
                await _mark_failed(document_id, "No sections extracted — empty or unreadable PDF")
                return

        # ── 3b. Index section refs in output-guard registry ───────────
        if doc_type == "regulatory":
            law_key = _detect_law(filename, jurisdiction)
            if law_key != "unknown":
                n = _index_sections_in_registry(sections, law_key)
                logger.info("[ingest] registered %d section refs under '%s'", n, law_key)
            else:
                logger.warning("[ingest] could not detect law for '%s' — skipping registry", filename)

        # ── 4. Mark document as extracted ─────────────────────────────
        pool = await _get_pg_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "UPDATE documents SET status = 'extracted', page_count = $1 WHERE id = $2",
                page_count,
                uuid.UUID(document_id),
            )

            # ── 5. Save sections to PostgreSQL ────────────────────────
            await conn.executemany(
                """
                INSERT INTO document_sections (
                    id, document_id, section_heading, section_content,
                    section_order, section_level, parent_section_id,
                    start_page, end_page, block_types, embedding_status
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                ON CONFLICT (id) DO NOTHING
                """,
                [
                    (
                        s.id,
                        uuid.UUID(document_id),
                        s.section_heading,
                        s.section_content,
                        s.section_order,
                        s.section_level,
                        s.parent_section_id,
                        s.start_page,
                        s.end_page,
                        s.block_types,
                        s.embedding_status,
                    )
                    for s in sections
                ],
            )

        await pool.close()
        logger.info(f"[ingest] saved {len(sections)} sections to PostgreSQL")

        # ── 6. Augment with context ───────────────────────────────────
        logger.info(f"[ingest] augmenting {len(sections)} sections with context")
        augmented_texts = await augment_sections(sections)

        # ── 7. Expand oversized sections into chunks ──────────────────
        embed_sections, embed_texts_list, chunk_meta = _expand_oversized_sections(sections, augmented_texts)
        if len(embed_sections) != len(sections):
            logger.info(
                "[ingest] %d sections expanded to %d chunks for embedding",
                len(sections), len(embed_sections),
            )

        # ── 8. Embed ──────────────────────────────────────────────────
        logger.info(f"[ingest] embedding {len(embed_sections)} sections/chunks")
        embeddings = await embed_texts_batch(embed_texts_list)

        # ── 9. Save to Qdrant ─────────────────────────────────────────
        logger.info(f"[ingest] upserting to Qdrant")
        qdrant_store.upsert_sections(
            sections=embed_sections,
            augmented_texts=embed_texts_list,
            embeddings=embeddings,
            document_id=document_id,
            tenant_id=tenant_id,
            filename=filename,
            doc_type=doc_type,
            jurisdiction=jurisdiction,
            chunk_meta=chunk_meta,
        )

        # ── 10. Mark document as embedded ─────────────────────────────
        pool = await _get_pg_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE documents
                SET status = 'embedded', storage_path = $1, section_count = $2
                WHERE id = $3
                """,
                str(pdf_path),
                len(sections),
                uuid.UUID(document_id),
            )
            await conn.execute(
                "UPDATE document_sections SET embedding_status = 'completed' WHERE document_id = $1",
                uuid.UUID(document_id),
            )

        await pool.close()
        logger.info(f"[ingest] complete: {filename} — {len(sections)} sections, {page_count} pages")

        # ── 11. Persist section registry to disk ──────────────────────
        if doc_type == "regulatory":
            save_registry()
            logger.info("[ingest] section_registry.json updated")

    except Exception as exc:
        logger.exception(f"[ingest] failed for {document_id}: {exc}")
        await _mark_failed(document_id, str(exc))


async def _mark_failed(document_id: str, reason: str) -> None:
    logger.error("[ingest] marking %s as failed: %s", document_id, reason)
    try:
        pool = await _get_pg_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "UPDATE documents SET status = 'failed' WHERE id = $1",
                uuid.UUID(document_id),
            )
        await pool.close()
    except Exception:
        logger.exception(f"[ingest] could not mark document {document_id} as failed")
