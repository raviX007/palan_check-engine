"""Parse Marker JSON output into DocumentSection objects."""

import re
import uuid
from dataclasses import dataclass


@dataclass
class SectionData:
    id: uuid.UUID
    section_heading: str | None
    section_content: str
    section_order: int
    section_level: int | None
    parent_section_id: uuid.UUID | None
    start_page: int | None
    end_page: int | None
    block_types: list[str]
    embedding_status: str = "pending"


SKIP_TYPES = {"PageHeader", "PageFooter"}


def _strip_html(html: str) -> str:
    return re.sub(r"<[^>]+>", " ", html or "").strip()


def _get_text(block: dict) -> str:
    md = (block.get("markdown") or "").strip()
    if md:
        return md
    return _strip_html(block.get("html") or "")


def _get_section_level(block: dict) -> int:
    """Infer heading level from markdown (# = 1, ## = 2, ...). Falls back to html tag."""
    md = (block.get("markdown") or "").strip()
    if md.startswith("#"):
        return len(md) - len(md.lstrip("#"))
    html = (block.get("html") or "").strip().lower()
    for lvl in range(1, 7):
        if html.startswith(f"<h{lvl}"):
            return lvl
    return 1


def _flatten_blocks(page: dict, page_num: int) -> list[dict]:
    results = []

    def _walk(block: dict):
        btype = block.get("block_type", "")
        if btype in SKIP_TYPES:
            return
        results.append({
            "block_type": btype,
            "page": page_num,
            "raw": block,
        })
        for child in block.get("children") or []:
            _walk(child)

    for child in page.get("children") or []:
        _walk(child)
    return results


def chunk_marker_json(marker_json: dict) -> list[SectionData]:
    """
    Convert Marker JSON → list of SectionData.
    One SectionData per document section, preserving hierarchy via parent_section_id.
    No splitting — oversized sections are split at embedding time.
    """
    pages = (marker_json.get("json") or {}).get("children") or []

    all_blocks: list[dict] = []
    for i, page in enumerate(pages):
        all_blocks.extend(_flatten_blocks(page, i + 1))

    if not all_blocks:
        return []

    sections: list[SectionData] = []
    heading_stack: list[tuple[int, uuid.UUID]] = []  # (level, section_id)

    current_id: uuid.UUID | None = None
    current_heading: str | None = None
    current_level: int | None = None
    current_parent_id: uuid.UUID | None = None
    current_texts: list[str] = []
    current_block_types: set[str] = set()
    current_start_page: int | None = None
    current_end_page: int | None = None
    section_order = 0

    def _flush() -> None:
        nonlocal section_order
        if current_id is None:
            return
        content = "\n\n".join(t for t in current_texts if t)
        # Skip implicit sections (no heading AND no content)
        if not content.strip() and current_heading is None:
            return
        # Sections with a heading but no body still get saved so FK references hold
        sections.append(SectionData(
            id=current_id,
            section_heading=current_heading,
            section_content=content or current_heading or "",
            section_order=section_order,
            section_level=current_level,
            parent_section_id=current_parent_id,
            start_page=current_start_page,
            end_page=current_end_page,
            block_types=sorted(current_block_types),
        ))
        section_order += 1

    for block in all_blocks:
        btype = block["block_type"]
        page = block["page"]

        if btype == "SectionHeader":
            _flush()

            level = _get_section_level(block["raw"])
            new_id = uuid.uuid4()

            # Pop stack entries at same or deeper level so parent is correct
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()

            parent_id = heading_stack[-1][1] if heading_stack else None
            heading_stack.append((level, new_id))

            current_id = new_id
            current_heading = (_get_text(block["raw"]) or "")[:500] or None
            current_level = level
            current_parent_id = parent_id
            current_texts = []
            current_block_types = set()
            current_start_page = page
            current_end_page = page

        else:
            # Implicit section for content that appears before any heading
            if current_id is None:
                current_id = uuid.uuid4()
                current_heading = None
                current_level = None
                current_parent_id = None
                current_texts = []
                current_block_types = set()
                current_start_page = page
                current_end_page = page

            current_end_page = page

            if btype == "Picture":
                current_block_types.add("picture")
                current_texts.append("[IMAGE]")
            elif btype == "Table":
                current_block_types.add("table")
                text = _get_text(block["raw"])
                if text:
                    current_texts.append(text)
            else:
                current_block_types.add("text")
                text = _get_text(block["raw"])
                if text and len(text) > 10:
                    current_texts.append(text)

    _flush()
    return sections
