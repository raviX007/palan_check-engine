"""
Contextual augmentation — prepends a short LLM-generated context to each section
before embedding, improving retrieval quality (Anthropic Contextual Retrieval, 2024).

Uses the OpenAI Batch API so augmentation calls don't count against synchronous
rate limits and cost 50% less. The augmented text is what gets embedded and stored
in Qdrant; the original content is preserved in PostgreSQL unchanged.
"""

import asyncio
import io
import json
import logging
import re

import openai

from app.config import get_settings
from app.ingest.chunker import SectionData

logger = logging.getLogger(__name__)

_IMAGE_RE = re.compile(r"\[IMAGE\]", re.IGNORECASE)

CONTEXT_MODEL = "gpt-4.1-nano"
CONTEXT_MAX_TOKENS = 150
POLL_INTERVAL = 20  # seconds between batch status checks


def strip_image_tags(text: str) -> str:
    return _IMAGE_RE.sub("", text).strip()


def _build_document_summary(sections: list[SectionData]) -> str:
    parts = []
    for s in sections:
        if s.section_heading:
            parts.append(s.section_heading)
        parts.append(strip_image_tags(s.section_content))
    return "\n\n".join(parts)[:6000]


def _build_prompt(document_text: str, clean_content: str) -> str:
    return (
        f"<document>\n{document_text}\n</document>\n\n"
        f"Here is the section we want to situate within the document:\n"
        f"<section>\n{clean_content[:2000]}\n</section>\n\n"
        "Give a short succinct context (2-3 sentences) to situate this section "
        "within the overall document for improving search retrieval. "
        "Answer only with the context, nothing else."
    )


async def augment_sections(sections: list[SectionData]) -> list[str]:
    """
    Augment all sections via the OpenAI Batch API.
    Falls back to clean content for any section whose batch response fails.
    """
    settings = get_settings()
    client = openai.AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
    document_text = _build_document_summary(sections)

    clean_contents = [strip_image_tags(s.section_content) for s in sections]

    # Build JSONL in memory
    jsonl = "\n".join(
        json.dumps({
            "custom_id": str(i),
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": CONTEXT_MODEL,
                "messages": [{"role": "user", "content": _build_prompt(document_text, clean_contents[i])}],
                "max_tokens": CONTEXT_MAX_TOKENS,
                "temperature": 0.0,
            },
        })
        for i in range(len(sections))
    ).encode()

    # Upload file
    uploaded = await client.files.create(
        file=("augment.jsonl", io.BytesIO(jsonl), "application/jsonl"),
        purpose="batch",
    )
    logger.info("[augment] uploaded batch file %s (%d sections)", uploaded.id, len(sections))

    # Submit batch job
    batch = await client.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    logger.info("[augment] batch job %s submitted", batch.id)

    # Poll until done
    while batch.status not in ("completed", "failed", "cancelled", "expired"):
        await asyncio.sleep(POLL_INTERVAL)
        batch = await client.batches.retrieve(batch.id)
        logger.info("[augment] batch %s status: %s", batch.id, batch.status)

    if batch.status != "completed":
        logger.error("[augment] batch %s ended with status %s — falling back to clean content", batch.id, batch.status)
        return clean_contents

    # Download and parse results
    raw = await client.files.content(batch.output_file_id)
    contexts: list[str | None] = [None] * len(sections)
    for line in raw.text.splitlines():
        result = json.loads(line)
        idx = int(result["custom_id"])
        try:
            contexts[idx] = result["response"]["body"]["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError):
            logger.warning("[augment] missing response for section index %d", idx)

    await client.files.delete(uploaded.id)

    # Prepend context to clean content; fall back to clean content if missing
    return [
        f"{ctx}\n\n{clean_contents[i]}" if ctx else clean_contents[i]
        for i, ctx in enumerate(contexts)
    ]
