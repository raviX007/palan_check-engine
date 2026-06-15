"""OpenAI text-embedding-3-small — 1536-dimensional embeddings."""

import asyncio
import io
import json
import logging

import openai
from app.config import get_settings
from app.utils.retry import retry_openai
from app.tracing.langfuse_spans import observe

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "text-embedding-3-small"
BATCH_SIZE = 100        # for standard API: inputs per request
POLL_INTERVAL = 20      # seconds between batch status checks


def _client() -> openai.AsyncOpenAI:
    return openai.AsyncOpenAI(api_key=get_settings().OPENAI_API_KEY)


async def embed_texts_batch(texts: list[str]) -> list[list[float]]:
    """Embed texts via the OpenAI Batch API.

    Submits all requests in a single batch job — no rate-limit risk, 50% cheaper.
    Polls until the job completes (typically a few minutes for regulatory docs).
    """
    client = _client()

    # Build the JSONL payload in memory — one request per text
    jsonl = "\n".join(
        json.dumps({
            "custom_id": str(i),
            "method": "POST",
            "url": "/v1/embeddings",
            "body": {"model": EMBEDDING_MODEL, "input": text},
        })
        for i, text in enumerate(texts)
    ).encode()

    # Upload the file
    uploaded = await client.files.create(
        file=("embeddings.jsonl", io.BytesIO(jsonl), "application/jsonl"),
        purpose="batch",
    )
    logger.info("[embedder] uploaded batch file %s (%d texts)", uploaded.id, len(texts))

    # Submit the batch job
    batch = await client.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/embeddings",
        completion_window="24h",
    )
    logger.info("[embedder] batch job %s submitted", batch.id)

    # Poll until done
    while batch.status not in ("completed", "failed", "cancelled", "expired"):
        await asyncio.sleep(POLL_INTERVAL)
        batch = await client.batches.retrieve(batch.id)
        logger.info("[embedder] batch %s status: %s", batch.id, batch.status)

    if batch.status != "completed":
        raise RuntimeError(f"Batch embedding job {batch.id} ended with status: {batch.status}")

    # Download and parse results — ordered by custom_id
    raw = await client.files.content(batch.output_file_id)
    embeddings: list[list[float] | None] = [None] * len(texts)
    for line in raw.text.splitlines():
        result = json.loads(line)
        idx = int(result["custom_id"])
        embeddings[idx] = result["response"]["body"]["data"][0]["embedding"]

    # Clean up uploaded input file
    await client.files.delete(uploaded.id)

    return embeddings  # type: ignore[return-value]


@retry_openai
async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed texts via the standard API (used for search queries)."""
    client = _client()
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        response = await client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
        )
        all_embeddings.extend(item.embedding for item in response.data)

    return all_embeddings


@observe(name="embed-query")
@retry_openai
async def embed_query(text: str) -> list[float]:
    """Single query embedding — uses standard API for low latency."""
    client = _client()
    response = await client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text,
    )
    return response.data[0].embedding
