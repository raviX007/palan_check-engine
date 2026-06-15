"""Datalab Marker API — submit PDF, poll until complete, return parsed JSON."""

import asyncio
import logging
import mimetypes
import httpx
from pathlib import Path

logger = logging.getLogger(__name__)

MARKER_BASE = "https://www.datalab.to/api/v1/marker"
POLL_INTERVAL = 5   # seconds between polls
MAX_POLLS = 60      # 5 min timeout
_SUBMIT_SEMAPHORE = asyncio.Semaphore(3)  # Marker concurrent submission limit


async def submit_pdf(pdf_path: Path, api_key: str) -> str:
    """Upload file to Marker, return request_id."""
    mime_type = mimetypes.guess_type(pdf_path.name)[0] or "application/octet-stream"
    async with _SUBMIT_SEMAPHORE:
        async with httpx.AsyncClient(timeout=60) as client:
            with open(pdf_path, "rb") as f:
                resp = await client.post(
                    MARKER_BASE,
                    headers={"X-API-Key": api_key},
                    files={"file": (pdf_path.name, f, mime_type)},
                    data={
                        "output_format": "json",
                        "paginate": "true",
                        "force_ocr": "false",
                        "use_llm": "false",
                        "skip_cache": "false",
                        "disable_image_extraction": "true",
                        "max_pages": "2000",
                    },
                )
        if not resp.is_success:
            logger.error("[marker] submit failed %s — %s: %s", pdf_path.name, resp.status_code, resp.text[:300])
        resp.raise_for_status()
        data = resp.json()

    if not data.get("success"):
        raise RuntimeError(f"Marker submit failed: {data.get('error')}")
    return data["request_id"]


async def poll_result(request_id: str, api_key: str) -> dict:
    """Poll until complete, return the full result dict."""
    url = f"{MARKER_BASE}/{request_id}"
    async with httpx.AsyncClient(timeout=30) as client:
        for _ in range(MAX_POLLS):
            resp = await client.get(url, headers={"X-API-Key": api_key})
            resp.raise_for_status()
            data = resp.json()
            if data.get("status") == "complete":
                if not data.get("success"):
                    raise RuntimeError(f"Marker processing failed: {data.get('error')}")
                return data
            await asyncio.sleep(POLL_INTERVAL)

    raise TimeoutError(f"Marker job {request_id} did not complete in time")


async def extract(pdf_path: Path, api_key: str) -> dict:
    """Full flow: submit → poll → return result."""
    request_id = await submit_pdf(pdf_path, api_key)
    return await poll_result(request_id, api_key)
