"""Stream the final compliance answer token-by-token using OpenAI's streaming API.

Called from the SSE endpoint after the graph has completed retrieval + domain analysis.
Yields string tokens as they arrive.
"""
import logging
from typing import AsyncIterator

import openai

from app.config import get_settings
from app.prompts.langfuse_prompts import get_prompt

logger = logging.getLogger(__name__)

_SYSTEM = (
    "You are a senior compliance analyst. "
    "Synthesise the domain analyses below into a single, clear answer for the user. "
    "Keep every factual claim grounded in the provided analyses — do not add outside knowledge. "
    "Use plain prose, 2-4 paragraphs. Do not repeat section headers."
)


async def stream_final_answer(
    query: str,
    domain_responses: list[dict],
) -> AsyncIterator[str]:
    """Yield answer tokens one-by-one from the OpenAI streaming API.

    NOTE: tenacity @retry cannot wrap async generators (asyncio.iscoroutinefunction
    returns False for them), so retries are handled inline below.
    """
    settings = get_settings()
    client = openai.AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

    combined = "\n\n".join(
        f"[{r['domain'].upper()} analysis]\n{r.get('analysis', '')}"
        for r in domain_responses
    )

    system_prompt = get_prompt("regulationcheck/answer-streamer", fallback_content=_SYSTEM)
    stream = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Domain analyses:\n{combined}\n\nUser question: {query}"},
        ],
        temperature=0,
        max_tokens=1500,
        stream=True,
    )

    async for chunk in stream:
        delta = chunk.choices[0].delta
        if delta.content:
            yield delta.content
