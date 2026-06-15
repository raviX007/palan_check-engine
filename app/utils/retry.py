"""Tenacity retry decorators for external API calls.

Usage:
    @retry_openai
    async def my_openai_call(): ...

    @retry_cohere
    def my_cohere_call(): ...
"""
import logging

import openai
import tenacity

logger = logging.getLogger(__name__)

retry_openai = tenacity.retry(
    retry=tenacity.retry_if_exception_type((
        openai.RateLimitError,
        openai.APITimeoutError,
        openai.APIConnectionError,
        openai.InternalServerError,
    )),
    wait=tenacity.wait_exponential(multiplier=1, min=1, max=60),
    stop=tenacity.stop_after_attempt(5),
    before_sleep=tenacity.before_sleep_log(logger, logging.WARNING),
    reraise=True,
)

# Cohere exceptions are imported lazily to avoid hard dependency at module load
def _is_cohere_retryable(exc: BaseException) -> bool:
    try:
        import cohere
        return isinstance(exc, (
            cohere.TooManyRequestsError,
            cohere.InternalServerError,
            ConnectionError,
        ))
    except ImportError:
        return isinstance(exc, ConnectionError)


retry_cohere = tenacity.retry(
    retry=tenacity.retry_if_exception(_is_cohere_retryable),
    wait=tenacity.wait_exponential(multiplier=1, min=1, max=30),
    stop=tenacity.stop_after_attempt(3),
    before_sleep=tenacity.before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
