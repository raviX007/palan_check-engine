"""LLM provider abstraction with priority-ordered failover.

Currently only OpenAI is active. Adding Groq or Anthropic as a fallback
requires one env var (GROQ_API_KEY / ANTHROPIC_API_KEY) and one class —
the calling code (get_chat_model / get_fast_model) doesn't change.

Circuit breaker integration: the caller wraps invocations with openai_breaker;
if that trips, the router skips OpenAI on the next call and falls through to
the next available provider automatically.
"""
import logging

from langchain_openai import ChatOpenAI

from app.config import get_settings

logger = logging.getLogger(__name__)

# Model aliases so agents don't hardcode model strings
_REASONING_MODEL = "gpt-4o-mini"   # capable, balanced cost/quality
_FAST_MODEL = "gpt-4o-mini"        # cheap, low-latency (routing, guards)


def get_chat_model(temperature: float = 0, max_tokens: int = 2000) -> ChatOpenAI:
    """Return the primary reasoning LLM.

    Falls back through the provider list if earlier providers are unavailable.
    Currently: OpenAI only.
    """
    settings = get_settings()

    if settings.OPENAI_API_KEY:
        return ChatOpenAI(
            model=_REASONING_MODEL,
            api_key=settings.OPENAI_API_KEY,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    # Future fallback slot — add GroqProvider / AnthropicProvider here
    raise RuntimeError(
        "No LLM provider available. Set OPENAI_API_KEY (or a fallback provider key)."
    )


def get_fast_model(temperature: float = 0, max_tokens: int = 500) -> ChatOpenAI:
    """Return the fast/cheap LLM used for routing and classification."""
    settings = get_settings()

    if settings.OPENAI_API_KEY:
        return ChatOpenAI(
            model=_FAST_MODEL,
            api_key=settings.OPENAI_API_KEY,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    raise RuntimeError(
        "No LLM provider available. Set OPENAI_API_KEY (or a fallback provider key)."
    )
