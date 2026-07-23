"""Langfuse Prompt Management — fetch prompts from Langfuse with local fallback.

Instead of hardcoding prompts in source files, we store them in Langfuse
so they can be edited, versioned, and A/B-tested without a code deploy.

Usage:
    from app.prompts.langfuse_prompts import get_prompt

    # Fetches "regulationcheck/router" from Langfuse, compiles {{query}} and {{jurisdiction}},
    # and falls back to prompts/router.txt if Langfuse is unreachable.
    text = get_prompt(
        name="regulationcheck/router",
        fallback_file="router.txt",
        query="Does NovaPay need a DPO?",
        jurisdiction="IN",
    )

Langfuse prompt names (create these in the Langfuse UI → Prompts):
    regulationcheck/router          — router.txt          vars: {{query}}, {{jurisdiction}}
    regulationcheck/dpdp-system     — (hardcoded string)  no vars (static system prompt)
    regulationcheck/labour-system   — (hardcoded string)  no vars
    regulationcheck/gdpr-system     — (hardcoded string)  no vars
    regulationcheck/synthesis       — synthesis.txt       vars: {{domain_responses}}, {{query}}, {{company_name}}, {{jurisdiction}}
    regulationcheck/answer-streamer — (hardcoded string)  no vars

Langfuse uses {{variable}} double-brace syntax.
The local .txt fallback files use {variable} single-brace syntax — handled automatically.
"""
import logging
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

_PROMPTS_DIR = Path(__file__).parent


@lru_cache(maxsize=1)
def _get_langfuse_client():
    """Create a Langfuse client once and reuse it (thread-safe singleton).

    The SDK reads LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, and LANGFUSE_HOST
    from environment variables (set by app/tracing/setup.py at startup).
    Returns None if credentials are missing.
    """
    try:
        from app.config import get_settings
        settings = get_settings()
        if not settings.LANGFUSE_PUBLIC_KEY or not settings.LANGFUSE_SECRET_KEY:
            logger.warning("[prompts] Langfuse keys not set — using local prompt files")
            return None

        from langfuse import Langfuse
        client = Langfuse(
            public_key=settings.LANGFUSE_PUBLIC_KEY,
            secret_key=settings.LANGFUSE_SECRET_KEY,
            host=settings.LANGFUSE_HOST,
        )
        logger.info("[prompts] Langfuse client ready (host=%s)", settings.LANGFUSE_HOST)
        return client
    except Exception as e:
        logger.warning("[prompts] Langfuse client init failed (%s) — using local files", e)
        return None


def get_prompt(
    name: str,
    fallback_file: str = "",
    fallback_content: str = "",
    **variables: str,
) -> str:
    """Fetch a prompt from Langfuse and compile it with the given variables.

    Args:
        name:             Langfuse prompt name, e.g. "regulationcheck/router".
        fallback_file:    Filename inside app/prompts/ to use when Langfuse is
                          unreachable, e.g. "router.txt".
        fallback_content: Hardcoded string to use when there is no local file
                          (e.g. agent system prompts that live in the source code).
        **variables:      Template variables. Langfuse uses {{variable}};
                          local files and fallback_content use {variable}.

    Returns:
        Compiled prompt string ready to pass to the LLM.

    Behaviour:
        1. Try Langfuse → compile with variables → return.
        2. Fall back to local .txt file (fallback_file) if given.
        3. Fall back to hardcoded string (fallback_content) if given.
        4. Raise RuntimeError if all three fail.
    """
    client = _get_langfuse_client()

    if client is not None:
        try:
            lf_prompt = client.get_prompt(name)
            compiled = lf_prompt.compile(**variables) if variables else lf_prompt.prompt
            logger.debug("[prompts] '%s' loaded from Langfuse", name)
            print(f"[Langfuse] prompt '{name}' fetched from Langfuse", flush=True)
            return compiled
        except Exception as e:
            logger.warning("[prompts] Langfuse fetch failed for '%s' (%s) — falling back", name, e)

    # Fallback 1: local .txt file
    if fallback_file:
        path = _PROMPTS_DIR / fallback_file
        if path.exists():
            template = path.read_text()
            result = template.format(**variables) if variables else template
            logger.debug("[prompts] '%s' loaded from local file %s", name, fallback_file)
            print(f"[Langfuse] prompt '{name}' loaded from local file ({fallback_file})", flush=True)
            return result
        logger.warning("[prompts] fallback file '%s' not found", path)

    # Fallback 2: hardcoded string (for agent system prompts with no .txt file)
    if fallback_content:
        result = fallback_content.format(**variables) if variables else fallback_content
        logger.debug("[prompts] '%s' loaded from hardcoded fallback", name)
        print(f"[Langfuse] prompt '{name}' loaded from hardcoded fallback", flush=True)
        return result

    raise RuntimeError(
        f"Could not load prompt '{name}': Langfuse unreachable and no local fallback available."
    )
