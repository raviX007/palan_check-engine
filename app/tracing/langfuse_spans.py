"""Langfuse @observe helpers for span-level tracing.

Provides wrappers for the key pipeline steps so each appears as a named
span in the Langfuse trace with latency, metadata, and cost tracking.

Session grouping: pass conversation_id to update_trace_session() once per
request so all spans from the same chat session are grouped in the dashboard.
"""
import logging
import os

from app.config import get_settings

logger = logging.getLogger(__name__)


def _ensure_env() -> bool:
    """Set LANGFUSE_* env vars from settings and return True if keys are present."""
    settings = get_settings()
    if not settings.LANGFUSE_PUBLIC_KEY or not settings.LANGFUSE_SECRET_KEY:
        return False
    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", settings.LANGFUSE_PUBLIC_KEY)
    os.environ.setdefault("LANGFUSE_SECRET_KEY", settings.LANGFUSE_SECRET_KEY)
    os.environ.setdefault("LANGFUSE_HOST", settings.LANGFUSE_HOST)
    return True


def observe(name: str, as_type: str | None = None):
    """Decorator factory: wraps a function with a Langfuse span.

    Langfuse v2/v3 used langfuse.decorators for this. v4 is OTEL-based and
    the decorator API was removed. We return a no-op so the pipeline works
    with any Langfuse version — LangChain calls are traced via CallbackHandler
    regardless.
    """
    def noop_decorator(fn):
        return fn

    if not _ensure_env():
        return noop_decorator

    try:
        from langfuse.decorators import observe as _observe  # type: ignore[import]
        kwargs: dict = {"name": name}
        if as_type:
            kwargs["as_type"] = as_type
        return _observe(**kwargs)
    except ImportError:
        # Langfuse v4+ — decorators removed, tracing via OTEL/CallbackHandler
        return noop_decorator


def update_trace_session(session_id: str, user_id: str | None = None, metadata: dict | None = None) -> None:
    """Attach session_id to the current trace (Langfuse v2/v3 only).

    In Langfuse v4 this is a no-op — session grouping is handled via the
    LangChain CallbackHandler which accepts session_id in its config.
    """
    if not _ensure_env():
        return
    try:
        from langfuse.decorators import langfuse_context  # type: ignore[import]
        langfuse_context.update_current_trace(
            session_id=session_id,
            user_id=user_id,
            metadata=metadata or {},
        )
    except ImportError:
        pass  # v4 — no-op, handled by CallbackHandler
    except Exception as e:
        logger.debug("[langfuse] update_trace_session: %s", e)


def update_span_metadata(metadata: dict) -> None:
    """Attach metadata to the current span (Langfuse v2/v3 only, no-op in v4)."""
    if not _ensure_env():
        return
    try:
        from langfuse.decorators import langfuse_context  # type: ignore[import]
        langfuse_context.update_current_observation(metadata=metadata)
    except ImportError:
        pass
    except Exception as e:
        logger.debug("[langfuse] update_span_metadata: %s", e)
