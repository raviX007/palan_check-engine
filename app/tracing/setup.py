import logging
import os

from app.config import get_settings

logger = logging.getLogger(__name__)


def get_langfuse_handler():
    """Return a Langfuse LangChain callback handler, or None if keys are missing."""
    settings = get_settings()
    if not settings.LANGFUSE_PUBLIC_KEY or not settings.LANGFUSE_SECRET_KEY:
        return None

    # Langfuse v4 reads credentials from env vars (OTEL-based, no constructor args)
    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", settings.LANGFUSE_PUBLIC_KEY)
    os.environ.setdefault("LANGFUSE_SECRET_KEY", settings.LANGFUSE_SECRET_KEY)
    os.environ.setdefault("LANGFUSE_HOST", settings.LANGFUSE_HOST)

    try:
        from langfuse.langchain import CallbackHandler
        return CallbackHandler()
    except Exception as e:
        logger.warning("[langfuse] could not create handler: %s", e)
        return None
