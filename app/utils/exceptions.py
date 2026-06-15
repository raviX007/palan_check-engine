"""Custom exception hierarchy for PalanCheck engine."""


class PalanCheckError(Exception):
    def __init__(self, message: str, error_code: str, details: dict | None = None):
        self.message = message
        self.error_code = error_code
        self.details = details or {}
        super().__init__(message)


class RetrieverError(PalanCheckError):
    """Search / retrieval failures (Qdrant, BM25)."""


class RerankerError(PalanCheckError):
    """Reranking failures — non-critical, has fallback."""


class LLMError(PalanCheckError):
    """LLM call failures (OpenAI, etc.)."""


class RateLimitError(PalanCheckError):
    """External API rate limit exceeded."""


class InputGuardError(PalanCheckError):
    """Query blocked by the input guard."""
