"""Custom exception hierarchy for RegulationCheck engine."""


class RegulationCheckError(Exception):
    def __init__(self, message: str, error_code: str, details: dict | None = None):
        self.message = message
        self.error_code = error_code
        self.details = details or {}
        super().__init__(message)


class RetrieverError(RegulationCheckError):
    """Search / retrieval failures (Qdrant, BM25)."""


class RerankerError(RegulationCheckError):
    """Reranking failures — non-critical, has fallback."""


class LLMError(RegulationCheckError):
    """LLM call failures (OpenAI, etc.)."""


class RateLimitError(RegulationCheckError):
    """External API rate limit exceeded."""


class InputGuardError(RegulationCheckError):
    """Query blocked by the input guard."""
