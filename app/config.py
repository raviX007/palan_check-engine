from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # LLM
    GOOGLE_API_KEY: str = ""
    OPENAI_API_KEY: str = ""

    # Database
    DATABASE_URL: str = ""

    # Marker (PDF extraction)
    MARKER_API_KEY: str = ""

    # Qdrant
    QDRANT_URL: str = ""
    QDRANT_API_KEY: str = ""

    # Cohere
    COHERE_API_KEY: str = ""

    # Redis LangCache (semantic cache)
    LANGCACHE_API_URL: str = ""
    LANGCACHE_CACHE_ID: str = ""
    LANGCACHE_API_KEY: str = ""
    LANGCACHE_SIMILARITY_THRESHOLD: float = 0.92

    # Langfuse
    LANGFUSE_PUBLIC_KEY: str = ""
    LANGFUSE_SECRET_KEY: str = ""
    LANGFUSE_HOST: str = "https://cloud.langfuse.com"

    # CORS
    CORS_ORIGINS: str = "http://localhost:3000"

    # File storage — overridden to /app/uploads via ENV in Dockerfile for Docker.
    # Default "uploads" is relative to CWD, so running from regulation-check-engine/ locally
    # creates regulation-check-engine/uploads/ without needing anything in .env.
    UPLOAD_DIR: str = "uploads"

    # A2A — Agent-to-Agent protocol
    # Set A2A_MODE=true to route domain agent calls to remote A2A servers.
    # When false (default), domain agents run in-process (same as before).
    A2A_MODE: bool = False
    DPDP_AGENT_URL: str = "http://localhost:8002"
    LABOUR_AGENT_URL: str = "http://localhost:8003"
    GDPR_AGENT_URL: str = "http://localhost:8004"

    class Config:
        env_file = ".env"


@lru_cache
def get_settings() -> Settings:
    return Settings()
