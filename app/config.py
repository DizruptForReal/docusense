"""Application settings and structured logging setup.

All runtime configuration is loaded from environment variables (or a local
.env file) via pydantic-settings. No secrets, model names, or index names
should be hardcoded anywhere else in the codebase.
"""

from __future__ import annotations

import logging
import sys
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from pythonjsonlogger import jsonlogger


class Settings(BaseSettings):
    """Strongly-typed application configuration loaded from the environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- OpenAI -----------------------------------------------------------
    openai_api_key: str = Field(..., description="OpenAI API key.")
    openai_embedding_model: str = Field(
        default="text-embedding-3-small",
        description="Embedding model — 1536 dims, must match Pinecone index dimension.",
    )
    openai_chat_model: str = Field(
        default="gpt-4o-mini",
        description="Chat/completion model used for grounded generation.",
    )
    openai_chat_temperature: float = Field(
        default=0.0,
        description="Temperature for generation — 0.0 for grounded, deterministic answers.",
    )

    # --- Pinecone ---------------------------------------------------------
    pinecone_api_key: str = Field(..., description="Pinecone API key.")
    pinecone_index_name: str = Field(
        default="docusense",
        description="Name of the Pinecone serverless index.",
    )
    pinecone_cloud: str = Field(default="aws", description="Pinecone cloud provider.")
    pinecone_region: str = Field(
        default="us-east-1",
        description="Pinecone region — must support serverless tier.",
    )
    pinecone_dimension: int = Field(
        default=1536,
        description="Embedding dimension — must match the embedding model.",
    )
    pinecone_metric: str = Field(default="cosine", description="Similarity metric.")
    pinecone_namespace: str = Field(
        default="default",
        description="Logical namespace inside the index — useful for multi-tenant separation.",
    )

    # --- Chunking ---------------------------------------------------------
    chunk_size: int = Field(default=512, description="Target chunk size in characters.")
    chunk_overlap: int = Field(default=64, description="Overlap between adjacent chunks.")

    # --- Retrieval / RAG --------------------------------------------------
    retrieval_top_k: int = Field(default=5, description="Default number of chunks to retrieve.")
    retrieval_score_threshold: float = Field(
        default=0.2,
        description="Minimum cosine similarity to consider a chunk relevant.",
    )

    # --- Service ----------------------------------------------------------
    app_host: str = Field(default="0.0.0.0", description="FastAPI bind host.")
    app_port: int = Field(default=8000, description="FastAPI bind port.")
    log_level: str = Field(default="INFO", description="Root log level.")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance — env is read exactly once per process."""
    return Settings()


def configure_logging(level: str | None = None) -> None:
    """Install a JSON formatter on the root logger.

    Structured logs are required by the resume's "production-style packaging"
    claim — they keep logs parseable by log aggregators (CloudWatch, Datadog,
    Loki, etc.) without per-service parsing rules.
    """
    settings = get_settings()
    effective_level = (level or settings.log_level).upper()

    handler = logging.StreamHandler(sys.stdout)
    formatter = jsonlogger.JsonFormatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s",
        rename_fields={"asctime": "timestamp", "levelname": "level"},
        timestamp=True,
    )
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(effective_level)

    # Tame noisy third-party loggers so JSON output stays readable.
    for noisy in ("httpx", "httpcore", "openai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
