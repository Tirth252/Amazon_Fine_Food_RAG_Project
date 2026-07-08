"""Central configuration, loaded from environment variables / a `.env` file.

Every tunable in the pipeline lives here so the notebook and the modules read
from a single source of truth. Call :func:`get_settings` to obtain a cached
:class:`Settings` instance.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

from dotenv import load_dotenv

# Load variables from a local .env file if present (no-op in production envs
# where the variables are already exported).
load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Immutable bundle of configuration values."""

    # --- Credentials ---
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    pinecone_api_key: str = field(default_factory=lambda: os.getenv("PINECONE_API_KEY", ""))

    # --- Pinecone index ---
    pinecone_index_name: str = field(
        default_factory=lambda: os.getenv("PINECONE_INDEX_NAME", "amazon-fine-food-reviews")
    )
    pinecone_cloud: str = field(default_factory=lambda: os.getenv("PINECONE_CLOUD", "aws"))
    pinecone_region: str = field(default_factory=lambda: os.getenv("PINECONE_REGION", "us-east-1"))

    # --- Models ---
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    )
    reranker_model: str = field(
        default_factory=lambda: os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    )
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "claude-opus-4-8"))

    # --- Data ---
    data_path: str = field(default_factory=lambda: os.getenv("DATA_PATH", "data/Reviews.csv"))

    # --- Retrieval knobs ---
    # BAAI/bge-small-en-v1.5 emits 384-dim vectors; change if you swap models.
    embedding_dimension: int = 384
    # Number of candidates each retriever contributes before fusion / rerank.
    dense_top_k: int = 20
    bm25_top_k: int = 20
    # Final number of reviews kept after cross-encoder re-ranking.
    rerank_top_n: int = 5

    def validate(self) -> None:
        """Raise a helpful error if a required secret is missing."""
        missing = [
            name
            for name, value in (
                ("ANTHROPIC_API_KEY", self.anthropic_api_key),
                ("PINECONE_API_KEY", self.pinecone_api_key),
            )
            if not value
        ]
        if missing:
            raise EnvironmentError(
                "Missing required environment variables: "
                + ", ".join(missing)
                + ". Copy .env.example to .env and fill them in."
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached :class:`Settings` instance."""
    return Settings()
