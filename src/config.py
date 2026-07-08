"""Configuration loaded from environment / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    pinecone_api_key: str = field(default_factory=lambda: os.getenv("PINECONE_API_KEY", ""))

    pinecone_index_name: str = field(
        default_factory=lambda: os.getenv("PINECONE_INDEX_NAME", "amazon-fine-food-reviews")
    )
    pinecone_cloud: str = field(default_factory=lambda: os.getenv("PINECONE_CLOUD", "aws"))
    pinecone_region: str = field(default_factory=lambda: os.getenv("PINECONE_REGION", "us-east-1"))

    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    )
    reranker_model: str = field(
        default_factory=lambda: os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    )
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "claude-opus-4-8"))

    data_path: str = field(default_factory=lambda: os.getenv("DATA_PATH", "data/Reviews.csv"))

    # bge-small-en-v1.5 -> 384 dims; update if you swap the embedding model.
    embedding_dimension: int = 384
    dense_top_k: int = 20
    bm25_top_k: int = 20
    rerank_top_n: int = 5

    def validate(self) -> None:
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
                f"Missing env vars: {', '.join(missing)}. Copy .env.example to .env."
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
