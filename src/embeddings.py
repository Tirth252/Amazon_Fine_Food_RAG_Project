"""Dense embedding model (shared across chunking, indexing and querying)."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from .config import Settings, get_settings


def build_embeddings(settings: Settings | None = None) -> Embeddings:
    settings = settings or get_settings()
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},  # unit vectors for cosine
    )
