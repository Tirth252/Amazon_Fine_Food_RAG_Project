"""Dense embedding model factory.

Uses a HuggingFace ``sentence-transformers`` model so the pipeline runs
end-to-end with no paid embedding API. ``BAAI/bge-small-en-v1.5`` (384-dim) is
a strong, lightweight default for semantic retrieval; swap it via the
``EMBEDDING_MODEL`` env var (remember to update ``embedding_dimension`` in
``config`` if the new model has a different output size).

The same embedding model instance is deliberately shared across three stages —
semantic chunking, Pinecone indexing, and query embedding — so the vectors are
always in a consistent space.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from .config import Settings, get_settings


def build_embeddings(settings: Settings | None = None) -> Embeddings:
    """Return a HuggingFace embedding model.

    ``normalize_embeddings=True`` yields unit vectors, which is what a cosine
    similarity index expects (and what BGE models are trained for).
    """
    settings = settings or get_settings()
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )
