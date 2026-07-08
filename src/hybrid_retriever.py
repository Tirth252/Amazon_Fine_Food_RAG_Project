"""Hybrid search: dense vector embeddings + BM25 keyword matching.

The resume calls for "a hybrid search architecture combining dense vector
embeddings with BM25 keyword matching to enhance retrieval accuracy for complex
product queries and specific sentiment-based filtering."

We implement this with LangChain's :class:`EnsembleRetriever`, which fuses the
ranked results of two retrievers using Reciprocal Rank Fusion:

  * **Dense** — ``PineconeVectorStore`` semantic search (captures meaning /
    paraphrase, e.g. "great for upset stomachs" ~ "settles nausea").
  * **BM25** — in-memory sparse keyword search (nails exact product terms,
    brand names, and rare tokens that dense models blur together).

**Sentiment-based filtering** is supported two ways:
  * the dense retriever accepts a Pinecone metadata ``filter`` (e.g. only
    ``sentiment == "negative"`` reviews), applied server-side; and
  * the BM25 corpus can be pre-filtered to the same subset so both halves of
    the hybrid agree on the candidate pool.
"""

from __future__ import annotations

from typing import Optional

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain.retrievers import EnsembleRetriever
from langchain_pinecone import PineconeVectorStore

from .config import Settings, get_settings


def _sentiment_filter(sentiment: Optional[str]) -> Optional[dict]:
    """Translate a sentiment label into a Pinecone metadata filter."""
    if sentiment is None:
        return None
    return {"sentiment": {"$eq": sentiment}}


def build_hybrid_retriever(
    vector_store: PineconeVectorStore,
    bm25_documents: list[Document],
    settings: Settings | None = None,
    sentiment: Optional[str] = None,
    weights: tuple[float, float] = (0.5, 0.5),
) -> BaseRetriever:
    """Construct a dense + BM25 hybrid retriever.

    Parameters
    ----------
    vector_store
        The Pinecone-backed dense store.
    bm25_documents
        The chunk corpus BM25 indexes in memory. Pass the *same* chunks that
        were upserted to Pinecone so both retrievers see the same universe.
    sentiment
        Optional ``"positive" | "neutral" | "negative"`` filter. Applied to the
        dense retriever (server-side metadata filter) and used to pre-filter the
        BM25 corpus so both agree.
    weights
        (dense, bm25) fusion weights. Bump the BM25 weight for keyword-heavy
        product lookups; bump dense for open-ended sentiment questions.
    """
    settings = settings or get_settings()

    # --- BM25 (sparse keyword) half ---
    corpus = bm25_documents
    if sentiment is not None:
        corpus = [d for d in corpus if d.metadata.get("sentiment") == sentiment]
    # BM25Retriever needs a non-empty corpus; guard the degenerate case.
    bm25 = BM25Retriever.from_documents(corpus or bm25_documents)
    bm25.k = settings.bm25_top_k

    # --- Dense (semantic) half ---
    dense = vector_store.as_retriever(
        search_kwargs={
            "k": settings.dense_top_k,
            "filter": _sentiment_filter(sentiment),
        }
    )

    # --- Fuse via Reciprocal Rank Fusion ---
    return EnsembleRetriever(retrievers=[dense, bm25], weights=list(weights))
