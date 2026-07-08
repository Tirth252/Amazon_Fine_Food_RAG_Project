"""Hybrid retrieval: dense (Pinecone) + BM25, fused with RRF.

Optional sentiment filter is applied to both halves — a Pinecone metadata
filter on the dense side and a corpus pre-filter on BM25.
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
    return {"sentiment": {"$eq": sentiment}} if sentiment else None


def build_hybrid_retriever(
    vector_store: PineconeVectorStore,
    bm25_documents: list[Document],
    settings: Settings | None = None,
    sentiment: Optional[str] = None,
    weights: tuple[float, float] = (0.5, 0.5),
) -> BaseRetriever:
    settings = settings or get_settings()

    corpus = bm25_documents
    if sentiment:
        corpus = [d for d in corpus if d.metadata.get("sentiment") == sentiment]
    bm25 = BM25Retriever.from_documents(corpus or bm25_documents)
    bm25.k = settings.bm25_top_k

    dense = vector_store.as_retriever(
        search_kwargs={"k": settings.dense_top_k, "filter": _sentiment_filter(sentiment)}
    )

    return EnsembleRetriever(retrievers=[dense, bm25], weights=list(weights))
