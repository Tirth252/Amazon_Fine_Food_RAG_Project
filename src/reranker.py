"""Cross-encoder re-ranking of retrieved reviews.

Bi-encoder retrieval (dense + BM25) is fast but approximate: it scores the
query and each document independently. A **cross-encoder** instead reads the
(query, review) pair *jointly* and produces a far more accurate relevance
score — at the cost of running once per candidate. We therefore over-retrieve
with the cheap hybrid retriever, then re-rank the shortlist with the
cross-encoder and keep only the top ``n``.

This is wired with LangChain's ``ContextualCompressionRetriever`` +
``CrossEncoderReranker`` so it drops straight into any chain that expects a
retriever.
"""

from __future__ import annotations

from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.retrievers import BaseRetriever

from .config import Settings, get_settings


def build_reranker(settings: Settings | None = None) -> CrossEncoderReranker:
    """Return a cross-encoder compressor that keeps the top-N reviews."""
    settings = settings or get_settings()
    model = HuggingFaceCrossEncoder(model_name=settings.reranker_model)
    return CrossEncoderReranker(model=model, top_n=settings.rerank_top_n)


def wrap_with_reranker(
    base_retriever: BaseRetriever,
    settings: Settings | None = None,
) -> ContextualCompressionRetriever:
    """Wrap a base retriever so its results are cross-encoder re-ranked."""
    return ContextualCompressionRetriever(
        base_compressor=build_reranker(settings),
        base_retriever=base_retriever,
    )
