"""Cross-encoder re-ranking: over-retrieve cheaply, then rescore the shortlist."""

from __future__ import annotations

from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.retrievers import BaseRetriever

from .config import Settings, get_settings


def build_reranker(settings: Settings | None = None) -> CrossEncoderReranker:
    settings = settings or get_settings()
    model = HuggingFaceCrossEncoder(model_name=settings.reranker_model)
    return CrossEncoderReranker(model=model, top_n=settings.rerank_top_n)


def wrap_with_reranker(
    base_retriever: BaseRetriever,
    settings: Settings | None = None,
) -> ContextualCompressionRetriever:
    return ContextualCompressionRetriever(
        base_compressor=build_reranker(settings),
        base_retriever=base_retriever,
    )
