"""src/rag_pipeline.py — end-to-end ask() flow with fake LLM and fake vector
store. The cross-encoder re-ranking stage is stubbed here so the test runs
offline; the real model is exercised in test_real_models.py.
"""

import pytest

import src.rag_pipeline as rag_pipeline_mod
from src.chunking import MultiStageChunker
from src.data_loader import dataframe_to_documents, load_reviews
from src.rag_pipeline import RAGPipeline, RAGResult, format_context

from conftest import FakePineconeStore


@pytest.fixture()
def stub_reranker(monkeypatch, settings):
    """Replace the cross-encoder stage with a plain top-n truncation."""

    class _Truncate:
        def __init__(self, retriever, top_n):
            self._retriever, self._top_n = retriever, top_n

        def invoke(self, query):
            return self._retriever.invoke(query)[: self._top_n]

    monkeypatch.setattr(
        rag_pipeline_mod,
        "wrap_with_reranker",
        lambda base_retriever, settings=None: _Truncate(base_retriever, 5),
    )


@pytest.fixture()
def corpus(reviews_csv, embeddings):
    docs = dataframe_to_documents(load_reviews(reviews_csv))
    chunks = MultiStageChunker(embeddings).split_documents(docs)
    store = FakePineconeStore(embeddings)
    store.add_documents(chunks)
    return chunks, store


def test_format_context_includes_metadata_headers():
    from langchain_core.documents import Document

    docs = [
        Document(page_content="Great coffee.",
                 metadata={"product_id": "P1", "score": 5, "sentiment": "positive"}),
        Document(page_content="Terrible tea.",
                 metadata={"product_id": "P2", "score": 1, "sentiment": "negative"}),
    ]
    ctx = format_context(docs)
    assert "[Review 1 | product=P1 | score=5/5 | sentiment=positive]" in ctx
    assert "[Review 2 | product=P2 | score=1/5 | sentiment=negative]" in ctx
    assert "Great coffee." in ctx and "Terrible tea." in ctx


def test_ask_full_flow(corpus, settings, fake_llm_factory, stub_reranker):
    chunks, store = _ = corpus
    llm = fake_llm_factory(
        [
            "complaints about dog food making dogs sick",   # rewrite
            "negative",                                      # sentiment
            "Reviewers report the dog food caused upset stomachs.",  # answer
        ]
    )
    pipeline = RAGPipeline(vector_store=store, bm25_documents=chunks,
                           settings=settings, llm=llm)
    result = pipeline.ask("What do reviewers dislike about the dog food?")

    assert isinstance(result, RAGResult)
    assert result.question == "What do reviewers dislike about the dog food?"
    assert result.rewritten_query == "complaints about dog food making dogs sick"
    assert result.target_sentiment == "negative"
    assert result.answer == "Reviewers report the dog food caused upset stomachs."

    assert 0 < len(result.sources) <= 5
    # Sentiment filter must hold on every returned source.
    assert all(d.metadata["sentiment"] == "negative" for d in result.sources)
    # contexts property mirrors sources for RAGAS.
    assert result.contexts == [d.page_content for d in result.sources]


def test_ask_without_rewriting_or_sentiment(corpus, settings, fake_llm_factory,
                                            stub_reranker):
    chunks, store = corpus
    llm = fake_llm_factory(["Grounded answer."])  # only the answer chain runs
    pipeline = RAGPipeline(vector_store=store, bm25_documents=chunks,
                           settings=settings, llm=llm)
    result = pipeline.ask(
        "coffee flavour", use_query_rewriting=False, use_sentiment_filter=False
    )
    assert result.rewritten_query == "coffee flavour"  # untouched
    assert result.target_sentiment is None
    assert result.answer == "Grounded answer."
    assert result.sources
    sentiments = {d.metadata["sentiment"] for d in result.sources}
    assert len(sentiments) >= 1  # unfiltered retrieval
