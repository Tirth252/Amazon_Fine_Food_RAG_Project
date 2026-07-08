"""src/hybrid_retriever.py — RRF fusion of dense + BM25 with sentiment filter."""

from src.chunking import MultiStageChunker
from src.data_loader import dataframe_to_documents, load_reviews
from src.hybrid_retriever import _sentiment_filter, build_hybrid_retriever

from conftest import FakePineconeStore


def _build_corpus(reviews_csv, embeddings):
    docs = dataframe_to_documents(load_reviews(reviews_csv))
    chunks = MultiStageChunker(embeddings).split_documents(docs)
    store = FakePineconeStore(embeddings)
    store.add_documents(chunks)
    return chunks, store


def test_sentiment_filter_shape():
    assert _sentiment_filter(None) is None
    assert _sentiment_filter("negative") == {"sentiment": {"$eq": "negative"}}


def test_hybrid_returns_relevant_docs(reviews_csv, embeddings, settings):
    chunks, store = _build_corpus(reviews_csv, embeddings)
    hybrid = build_hybrid_retriever(store, chunks, settings=settings)

    hits = hybrid.invoke("coffee tastes bitter and burnt")
    assert hits, "hybrid retriever returned nothing"
    top_products = {d.metadata["product_id"] for d in hits[:3]}
    assert "COFFEE01" in top_products, f"expected coffee reviews on top, got {top_products}"


def test_sentiment_filter_applies_to_both_halves(reviews_csv, embeddings, settings):
    chunks, store = _build_corpus(reviews_csv, embeddings)
    hybrid = build_hybrid_retriever(store, chunks, settings=settings, sentiment="negative")

    hits = hybrid.invoke("dog food problems upset stomach")
    assert hits
    assert all(d.metadata["sentiment"] == "negative" for d in hits), (
        "sentiment filter leaked non-negative docs: "
        + str({d.metadata["sentiment"] for d in hits})
    )


def test_bm25_keyword_match_surfaces_rare_token(reviews_csv, embeddings, settings):
    chunks, store = _build_corpus(reviews_csv, embeddings)
    hybrid = build_hybrid_retriever(store, chunks, settings=settings)

    hits = hybrid.invoke("kibble smelled rancid")
    assert any("rancid" in d.page_content for d in hits[:3])
