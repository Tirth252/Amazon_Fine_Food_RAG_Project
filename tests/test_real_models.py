"""Integration tests with the real HuggingFace models from the README:

- BAAI/bge-small-en-v1.5 dense embeddings (must be 384-dim, unit norm)
- cross-encoder/ms-marco-MiniLM-L-6-v2 re-ranker

Downloads the models on first run (network required). Anthropic/Pinecone are
still faked — a fake LLM and an in-memory Pinecone stand-in — so this proves
every local stage of the pipeline works with the production models.
Skip with: pytest -m "not integration".
"""

import math

import pytest

from src.chunking import MultiStageChunker
from src.data_loader import dataframe_to_documents, load_reviews
from src.embeddings import build_embeddings
from src.hybrid_retriever import build_hybrid_retriever
from src.rag_pipeline import RAGPipeline
from src.reranker import build_reranker, wrap_with_reranker

from conftest import FakePineconeStore

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def real_embeddings(settings_module):
    return build_embeddings(settings_module)


@pytest.fixture(scope="module")
def settings_module():
    from src.config import Settings

    return Settings(anthropic_api_key="test", pinecone_api_key="test")


def test_embedding_dimension_matches_config(real_embeddings, settings_module):
    vec = real_embeddings.embed_query("great coffee")
    assert len(vec) == settings_module.embedding_dimension == 384
    # normalize_embeddings=True -> unit vectors for cosine similarity
    assert math.isclose(sum(v * v for v in vec), 1.0, rel_tol=1e-3)


def test_dense_semantic_retrieval(real_embeddings, reviews_csv):
    docs = dataframe_to_documents(load_reviews(reviews_csv))
    store = FakePineconeStore(real_embeddings)
    store.add_documents(docs)

    hits = store.similarity_search("my puppy got ill from this kibble", k=3)
    assert any(d.metadata["product_id"] == "DOGFOOD1" for d in hits), (
        "semantic search failed to surface dog-food reviews: "
        + str([d.metadata["product_id"] for d in hits])
    )


def test_cross_encoder_reranker_orders_by_relevance(settings_module, reviews_csv,
                                                    real_embeddings):
    reranker = build_reranker(settings_module)
    docs = dataframe_to_documents(load_reviews(reviews_csv))

    top = reranker.compress_documents(docs, "coffee tastes bitter and burnt")
    assert 0 < len(top) <= settings_module.rerank_top_n
    assert "bitter" in top[0].page_content.lower(), (
        "expected the bitter-coffee review first, got: " + top[0].page_content[:80]
    )


def test_full_local_pipeline_with_real_models(settings_module, reviews_csv,
                                              real_embeddings, fake_llm_factory):
    """chunk -> index -> rewrite(fake LLM) -> hybrid retrieve -> rerank -> answer."""
    docs = dataframe_to_documents(load_reviews(reviews_csv))
    chunks = MultiStageChunker(real_embeddings).split_documents(docs)
    assert len(chunks) >= len(docs)

    store = FakePineconeStore(real_embeddings)
    store.add_documents(chunks)

    llm = fake_llm_factory(
        [
            "complaints about packaging arriving damaged, crushed or leaking",
            "negative",
            "Reviewers report crushed bags and leaking bottles in transit.",
        ]
    )
    pipeline = RAGPipeline(vector_store=store, bm25_documents=chunks,
                           settings=settings_module, llm=llm)
    result = pipeline.ask("Are there complaints about packaging?")

    assert result.target_sentiment == "negative"
    assert 0 < len(result.sources) <= settings_module.rerank_top_n
    assert all(d.metadata["sentiment"] == "negative" for d in result.sources)
    # The re-ranked shortlist should actually be about packaging/shipping damage.
    joined = " ".join(d.page_content.lower() for d in result.sources)
    assert any(w in joined for w in ("crushed", "leaked", "packaging", "damaged")), (
        "re-ranked sources are off-topic: " + joined[:200]
    )


def test_reranker_wraps_hybrid_retriever(settings_module, reviews_csv, real_embeddings):
    docs = dataframe_to_documents(load_reviews(reviews_csv))
    store = FakePineconeStore(real_embeddings)
    store.add_documents(docs)
    hybrid = build_hybrid_retriever(store, docs, settings=settings_module)

    top = wrap_with_reranker(hybrid, settings=settings_module).invoke(
        "rich smooth coffee flavour"
    )
    assert 0 < len(top) <= settings_module.rerank_top_n
    assert top[0].metadata["product_id"] == "COFFEE01"
