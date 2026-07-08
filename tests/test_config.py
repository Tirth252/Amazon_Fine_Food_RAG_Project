"""src/config.py — defaults, env overrides, and validation."""

import pytest

from src.config import Settings, get_settings


def test_defaults_match_documented_stack():
    s = Settings(anthropic_api_key="x", pinecone_api_key="y")
    assert s.embedding_model == "BAAI/bge-small-en-v1.5"
    assert s.reranker_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert s.pinecone_index_name == "amazon-fine-food-reviews"
    assert s.embedding_dimension == 384  # bge-small-en-v1.5
    assert s.data_path == "data/Reviews.csv"
    assert s.rerank_top_n <= s.dense_top_k


def test_validate_passes_with_keys():
    Settings(anthropic_api_key="x", pinecone_api_key="y").validate()


def test_validate_reports_missing_keys():
    with pytest.raises(EnvironmentError) as err:
        Settings(anthropic_api_key="", pinecone_api_key="").validate()
    assert "ANTHROPIC_API_KEY" in str(err.value)
    assert "PINECONE_API_KEY" in str(err.value)


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("PINECONE_INDEX_NAME", "my-index")
    monkeypatch.setenv("LLM_MODEL", "claude-test")
    s = Settings()
    assert s.pinecone_index_name == "my-index"
    assert s.llm_model == "claude-test"


def test_get_settings_is_cached():
    assert get_settings() is get_settings()
