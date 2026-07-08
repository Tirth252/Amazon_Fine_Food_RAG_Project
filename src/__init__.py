"""Amazon Fine Food Insight & Sentiment Engine — a RAG pipeline over the
Amazon Fine Food Reviews dataset, built with LangChain and Pinecone.

The package is organised to mirror the stages of the pipeline:

    data_loader      -> load + clean reviews, derive sentiment metadata
    chunking         -> multi-stage semantic chunking
    embeddings       -> dense embedding model factory
    vector_store     -> Pinecone index management + upsert
    hybrid_retriever -> dense + BM25 hybrid retrieval with sentiment filtering
    query_rewriter   -> LLM query-rewriting layer for ambiguous intent
    reranker         -> cross-encoder re-ranking of retrieved reviews
    rag_pipeline     -> end-to-end retrieve -> rerank -> generate chain
    evaluation       -> RAGAS metrics (faithfulness, answer relevancy, ...)
"""

from .config import Settings, get_settings

__all__ = ["Settings", "get_settings"]
