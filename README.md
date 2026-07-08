# Amazon Fine Food Insight & Sentiment Engine — RAG

An end-to-end **Retrieval-Augmented Generation** pipeline over the
[Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews/data)
dataset, built with **LangChain** and **Pinecone**.

GitHub: [`Tirth252/Amazon_Fine_Food_RAG_Project`](https://github.com/Tirth252/Amazon_Fine_Food_RAG_Project)

The system turns ~568k unstructured product reviews into a queryable insight
engine: ask a natural-language question and get a grounded, review-based answer
with the exact source reviews it drew from.

## Features

| Stage | What it does | Module |
|-------|--------------|--------|
| **Multi-stage chunking** | Structural pre-split + semantic chunking (driven by an embedding model) to preserve context across lengthy, unstructured reviews | `src/chunking.py` |
| **Hybrid search** | Dense vector embeddings **+ BM25** keyword matching fused via Reciprocal Rank Fusion, with **sentiment-based metadata filtering** | `src/hybrid_retriever.py` |
| **Query rewriting** | LLM layer that clarifies ambiguous intent and infers target sentiment | `src/query_rewriter.py` |
| **Cross-encoder re-ranking** | Jointly scores (query, review) pairs to prioritise the most relevant feedback | `src/reranker.py` |
| **Grounded generation** | Answers questions using only the retrieved reviews (Claude) | `src/rag_pipeline.py` |
| **RAGAS evaluation** | Faithfulness, Answer Relevancy, Context Precision (+ Context Recall) | `src/evaluation.py` |

## Architecture

```
Reviews.csv
   -> clean + derive sentiment            (src/data_loader.py)
   -> multi-stage semantic chunking       (src/chunking.py)
   -> dense embeddings -> Pinecone index  (src/embeddings.py, src/vector_store.py)

question
   -> query rewriting + sentiment intent  (src/query_rewriter.py)
   -> hybrid retrieval (dense + BM25)      (src/hybrid_retriever.py)
   -> cross-encoder re-ranking             (src/reranker.py)
   -> grounded generation (Claude)         (src/rag_pipeline.py)
   -> RAGAS evaluation                     (src/evaluation.py)
```

## Tech stack

- **Orchestration:** LangChain (`langchain`, `-community`, `-experimental`)
- **Vector DB:** Pinecone (serverless, cosine)
- **Embeddings:** HuggingFace `sentence-transformers` (`BAAI/bge-small-en-v1.5`, 384-dim) — runs locally, no API key
- **Re-ranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **LLM:** Anthropic Claude (query rewriting, generation, RAGAS judge)
- **Evaluation:** RAGAS

## Setup

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Get the data** — download `Reviews.csv` from
   [Kaggle](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews/data)
   and place it at `data/Reviews.csv`.

3. **Configure credentials** — copy the example env file and fill it in:
   ```bash
   cp .env.example .env
   # edit .env: ANTHROPIC_API_KEY, PINECONE_API_KEY
   ```

## Usage

### Notebook (recommended)

Open the walkthrough notebook — it runs every stage with explanations:

```bash
jupyter notebook notebooks/amazon_fine_food_rag.ipynb
```

### Programmatic

```python
from src.config import get_settings
from src.data_loader import load_reviews, dataframe_to_documents
from src.embeddings import build_embeddings
from src.chunking import MultiStageChunker
from src.vector_store import get_pinecone_client, ensure_index, build_vector_store, index_documents
from src.rag_pipeline import RAGPipeline

settings = get_settings(); settings.validate()

# Index (run once)
docs = dataframe_to_documents(load_reviews(settings.data_path, sample_size=3000))
embeddings = build_embeddings(settings)
chunks = MultiStageChunker(embeddings).split_documents(docs)

pc = get_pinecone_client(settings)
ensure_index(pc, settings)
store = build_vector_store(embeddings, settings)
index_documents(store, chunks)

# Ask
pipeline = RAGPipeline(vector_store=store, bm25_documents=chunks, settings=settings)
result = pipeline.ask("What do reviewers dislike about the dog food?")
print(result.answer)
for src in result.sources:
    print(src.metadata["sentiment"], src.page_content[:80])
```

## Project layout

```
Amazon_Fine_Food_RAG_Project/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── data/                     # Reviews.csv goes here (git-ignored)
├── notebooks/
│   └── amazon_fine_food_rag.ipynb
└── src/
    ├── config.py             # env-driven configuration
    ├── data_loader.py        # load + clean + sentiment
    ├── chunking.py           # multi-stage semantic chunking
    ├── embeddings.py         # embedding model factory
    ├── vector_store.py       # Pinecone index management
    ├── hybrid_retriever.py   # dense + BM25 hybrid + sentiment filter
    ├── query_rewriter.py     # LLM query rewriting
    ├── reranker.py           # cross-encoder re-ranking
    ├── rag_pipeline.py       # end-to-end pipeline
    └── evaluation.py         # RAGAS metrics
```

## Notes

- The notebook samples a subset of reviews for speed; set `SAMPLE_SIZE = None`
  to index the full dataset.
- Embedding and re-ranker models are downloaded from HuggingFace on first use
  and cached locally.
