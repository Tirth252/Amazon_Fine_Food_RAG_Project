"""RAG pipeline evaluation with RAGAS.

The resume calls for "rigorous RAG pipeline evaluation using RAGAS to quantify
metrics such as Faithfulness, Answer Relevancy, and Context Precision, ensuring
reliable, ground-truth-based responses."

RAGAS scores a RAG system on a per-question basis using an LLM judge + an
embedding model. We wrap our Anthropic chat model and the same HuggingFace
embeddings the pipeline uses, so evaluation runs on the same stack as retrieval.

Metrics computed:
  * **faithfulness**       — is every claim in the answer supported by the
                             retrieved context? (hallucination detector)
  * **answer_relevancy**   — does the answer actually address the question?
  * **context_precision**  — are the retrieved reviews relevant / well-ranked?
  * **context_recall**     — did retrieval surface the info needed for the
                             ground-truth answer? (needs a reference answer)
"""

from __future__ import annotations

from typing import Optional, Sequence

from datasets import Dataset
from langchain_core.embeddings import Embeddings
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from .config import Settings, get_settings
from .query_rewriter import build_llm
from .rag_pipeline import RAGPipeline, RAGResult


def build_evaluation_dataset(
    results: Sequence[RAGResult],
    ground_truths: Optional[Sequence[str]] = None,
) -> Dataset:
    """Assemble a HuggingFace ``Dataset`` in the schema RAGAS expects.

    ``ground_truths`` is optional; provide reference answers to unlock
    ``context_recall``. Without them, only reference-free metrics are meaningful.
    """
    data = {
        "question": [r.question for r in results],
        "answer": [r.answer for r in results],
        "contexts": [r.contexts for r in results],
    }
    if ground_truths is not None:
        data["ground_truth"] = list(ground_truths)
    return Dataset.from_dict(data)


def evaluate_pipeline(
    dataset: Dataset,
    embeddings: Embeddings,
    settings: Settings | None = None,
    include_context_recall: bool = False,
):
    """Run RAGAS over an evaluation dataset and return the score object.

    Set ``include_context_recall=True`` only when the dataset carries a
    ``ground_truth`` column.
    """
    settings = settings or get_settings()

    judge = LangchainLLMWrapper(build_llm(settings))
    judge_embeddings = LangchainEmbeddingsWrapper(embeddings)

    metrics = [faithfulness, answer_relevancy, context_precision]
    if include_context_recall:
        metrics.append(context_recall)

    return evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=judge,
        embeddings=judge_embeddings,
    )


def evaluate_questions(
    pipeline: RAGPipeline,
    questions: Sequence[str],
    embeddings: Embeddings,
    ground_truths: Optional[Sequence[str]] = None,
    settings: Settings | None = None,
    **ask_kwargs,
):
    """Convenience: run the pipeline over ``questions`` then score with RAGAS."""
    results = [pipeline.ask(q, **ask_kwargs) for q in questions]
    dataset = build_evaluation_dataset(results, ground_truths=ground_truths)
    scores = evaluate_pipeline(
        dataset,
        embeddings=embeddings,
        settings=settings,
        include_context_recall=ground_truths is not None,
    )
    return results, scores
