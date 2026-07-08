"""RAGAS evaluation — faithfulness, answer relevancy, context precision/recall."""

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
    settings = settings or get_settings()

    metrics = [faithfulness, answer_relevancy, context_precision]
    if include_context_recall:
        metrics.append(context_recall)  # needs a ground_truth column

    return evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=LangchainLLMWrapper(build_llm(settings)),
        embeddings=LangchainEmbeddingsWrapper(embeddings),
    )


def evaluate_questions(
    pipeline: RAGPipeline,
    questions: Sequence[str],
    embeddings: Embeddings,
    ground_truths: Optional[Sequence[str]] = None,
    settings: Settings | None = None,
    **ask_kwargs,
):
    results = [pipeline.ask(q, **ask_kwargs) for q in questions]
    dataset = build_evaluation_dataset(results, ground_truths=ground_truths)
    scores = evaluate_pipeline(
        dataset,
        embeddings=embeddings,
        settings=settings,
        include_context_recall=ground_truths is not None,
    )
    return results, scores
