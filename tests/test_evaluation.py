"""src/evaluation.py — RAGAS dataset construction (judging itself needs an LLM)."""

from src.evaluation import build_evaluation_dataset
from src.rag_pipeline import RAGResult

from langchain_core.documents import Document


def _result(q: str, a: str) -> RAGResult:
    return RAGResult(
        question=q,
        rewritten_query=q,
        target_sentiment=None,
        answer=a,
        sources=[Document(page_content=f"review for {q}", metadata={"score": 5})],
    )


def test_build_dataset_without_ground_truth():
    ds = build_evaluation_dataset([_result("q1", "a1"), _result("q2", "a2")])
    assert ds.column_names == ["question", "answer", "contexts"]
    assert ds.num_rows == 2
    assert ds[0]["question"] == "q1"
    assert ds[0]["contexts"] == ["review for q1"]


def test_build_dataset_with_ground_truth():
    ds = build_evaluation_dataset([_result("q1", "a1")], ground_truths=["gt1"])
    assert "ground_truth" in ds.column_names
    assert ds[0]["ground_truth"] == "gt1"
