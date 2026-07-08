"""src/chunking.py — multi-stage chunker behaviour with offline embeddings."""

from langchain_core.documents import Document

from src.chunking import MultiStageChunker


def _doc(text: str, review_id: int = 1) -> Document:
    return Document(
        page_content=text,
        metadata={"review_id": review_id, "sentiment": "positive", "score": 5},
    )


def test_short_review_passes_through_unsplit(embeddings):
    chunker = MultiStageChunker(embeddings)
    doc = _doc("Great coffee, would buy again.")
    chunks = chunker.split_document(doc)

    assert len(chunks) == 1
    assert chunks[0].page_content == doc.page_content
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[0].metadata["parent_review_id"] == 1
    assert chunks[0].metadata["sentiment"] == "positive"


def test_long_review_is_chunked_without_losing_content(embeddings):
    sentences = [
        f"This is sentence number {i} about coffee flavour and aroma." for i in range(40)
    ] + [
        f"Now a totally different topic sentence {i} about shipping boxes and damage."
        for i in range(40)
    ]
    doc = _doc(" ".join(sentences), review_id=7)
    chunker = MultiStageChunker(embeddings)
    chunks = chunker.split_document(doc)

    assert len(chunks) >= 1  # never drops a review
    joined = " ".join(c.page_content for c in chunks)
    assert "sentence number 0" in joined
    assert "topic sentence 39" in joined
    for i, c in enumerate(chunks):
        assert c.metadata["chunk_index"] == i
        assert c.metadata["parent_review_id"] == 7
        assert c.metadata["sentiment"] == "positive"  # metadata inherited


def test_split_documents_covers_all_reviews(embeddings, reviews_csv):
    from src.data_loader import dataframe_to_documents, load_reviews

    docs = dataframe_to_documents(load_reviews(reviews_csv))
    chunks = MultiStageChunker(embeddings).split_documents(docs)

    assert len(chunks) >= len(docs)
    parent_ids = {c.metadata["parent_review_id"] for c in chunks}
    assert parent_ids == {d.metadata["review_id"] for d in docs}
