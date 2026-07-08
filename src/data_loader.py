"""Load and pre-process the Amazon Fine Food Reviews dataset.

Dataset: https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews/data

The raw ``Reviews.csv`` has ~568k rows with these relevant columns:

    Id, ProductId, UserId, ProfileName, HelpfulnessNumerator,
    HelpfulnessDenominator, Score (1-5), Time (unix), Summary, Text

Responsibilities of this module:
  * read the CSV and drop empty / duplicate reviews,
  * derive a coarse ``sentiment`` label from the star ``Score`` so the retriever
    can filter by sentiment (a core requirement of the project), and
  * turn each review into a LangChain :class:`Document` whose ``page_content``
    joins the summary and body, with rich metadata for filtering + citation.
"""

from __future__ import annotations

from typing import Iterable, Optional

import pandas as pd
from langchain_core.documents import Document


def score_to_sentiment(score: int) -> str:
    """Map a 1-5 star score to a coarse sentiment label.

    1-2 -> negative, 3 -> neutral, 4-5 -> positive.
    """
    if score <= 2:
        return "negative"
    if score == 3:
        return "neutral"
    return "positive"


def load_reviews(
    path: str,
    sample_size: Optional[int] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Read ``Reviews.csv`` and return a cleaned DataFrame.

    Parameters
    ----------
    path
        Path to the Kaggle ``Reviews.csv``.
    sample_size
        If given, randomly sample this many reviews. Handy for local dev /
        demos where indexing all 568k reviews into Pinecone is unnecessary.
    random_state
        Seed for reproducible sampling.
    """
    df = pd.read_csv(path)

    # Keep only the columns we use downstream.
    keep = [
        "Id",
        "ProductId",
        "UserId",
        "Score",
        "Time",
        "Summary",
        "Text",
        "HelpfulnessNumerator",
        "HelpfulnessDenominator",
    ]
    df = df[[c for c in keep if c in df.columns]].copy()

    # Basic cleaning: drop rows with no review body, strip whitespace, and
    # remove exact-duplicate reviews (same user + text) that inflate the index.
    df["Text"] = df["Text"].astype(str).str.strip()
    df["Summary"] = df["Summary"].fillna("").astype(str).str.strip()
    df = df[df["Text"].str.len() > 0]
    df = df.drop_duplicates(subset=["UserId", "Text"], keep="first")

    # Derive sentiment + a human-readable date for metadata / filtering.
    df["sentiment"] = df["Score"].apply(score_to_sentiment)
    df["date"] = pd.to_datetime(df["Time"], unit="s").dt.strftime("%Y-%m-%d")

    if sample_size is not None and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)

    return df.reset_index(drop=True)


def dataframe_to_documents(df: pd.DataFrame) -> list[Document]:
    """Convert cleaned review rows into LangChain ``Document`` objects.

    ``page_content`` prepends the (often keyword-dense) summary to the body so
    both the semantic chunker and BM25 see the review's headline.
    """
    documents: list[Document] = []
    for row in df.itertuples(index=False):
        summary = getattr(row, "Summary", "") or ""
        text = getattr(row, "Text", "") or ""
        content = f"{summary}. {text}".strip(". ").strip()

        metadata = {
            "review_id": int(getattr(row, "Id")),
            "product_id": getattr(row, "ProductId", ""),
            "score": int(getattr(row, "Score")),
            "sentiment": getattr(row, "sentiment"),
            "date": getattr(row, "date", ""),
            "summary": summary,
            "helpfulness_num": int(getattr(row, "HelpfulnessNumerator", 0) or 0),
            "helpfulness_den": int(getattr(row, "HelpfulnessDenominator", 0) or 0),
        }
        documents.append(Document(page_content=content, metadata=metadata))
    return documents


def iter_documents(path: str, sample_size: Optional[int] = None) -> Iterable[Document]:
    """Convenience: load + convert in one call."""
    df = load_reviews(path, sample_size=sample_size)
    return dataframe_to_documents(df)
