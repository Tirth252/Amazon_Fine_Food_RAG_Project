"""Load and clean the Amazon Fine Food Reviews dataset.

Kaggle: https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews/data
"""

from __future__ import annotations

from typing import Iterable, Optional

import pandas as pd
from langchain_core.documents import Document

_KEEP_COLS = [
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


def score_to_sentiment(score: int) -> str:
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
    df = pd.read_csv(path)
    df = df[[c for c in _KEEP_COLS if c in df.columns]].copy()

    df["Text"] = df["Text"].astype(str).str.strip()
    df["Summary"] = df["Summary"].fillna("").astype(str).str.strip()
    df = df[df["Text"].str.len() > 0]
    df = df.drop_duplicates(subset=["UserId", "Text"], keep="first")

    df["sentiment"] = df["Score"].apply(score_to_sentiment)
    df["date"] = pd.to_datetime(df["Time"], unit="s").dt.strftime("%Y-%m-%d")

    if sample_size and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=random_state)

    return df.reset_index(drop=True)


def dataframe_to_documents(df: pd.DataFrame) -> list[Document]:
    docs = []
    for row in df.itertuples(index=False):
        summary = getattr(row, "Summary", "") or ""
        text = getattr(row, "Text", "") or ""
        # Lead with the summary — it's keyword-dense and helps both retrievers.
        content = ". ".join(part for part in (summary, text) if part)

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
        docs.append(Document(page_content=content, metadata=metadata))
    return docs


def iter_documents(path: str, sample_size: Optional[int] = None) -> Iterable[Document]:
    return dataframe_to_documents(load_reviews(path, sample_size=sample_size))
