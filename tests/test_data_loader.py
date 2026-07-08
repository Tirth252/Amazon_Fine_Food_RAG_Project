"""src/data_loader.py — cleaning, sentiment derivation, Document conversion."""

import pandas as pd

from src.data_loader import dataframe_to_documents, load_reviews, score_to_sentiment

from conftest import make_reviews_df


def test_score_to_sentiment_mapping():
    assert score_to_sentiment(1) == "negative"
    assert score_to_sentiment(2) == "negative"
    assert score_to_sentiment(3) == "neutral"
    assert score_to_sentiment(4) == "positive"
    assert score_to_sentiment(5) == "positive"


def test_load_reviews_cleans_and_derives(reviews_csv):
    raw = make_reviews_df()
    df = load_reviews(reviews_csv)

    # One duplicate (UserId, Text) row and one empty-text row are dropped.
    assert len(df) == len(raw) - 2
    assert df["Text"].str.len().min() > 0
    assert not df.duplicated(subset=["UserId", "Text"]).any()

    # Derived columns.
    assert set(df["sentiment"].unique()) <= {"positive", "neutral", "negative"}
    assert (df.loc[df["Score"] <= 2, "sentiment"] == "negative").all()
    assert (df.loc[df["Score"] == 3, "sentiment"] == "neutral").all()
    assert (df.loc[df["Score"] >= 4, "sentiment"] == "positive").all()
    # Time is unix seconds -> YYYY-MM-DD
    assert df["date"].str.match(r"\d{4}-\d{2}-\d{2}").all()
    assert pd.to_datetime(df["date"]).dt.year.between(2011, 2012).all()


def test_load_reviews_sampling_is_deterministic(reviews_csv):
    a = load_reviews(reviews_csv, sample_size=5)
    b = load_reviews(reviews_csv, sample_size=5)
    assert len(a) == 5
    assert a["Id"].tolist() == b["Id"].tolist()
    # sample_size >= population is a no-op, not an error
    assert len(load_reviews(reviews_csv, sample_size=10_000)) > 5


def test_dataframe_to_documents(reviews_csv):
    df = load_reviews(reviews_csv)
    docs = dataframe_to_documents(df)
    assert len(docs) == len(df)

    first = docs[0]
    row = df.iloc[0]
    # Content leads with the summary, then the review body.
    assert first.page_content.startswith(row["Summary"])
    assert row["Text"] in first.page_content

    meta = first.metadata
    assert meta["review_id"] == row["Id"]
    assert meta["product_id"] == row["ProductId"]
    assert meta["score"] == row["Score"]
    assert meta["sentiment"] == row["sentiment"]
    assert meta["date"] == row["date"]
    assert isinstance(meta["helpfulness_num"], int)
    assert isinstance(meta["helpfulness_den"], int)
