"""Shared fixtures: synthetic review data and lightweight fakes for the
external services (Pinecone, Anthropic) so the pipeline can be exercised
offline. Real HuggingFace models are covered separately in
test_real_models.py.
"""

from __future__ import annotations

import hashlib
import math
import re
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.vectorstores import VectorStore

from src.config import Settings

# ---------------------------------------------------------------------------
# Synthetic dataset (mirrors the Kaggle Reviews.csv schema)
# ---------------------------------------------------------------------------

_BASE_TIME = 1_300_000_000  # 2011-03-13

_REVIEWS = [
    # (ProductId, UserId, Score, Summary, Text)
    ("COFFEE01", "U01", 1, "Bitter and burnt",
     "This coffee tastes bitter and burnt. Undrinkable even with milk and sugar."),
    ("COFFEE01", "U02", 2, "Stale beans",
     "The beans arrived stale and the coffee brews weak and sour. Very disappointed."),
    ("COFFEE01", "U03", 5, "Rich and smooth",
     "Wonderful rich, smooth flavour with a pleasant aroma. My favourite morning coffee."),
    ("COFFEE01", "U04", 4, "Great value coffee",
     "Solid everyday coffee at a great price. Smooth taste, no bitterness."),
    ("DOGFOOD1", "U05", 1, "Dog refused to eat it",
     "My dog refused to eat this food and it gave him an upset stomach. The kibble smelled rancid."),
    ("DOGFOOD1", "U06", 2, "Made my puppy sick",
     "This dog food made my puppy sick. Vomiting and diarrhea for two days. Never again."),
    ("DOGFOOD1", "U07", 5, "Dogs love these treats",
     "Both of my dogs love these treats. Great for training and they aid digestion."),
    ("TEA00001", "U08", 3, "Overpriced tea",
     "The tea is decent but overpriced for what you get. There are cheaper options that taste the same."),
    ("TEA00001", "U09", 4, "Lovely green tea",
     "A lovely, delicate green tea. Worth the money in my opinion."),
    ("CHIPS001", "U10", 1, "Arrived crushed",
     "The bag arrived crushed and half the chips were crumbs. Packaging was flimsy and damaged."),
    ("CHIPS001", "U11", 5, "Crunchy and fresh",
     "Crunchy, fresh and perfectly salted. Great snack for the price."),
    ("SAUCE001", "U12", 2, "Bottle leaked everywhere",
     "The bottle leaked during shipping and the box arrived soaked in sauce. Awful packaging."),
]

_LONG_REVIEW_TEXT = (
    "I have been buying this coffee for over three years now and I have a lot to say about it. "
    "The first thing you notice is the aroma when you open the bag; it fills the whole kitchen "
    "with a rich chocolatey smell that promises a great cup. The beans are evenly roasted and "
    "oily to the touch, which tells you they are fresh. Brewed as espresso it produces a thick "
    "crema and a deep, satisfying flavour with notes of cocoa and toasted nuts. "
    "Shipping, however, is a completely different story. On three separate occasions the bag "
    "arrived with a broken seal and once the beans had spilled all over the box. Customer "
    "service replaced the order each time, but it is annoying to have to ask. The packaging "
    "clearly needs to be sturdier for transit because the product itself deserves better. "
    "As for price, it sits at the premium end of the market. Compared with supermarket brands "
    "it is roughly twice the cost per pound, and whether that is worth it depends on how picky "
    "you are about your morning cup. For me the flavour justifies the price, but budget-minded "
    "buyers may prefer a cheaper daily driver and keep this one for weekends."
)


def make_reviews_df() -> pd.DataFrame:
    rows = []
    for i, (pid, uid, score, summary, text) in enumerate(_REVIEWS, start=1):
        rows.append(
            dict(
                Id=i,
                ProductId=pid,
                UserId=uid,
                ProfileName=f"user {uid}",
                HelpfulnessNumerator=i % 4,
                HelpfulnessDenominator=(i % 4) + 1,
                Score=score,
                Time=_BASE_TIME + i * 86_400,
                Summary=summary,
                Text=text,
            )
        )
    n = len(rows)
    # Long multi-topic review (exercises the semantic chunking path).
    rows.append(
        dict(
            Id=n + 1, ProductId="COFFEE01", UserId="U13", ProfileName="user U13",
            HelpfulnessNumerator=10, HelpfulnessDenominator=12, Score=4,
            Time=_BASE_TIME, Summary="Three years of experience with this coffee",
            Text=_LONG_REVIEW_TEXT,
        )
    )
    # Exact duplicate of row 1 (same UserId + Text) -> must be dropped.
    dup = dict(rows[0])
    dup["Id"] = n + 2
    rows.append(dup)
    # Empty text -> must be dropped.
    rows.append(
        dict(
            Id=n + 3, ProductId="TEA00001", UserId="U14", ProfileName="user U14",
            HelpfulnessNumerator=0, HelpfulnessDenominator=0, Score=5,
            Time=_BASE_TIME, Summary="empty body", Text="   ",
        )
    )
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def reviews_csv(tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("data") / "Reviews.csv"
    make_reviews_df().to_csv(path, index=False)
    return str(path)


@pytest.fixture()
def settings() -> Settings:
    return Settings(anthropic_api_key="test-anthropic", pinecone_api_key="test-pinecone")


# ---------------------------------------------------------------------------
# Deterministic bag-of-words embeddings: cosine similarity reflects token
# overlap, so dense retrieval behaves sensibly without downloading a model.
# ---------------------------------------------------------------------------

class HashingEmbeddings(Embeddings):
    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in re.findall(r"[a-z']+", text.lower()):
            h = int(hashlib.md5(token.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture()
def embeddings() -> Embeddings:
    return HashingEmbeddings()


# ---------------------------------------------------------------------------
# In-memory stand-in for PineconeVectorStore: same similarity_search
# interface, including Pinecone-style metadata filters ({"field": {"$eq": v}}).
# ---------------------------------------------------------------------------

class FakePineconeStore(VectorStore):
    def __init__(self, embedding: Embeddings) -> None:
        self._embedding = embedding
        self._docs: list[Document] = []
        self._vecs: list[list[float]] = []

    def add_documents(self, documents: list[Document], **kwargs: Any) -> list[str]:
        self._docs.extend(documents)
        self._vecs.extend(self._embedding.embed_documents([d.page_content for d in documents]))
        return [str(i) for i in range(len(self._docs) - len(documents), len(self._docs))]

    def add_texts(self, texts: Iterable[str], metadatas: Optional[list[dict]] = None,
                  **kwargs: Any) -> list[str]:
        metadatas = metadatas or [{} for _ in texts]
        return self.add_documents(
            [Document(page_content=t, metadata=m) for t, m in zip(texts, metadatas)]
        )

    @staticmethod
    def _matches(meta: dict, flt: Optional[dict]) -> bool:
        if not flt:
            return True
        for field, cond in flt.items():
            expected = cond["$eq"] if isinstance(cond, dict) else cond
            if meta.get(field) != expected:
                return False
        return True

    def similarity_search(self, query: str, k: int = 4,
                          filter: Optional[dict] = None, **kwargs: Any) -> list[Document]:
        qv = self._embedding.embed_query(query)
        scored = [
            (sum(a * b for a, b in zip(qv, dv)), doc)
            for doc, dv in zip(self._docs, self._vecs)
            if self._matches(doc.metadata, filter)
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [doc for _, doc in scored[:k]]

    @classmethod
    def from_texts(cls, texts: list[str], embedding: Embeddings,
                   metadatas: Optional[list[dict]] = None, **kwargs: Any) -> "FakePineconeStore":
        store = cls(embedding)
        store.add_texts(texts, metadatas)
        return store


@pytest.fixture()
def fake_llm_factory() -> Callable[[list[str]], FakeListChatModel]:
    return lambda responses: FakeListChatModel(responses=responses)
