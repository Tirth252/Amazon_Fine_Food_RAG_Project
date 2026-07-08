"""End-to-end RAG pipeline: query rewrite -> hybrid retrieve -> cross-encoder
re-rank -> grounded generation.

This is the object the notebook (and any application) drives. It composes the
individual stages built in the sibling modules into a single ``ask`` call and
returns both the generated answer and the source reviews used, so answers stay
auditable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from langchain_anthropic import ChatAnthropic
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_pinecone import PineconeVectorStore

from .config import Settings, get_settings
from .hybrid_retriever import build_hybrid_retriever
from .query_rewriter import QueryRewriter, build_llm
from .reranker import wrap_with_reranker

_ANSWER_SYSTEM = """You are an insight engine for Amazon Fine Food product \
reviews. Answer the user's question using ONLY the reviews provided as context.

Guidelines:
- Ground every claim in the reviews; do not use outside knowledge.
- Summarise the sentiment and cite concrete details (flavour, packaging, value,
  effects) that reviewers actually mention.
- If the reviews disagree, say so and give both sides.
- If the context does not contain enough information, say you don't have enough
  review evidence to answer — do not guess.
- Be concise and specific."""

_ANSWER_HUMAN = """Question: {question}

Reviews (context):
{context}

Write a grounded, review-based answer."""


@dataclass
class RAGResult:
    question: str
    rewritten_query: str
    target_sentiment: Optional[str]
    answer: str
    sources: list[Document] = field(default_factory=list)

    @property
    def contexts(self) -> list[str]:
        """Source review texts — the shape RAGAS expects for ``contexts``."""
        return [d.page_content for d in self.sources]


def format_context(docs: list[Document]) -> str:
    """Render retrieved reviews into a numbered, cite-able context block."""
    lines = []
    for i, d in enumerate(docs, 1):
        m = d.metadata
        header = (
            f"[Review {i} | product={m.get('product_id', '?')} "
            f"| score={m.get('score', '?')}/5 | sentiment={m.get('sentiment', '?')}]"
        )
        lines.append(f"{header}\n{d.page_content}")
    return "\n\n".join(lines)


class RAGPipeline:
    """Compose query rewriting, hybrid retrieval, re-ranking, and generation."""

    def __init__(
        self,
        vector_store: PineconeVectorStore,
        bm25_documents: list[Document],
        settings: Settings | None = None,
        llm: Optional[ChatAnthropic] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.vector_store = vector_store
        self.bm25_documents = bm25_documents
        self.llm = llm or build_llm(self.settings)
        self.rewriter = QueryRewriter(llm=self.llm, settings=self.settings)

        answer_prompt = ChatPromptTemplate.from_messages(
            [("system", _ANSWER_SYSTEM), ("human", _ANSWER_HUMAN)]
        )
        self._answer_chain = answer_prompt | self.llm | StrOutputParser()

    def retrieve(
        self,
        query: str,
        sentiment: Optional[str] = None,
        weights: tuple[float, float] = (0.5, 0.5),
    ) -> list[Document]:
        """Run hybrid retrieval + cross-encoder re-ranking for ``query``."""
        hybrid = build_hybrid_retriever(
            vector_store=self.vector_store,
            bm25_documents=self.bm25_documents,
            settings=self.settings,
            sentiment=sentiment,
            weights=weights,
        )
        reranked = wrap_with_reranker(hybrid, settings=self.settings)
        return reranked.invoke(query)

    def ask(
        self,
        question: str,
        use_query_rewriting: bool = True,
        use_sentiment_filter: bool = True,
        weights: tuple[float, float] = (0.5, 0.5),
    ) -> RAGResult:
        """Answer ``question`` end-to-end and return the answer + sources."""
        # Stage 1 — clarify intent.
        if use_query_rewriting:
            rq = self.rewriter.rewrite(question, detect_sentiment=use_sentiment_filter)
            search_query = rq.rewritten
            target_sentiment = rq.target_sentiment if use_sentiment_filter else None
        else:
            search_query = question
            target_sentiment = None

        # Stage 2 + 3 — hybrid retrieve, then cross-encoder re-rank.
        sources = self.retrieve(search_query, sentiment=target_sentiment, weights=weights)

        # Stage 4 — grounded generation.
        answer = self._answer_chain.invoke(
            {"question": question, "context": format_context(sources)}
        )

        return RAGResult(
            question=question,
            rewritten_query=search_query,
            target_sentiment=target_sentiment,
            answer=answer,
            sources=sources,
        )
