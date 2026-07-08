"""Query-rewriting layer to clarify ambiguous user intent.

Raw user questions are often underspecified for retrieval ("is it any good?",
"does it upset your stomach?"). This layer uses the Anthropic chat model to
rewrite a query into a clearer, self-contained retrieval query — expanding
pronouns, adding implied product/aspect terms, and surfacing the sentiment the
user cares about — before it hits the hybrid retriever.

It returns both the rewritten query and a lightweight structured hint about the
sentiment the question targets, which the pipeline can feed into sentiment-based
filtering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .config import Settings, get_settings

_REWRITE_SYSTEM = """You rewrite user questions about Amazon Fine Food product \
reviews into clear, self-contained search queries for a retrieval system.

Rules:
- Resolve vague references ("it", "this product") into explicit aspects.
- Keep the user's intent; expand it with helpful synonyms and product/food terms.
- Do NOT invent specific product names that the user did not mention.
- Return ONLY the rewritten query on a single line. No preamble, no quotes."""

_SENTIMENT_SYSTEM = """Classify which review sentiment a user's question is \
asking about. Answer with exactly one word: positive, negative, neutral, or any.

- "any" means the question is not specifically about one sentiment.
- "negative" for complaints/problems, "positive" for praise/recommendations."""


@dataclass
class RewrittenQuery:
    original: str
    rewritten: str
    target_sentiment: Optional[str]  # "positive" | "negative" | "neutral" | None


def build_llm(settings: Settings | None = None) -> ChatAnthropic:
    """Instantiate the Anthropic chat model used across the pipeline."""
    settings = settings or get_settings()
    return ChatAnthropic(
        model=settings.llm_model,
        api_key=settings.anthropic_api_key,
        max_tokens=1024,
        temperature=0,
    )


class QueryRewriter:
    """LLM-backed query rewriting + sentiment-intent detection."""

    def __init__(self, llm: Optional[ChatAnthropic] = None, settings: Settings | None = None):
        settings = settings or get_settings()
        self.llm = llm or build_llm(settings)

        rewrite_prompt = ChatPromptTemplate.from_messages(
            [("system", _REWRITE_SYSTEM), ("human", "{question}")]
        )
        sentiment_prompt = ChatPromptTemplate.from_messages(
            [("system", _SENTIMENT_SYSTEM), ("human", "{question}")]
        )
        self._rewrite_chain = rewrite_prompt | self.llm | StrOutputParser()
        self._sentiment_chain = sentiment_prompt | self.llm | StrOutputParser()

    def rewrite(self, question: str, detect_sentiment: bool = True) -> RewrittenQuery:
        """Rewrite ``question`` and (optionally) infer its target sentiment."""
        rewritten = self._rewrite_chain.invoke({"question": question}).strip()

        target: Optional[str] = None
        if detect_sentiment:
            raw = self._sentiment_chain.invoke({"question": question}).strip().lower()
            token = raw.split()[0] if raw else "any"
            if token in {"positive", "negative", "neutral"}:
                target = token

        return RewrittenQuery(
            original=question,
            rewritten=rewritten or question,
            target_sentiment=target,
        )
