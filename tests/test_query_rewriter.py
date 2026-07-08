"""src/query_rewriter.py — chain wiring and output parsing with a fake LLM."""

from src.query_rewriter import QueryRewriter


def test_rewrite_returns_rewritten_query_and_sentiment(settings, fake_llm_factory):
    llm = fake_llm_factory(
        ["complaints about dog food causing upset stomach or illness", "negative"]
    )
    rewriter = QueryRewriter(llm=llm, settings=settings)
    rq = rewriter.rewrite("what's wrong with it?")

    assert rq.original == "what's wrong with it?"
    assert rq.rewritten == "complaints about dog food causing upset stomach or illness"
    assert rq.target_sentiment == "negative"


def test_sentiment_any_maps_to_none(settings, fake_llm_factory):
    llm = fake_llm_factory(["general opinions about the coffee", "any"])
    rq = QueryRewriter(llm=llm, settings=settings).rewrite("tell me about the coffee")
    assert rq.target_sentiment is None


def test_sentiment_detection_can_be_skipped(settings, fake_llm_factory):
    llm = fake_llm_factory(["rewritten"])
    rq = QueryRewriter(llm=llm, settings=settings).rewrite("q", detect_sentiment=False)
    assert rq.target_sentiment is None
    assert rq.rewritten == "rewritten"


def test_noisy_sentiment_answer_uses_first_token(settings, fake_llm_factory):
    llm = fake_llm_factory(["rewritten", "Positive — the user asks for praise"])
    rq = QueryRewriter(llm=llm, settings=settings).rewrite("what do people love?")
    assert rq.target_sentiment == "positive"


def test_empty_rewrite_falls_back_to_original(settings, fake_llm_factory):
    llm = fake_llm_factory(["", "any"])
    rq = QueryRewriter(llm=llm, settings=settings).rewrite("original question")
    assert rq.rewritten == "original question"
