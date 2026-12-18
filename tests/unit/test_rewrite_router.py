"""E4 查询改写 / E5 领域路由：解析、标识符保护、融合与加权。"""

from __future__ import annotations

import pytest

from domain_rag.core.types import Domain, RetrievedChunk, RouteDecision
from domain_rag.eval.runner import RewriteRetriever, RoutedRetriever
from domain_rag.providers.llm import MockChat
from domain_rag.retrieval.rewrite import (
    QueryRewriter,
    parse_queries,
    preserves_identifiers,
)
from domain_rag.retrieval.router import DomainRouter, parse_route


def _chunk(cid: str, domain: Domain, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        parent_id="p",
        doc_id=f"doc-{cid}",
        domain=domain,
        content="body",
        span_start=0,
        span_end=4,
        rrf_score=score,
    )


# ---------------------------------------------------------------- rewrite parsing


def test_parse_queries_always_starts_with_original() -> None:
    out = parse_queries('["alternative one", "alternative two"]', "original question", 3)
    assert out[0] == "original question"
    assert len(out) == 3


def test_parse_queries_respects_max_queries() -> None:
    out = parse_queries('["a b c d e f g", "h i j k l m n"]', "orig question", 2)
    assert len(out) == 2
    assert out[0] == "orig question"


def test_parse_queries_tolerates_code_fence() -> None:
    out = parse_queries('```json\n["variant one"]\n```', "orig question", 3)
    assert "variant one" in out


def test_parse_queries_handles_dict_and_dedupes() -> None:
    out = parse_queries(
        '{"queries": ["orig question", "alt variant"]}', "orig question", 3
    )
    assert out == ["orig question", "alt variant"]


def test_parse_queries_garbage_falls_back_to_original() -> None:
    assert parse_queries("not json at all", "orig question", 3) == ["orig question"]


def test_preserves_identifiers_requires_rfc_number() -> None:
    q = "What does RFC 9293 replace?"
    assert preserves_identifiers("Which RFC does RFC 9293 obsolete?", q)
    # 把 9293 改成 793 属于篡改标识符，必须被拒
    assert not preserves_identifiers("What does RFC 793 replace?", q)


def test_rewriter_drops_variant_that_loses_identifier() -> None:
    q = "What does RFC 9293 replace?"
    chat = MockChat(
        '["What RFC does RFC 9293 obsolete?", "What replaced RFC 793?"]'
    )
    rewriter = QueryRewriter(chat, max_queries=3)
    import asyncio

    out = asyncio.run(rewriter.rewrite(q))
    assert out[0] == q
    assert "What RFC does RFC 9293 obsolete?" in out
    assert "What replaced RFC 793?" not in out


def test_rewriter_failure_falls_back_to_original() -> None:
    class BoomChat:
        model = "boom"

        async def chat(self, messages, **kwargs):
            raise RuntimeError("network down")

    rewriter = QueryRewriter(BoomChat(), max_queries=3)
    import asyncio

    assert asyncio.run(rewriter.rewrite("some question")) == ["some question"]


# ---------------------------------------------------------------- router parsing


def test_parse_route_valid() -> None:
    decision = parse_route('{"domains": ["ai"], "confidence": 0.91, "reason": "rag"}')
    assert decision.domains == [Domain.AI]
    assert decision.confidence == pytest.approx(0.91)
    assert decision.is_confident


def test_parse_route_filters_unknown_domains() -> None:
    decision = parse_route('{"domains": ["ai", "cooking"], "confidence": 0.5}')
    assert decision.domains == [Domain.AI]


def test_parse_route_invalid_returns_low_confidence() -> None:
    decision = parse_route("cannot classify")
    assert decision.domains == []
    assert decision.confidence == 0.0
    assert not decision.is_confident


def test_router_overflow_confidence_clamped() -> None:
    decision = parse_route('{"domains": ["se"], "confidence": 9.9}')
    assert decision.confidence == 1.0


# ---------------------------------------------------------------- wrappers


def test_rewrite_retriever_fuses_and_ranks_shared_chunk_first() -> None:
    class FakeBase:
        async def __call__(self, question: str, *, top_k: int):
            if question == "orig":
                return [_chunk("a", Domain.AI, 1.0), _chunk("b", Domain.AI, 0.9)]
            return [_chunk("b", Domain.AI, 1.0), _chunk("c", Domain.AI, 0.8)]

    class FakeRewriter:
        async def rewrite(self, question: str):
            return [question, "alt"]

    import asyncio

    retriever = RewriteRetriever(FakeBase(), FakeRewriter())
    out = asyncio.run(retriever("orig", top_k=3))
    # b 在两轮都命中，RRF 分数最高
    assert out[0].chunk_id == "b"


def test_routed_retriever_boosts_confident_domain() -> None:
    class FakeBase:
        async def __call__(self, question: str, *, top_k: int):
            return [
                _chunk("se-1", Domain.SE, 0.020),
                _chunk("ai-1", Domain.AI, 0.019),
            ]

    class FakeRouter:
        async def route(self, question: str):
            return RouteDecision(domains=[Domain.AI], confidence=0.95)

    import asyncio

    retriever = RoutedRetriever(FakeBase(), FakeRouter(), confidence_min=0.8, boost=1.3)
    out = asyncio.run(retriever("orig", top_k=2))
    assert out[0].chunk_id == "ai-1"


def test_routed_retriever_ignores_low_confidence() -> None:
    class FakeBase:
        async def __call__(self, question: str, *, top_k: int):
            return [
                _chunk("se-1", Domain.SE, 0.020),
                _chunk("ai-1", Domain.AI, 0.019),
            ]

    class FakeRouter:
        async def route(self, question: str):
            return RouteDecision(domains=[Domain.AI], confidence=0.4)

    import asyncio

    retriever = RoutedRetriever(FakeBase(), FakeRouter(), confidence_min=0.8, boost=1.3)
    out = asyncio.run(retriever("orig", top_k=2))
    assert out[0].chunk_id == "se-1"


def test_domain_router_caches() -> None:
    chat = MockChat('{"domains": ["network"], "confidence": 0.9, "reason": "tcp"}')
    router = DomainRouter(chat)
    import asyncio

    first = asyncio.run(router.route("What is TCP?"))
    second = asyncio.run(router.route("What is TCP?"))
    assert first.domains == [Domain.NETWORK]
    assert second is first
    assert len(chat.calls) == 1
