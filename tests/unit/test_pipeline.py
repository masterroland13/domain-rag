"""E0 全链路：拒答、重试、降级三条分支必须都被测到（不是只测 happy path）。"""

from __future__ import annotations

import pytest

from domain_rag.core.config import PipelineConfig
from domain_rag.core.types import DocStatus, Domain, QueryStatus, RetrievedChunk
from domain_rag.pipeline import RagPipeline
from domain_rag.providers.llm import ChatError, MockChat


def _chunk(i: int, *, parent: str | None = None, score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"doc::p{i}::c0",
        parent_id=parent or f"doc::p{i}",
        doc_id="doc",
        domain=Domain.AI,
        content=f"父子分块用小 chunk 做检索，内容 {i}。",
        parent_content=f"父子分块用小子块检索、大父块投喂，内容 {i}。",
        span_start=0,
        span_end=10,
        dense_score=score,
    )


def _config(**overrides) -> PipelineConfig:
    data = {"name": "test_cfg"}
    data.update(overrides)
    return PipelineConfig(**data)


def make_retriever(chunks):
    async def _retrieve(query, *, top_k=5, only_active=False):
        return chunks

    return _retrieve


@pytest.mark.asyncio
async def test_answered_path_with_verified_citation() -> None:
    chat = MockChat("父子分块用小 chunk 做检索以提高命中率 [c1]。", model="deepseek-chat")
    pipeline = RagPipeline(_config(), retrieve=make_retriever([_chunk(0)]), chat=chat)

    resp = await pipeline.answer("父子分块有什么好处")

    assert resp.status is QueryStatus.ANSWERED
    assert resp.citations and resp.citations[0].chunk_id == "doc::p0::c0"
    assert resp.citations[0].verified is True
    assert resp.cost_rmb > 0, "deepseek-chat 在价格表里，成本必须大于 0"
    assert resp.latency_ms["retrieve"] >= 0
    assert resp.latency_ms["total"] >= resp.latency_ms["generate"]


@pytest.mark.asyncio
async def test_empty_retrieval_refuses_without_calling_llm() -> None:
    chat = MockChat("不该被调用")
    pipeline = RagPipeline(_config(), retrieve=make_retriever([]), chat=chat)

    resp = await pipeline.answer("库里没有的问题")

    assert resp.status is QueryStatus.NO_EVIDENCE
    assert chat.calls == [], "空召回必须短路，不能浪费一次生成"


@pytest.mark.asyncio
async def test_invalid_citation_degrades_after_retry() -> None:
    chat = MockChat(["[c9] 编造引用", "[c9] 仍然编造"])
    pipeline = RagPipeline(_config(), retrieve=make_retriever([_chunk(0)]), chat=chat)

    resp = await pipeline.answer("问题")

    assert resp.status is QueryStatus.NO_EVIDENCE
    assert "引用校验未通过" in resp.error
    assert len(chat.calls) == 2, "应严格模式重试一次"


@pytest.mark.asyncio
async def test_retry_recovers_with_valid_citation() -> None:
    chat = MockChat(["[c9] 编造引用", "父子分块提升命中率 [c1]。"])
    pipeline = RagPipeline(_config(), retrieve=make_retriever([_chunk(0)]), chat=chat)

    resp = await pipeline.answer("问题")

    assert resp.status is QueryStatus.ANSWERED
    assert len(chat.calls) == 2


@pytest.mark.asyncio
async def test_missing_citation_is_rejected_in_strict_mode() -> None:
    chat = MockChat("父子分块提升命中率。")
    pipeline = RagPipeline(_config(), retrieve=make_retriever([_chunk(0)]), chat=chat)

    resp = await pipeline.answer("问题")

    assert resp.status is QueryStatus.NO_EVIDENCE
    assert "没有引用编号" in resp.error


@pytest.mark.asyncio
async def test_model_self_refusal_becomes_no_evidence() -> None:
    chat = MockChat("NO_EVIDENCE")
    pipeline = RagPipeline(_config(), retrieve=make_retriever([_chunk(0)]), chat=chat)

    resp = await pipeline.answer("问题")
    assert resp.status is QueryStatus.NO_EVIDENCE


@pytest.mark.asyncio
async def test_gate_blocks_low_score_before_generation() -> None:
    cfg = _config(
        rerank={"enabled": True, "provider": "bge", "top_n": 3},
        gate={"enable_refusal_gate": True, "rerank_threshold": 0.5},
    )
    chat = MockChat("不该被调用")

    async def rerank(query, chunks, top_n):
        return [c.model_copy(update={"rerank_score": 0.2}) for c in chunks]

    pipeline = RagPipeline(
        cfg, retrieve=make_retriever([_chunk(0)]), chat=chat, rerank=rerank
    )
    resp = await pipeline.answer("问题")

    assert resp.status is QueryStatus.NO_EVIDENCE
    assert chat.calls == []


@pytest.mark.asyncio
async def test_rerank_enabled_without_provider_fails_loudly() -> None:
    cfg = _config(rerank={"enabled": True, "provider": "bge", "top_n": 3})
    pipeline = RagPipeline(cfg, retrieve=make_retriever([_chunk(0)]), chat=MockChat("x"))
    with pytest.raises(RuntimeError, match="未注入 RerankFn"):
        await pipeline.answer("问题")


@pytest.mark.asyncio
async def test_chat_error_returns_degraded_not_answer() -> None:
    class FailingChat:
        model = "deepseek-chat"

        async def chat(self, messages, **kwargs):
            raise ChatError("HTTP 429: rate limited")

    pipeline = RagPipeline(
        _config(), retrieve=make_retriever([_chunk(0)]), chat=FailingChat()
    )
    resp = await pipeline.answer("问题")

    assert resp.status is QueryStatus.DEGRADED_ERROR
    assert resp.answer == ""
    assert "429" in resp.error


@pytest.mark.asyncio
async def test_duplicate_parents_are_deduped_in_context() -> None:
    chunks = [
        _chunk(0, parent="doc::p0", score=0.9),
        _chunk(1, parent="doc::p0", score=0.8),
    ]
    chat = MockChat("答案 [c1]")
    pipeline = RagPipeline(_config(), retrieve=make_retriever(chunks), chat=chat)
    await pipeline.answer("问题")

    user_prompt = chat.calls[0][-1]["content"]
    assert user_prompt.count("[c1]") == 1
    assert "[c2]" not in user_prompt


@pytest.mark.asyncio
async def test_deprecated_document_is_annotated_when_enabled() -> None:
    chunk = _chunk(0).model_copy(
        update={"doc_status": DocStatus.DEPRECATED, "superseded_by": "rfc-9293"}
    )
    chat = MockChat("答案 [c1]")
    pipeline = RagPipeline(
        _config(context={"annotate_version_status": True}),
        retrieve=make_retriever([chunk]),
        chat=chat,
    )
    await pipeline.answer("问题")

    assert "已废弃，由 rfc-9293 替代" in chat.calls[0][-1]["content"]


@pytest.mark.asyncio
async def test_rerank_failure_falls_back_and_skips_gate() -> None:
    """FM-05：重排异常时退回 RRF 排序直出，不能 500，也不能被门控全拒。"""
    chunk = _chunk(0).model_copy(update={"rrf_score": 0.02})

    async def broken_rerank(q, chunks, top_n):
        raise TimeoutError("rerank timeout")

    chat = MockChat("答案 [c1]")
    pipeline = RagPipeline(
        _config(
            rerank={"enabled": True, "provider": "bge", "top_n": 5},
            gate={"enable_refusal_gate": True, "rerank_threshold": 0.35},
        ),
        retrieve=make_retriever([chunk]),
        chat=chat,
        rerank=broken_rerank,
    )

    resp = await pipeline.answer("问题")

    assert resp.status is QueryStatus.ANSWERED
    assert "rerank 降级" in resp.error
    assert len(chat.calls) == 1
