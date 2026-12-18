"""数据契约：评测集的硬性约束（没有 gold evidence 就不算可答题）。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from domain_rag.core.types import (
    Chunk,
    Domain,
    EvalEvidence,
    EvalItem,
    QueryResponse,
    QueryStatus,
    RetrievedChunk,
)


def test_answerable_item_requires_evidence() -> None:
    with pytest.raises(ValidationError, match="gold_evidence"):
        EvalItem(qid="Q1", category="single_hop", question="x", answerable=True)


def test_unanswerable_item_must_not_have_evidence() -> None:
    with pytest.raises(ValidationError, match="不应有 gold_evidence"):
        EvalItem(
            qid="Q2",
            category="unanswerable",
            question="x",
            answerable=False,
            gold_evidences=[EvalEvidence(doc_id="d1", span_start=0, span_end=10)],
        )


def test_valid_item_roundtrip() -> None:
    item = EvalItem(
        qid="Q-HOM-012",
        category="homonym",
        expected_domain=Domain.NETWORK,
        question="SNMP Agent 收到 GetRequest 后如何处理？",
        gold_evidences=[
            EvalEvidence(
                doc_id="rfc-3416",
                span_start=100,
                span_end=400,
                key_phrases=["GetRequest-PDU", "MIB"],
            )
        ],
    )
    assert item.gold_evidences[0].key_phrases[1] == "MIB"


def test_chunk_span_must_match_content() -> None:
    raw = "0123456789abcdef"
    chunk = Chunk(
        chunk_id="d1::c0",
        doc_id="d1",
        parent_id="d1::p0",
        domain=Domain.AI,
        chunk_strategy="fixed_512",
        content=raw[2:6],
        span_start=2,
        span_end=6,
        token_count=1,
    )
    chunk.validate_span(raw)

    bad = chunk.model_copy(update={"content": "xyz"})
    with pytest.raises(ValueError, match="span 与 content 不一致"):
        bad.validate_span(raw)


def test_query_response_defaults_to_answered_status_enum() -> None:
    resp = QueryResponse(trace_id="t-1", status=QueryStatus.NO_EVIDENCE)
    assert resp.answer == ""
    assert resp.cost_rmb == 0.0


def test_retrieved_chunk_prefers_rerank_score() -> None:
    chunk = RetrievedChunk(
        chunk_id="c1",
        parent_id="p1",
        doc_id="d1",
        domain=Domain.SE,
        content="x",
        span_start=0,
        span_end=1,
        dense_score=0.81,
        rrf_score=0.03,
        rerank_score=0.62,
    )
    assert chunk.best_score() == 0.62
