"""引文定位：网页和 CLI 共用，必须对 BOM / 换行 / NBSP / 重复出现都正确。"""

from __future__ import annotations

import pytest

from domain_rag.eval.labeling import (
    SpanNotFound,
    build_item,
    find_span,
    normalize,
    normalize_with_map,
)

RAW = (
    "# 第三章\n\n"
    "   Agent 是能调用工具的智能体。\n"
    "   Network elements have management agents responsible for\n"
    "   performing the functions requested by the stations.\n\n"
    "重复句：Pipeline 把流水线自动化。\n\n"
    "重复句：Pipeline 把流水线自动化。\n"
)


def test_exact_match() -> None:
    start, end = find_span(RAW, "Agent 是能调用工具的智能体。")
    assert RAW[start:end] == "Agent 是能调用工具的智能体。"


def test_whitespace_collapsed_match() -> None:
    # 引文用单空格，原文是换行 + 缩进
    quote = "Network elements have management agents responsible for performing the functions"
    start, end = find_span(RAW, quote)
    assert normalize(RAW[start:end]) == normalize(quote)


def test_bom_and_zero_width_are_ignored() -> None:
    start, end = find_span(RAW, "\ufeffAgent 是能调用工具的智能体。\u200b")
    assert RAW[start:end] == "Agent 是能调用工具的智能体。"


def test_nbsp_is_treated_as_space() -> None:
    start, end = find_span(RAW, "Agent\u00a0是能调用工具的智能体。")
    assert RAW[start:end] == "Agent 是能调用工具的智能体。"


def test_missing_quote_raises_with_hint() -> None:
    with pytest.raises(SpanNotFound, match="没找到这段引文"):
        find_span(RAW, "这句话不在原文里")


def test_repeated_quote_uses_hint() -> None:
    target = "Pipeline 把流水线自动化。"
    first, _ = find_span(RAW, target)
    second, _ = find_span(RAW, target, hint_start=RAW.rfind("重复句"))
    assert second > first
    assert RAW[second : second + len(target)] == target


def test_empty_quote_rejected() -> None:
    with pytest.raises(SpanNotFound, match="不能为空"):
        find_span(RAW, "   ")


def test_normalize_collapses_runs() -> None:
    assert normalize("a\n\n   b\t c") == "a b c"
    _, mapping = normalize_with_map("a\n\n b")
    assert len(mapping) == 3


def test_build_item_prefers_valid_client_span() -> None:
    quote = "Agent 是能调用工具的智能体。"
    start = RAW.index(quote)
    item = build_item(
        qid="Q1",
        doc_id="doc",
        raw_text=RAW,
        quote=quote,
        start=start,
        end=start + len(quote),
        answer="智能体",
        phrases=["Agent"],
    )
    ev = item.gold_evidences[0]
    assert (ev.span_start, ev.span_end) == (start, start + len(quote))
    assert ev.quote == quote


def test_build_item_relocates_when_client_span_is_wrong() -> None:
    quote = "Agent 是能调用工具的智能体。"
    item = build_item(
        qid="Q1",
        doc_id="doc",
        raw_text=RAW,
        quote=quote,
        start=0,
        end=5,  # 明显不对的偏移
    )
    ev = item.gold_evidences[0]
    assert RAW[ev.span_start : ev.span_end] == quote


def test_stored_quote_is_exact_source_slice() -> None:
    # 即使传入的引文带 BOM，存下来的也必须是原文切片，保证 verify 通过
    item = build_item(
        qid="Q1",
        doc_id="doc",
        raw_text=RAW,
        quote="\ufeffAgent 是能调用工具的智能体。",
    )
    ev = item.gold_evidences[0]
    assert ev.quote == RAW[ev.span_start : ev.span_end]
    assert not ev.quote.startswith("\ufeff")


DOC_A = "The Transmission Control Protocol provides reliable transport."
DOC_B = "RFC 9293 states the three-way handshake synchronizes both sides."


def test_build_item_multi_evidence_keeps_both_docs() -> None:
    item = build_item(
        qid="Q-MH-TEST",
        category="multi_hop",
        question="对比两份文档对握手的描述",
        evidences=[
            {"doc_id": "rfc793", "quote": "reliable transport"},
            {"doc_id": "rfc9293", "quote": "three-way handshake"},
        ],
        raw_lookup={"rfc793": DOC_A, "rfc9293": DOC_B},
    )
    assert len(item.gold_evidences) == 2
    assert {e.doc_id for e in item.gold_evidences} == {"rfc793", "rfc9293"}
    for ev in item.gold_evidences:
        raw = {"rfc793": DOC_A, "rfc9293": DOC_B}[ev.doc_id]
        assert raw[ev.span_start:ev.span_end] == ev.quote


def test_build_item_multi_evidence_requires_raw_text() -> None:
    with pytest.raises(SpanNotFound):
        build_item(
            qid="Q-MH-TEST",
            evidences=[{"doc_id": "rfc793", "quote": "reliable transport"}],
            raw_lookup={},
        )


def test_build_item_can_mark_unanswerable() -> None:
    item = build_item(qid="Q-UN-TEST", question="库外问题", answerable=False)
    assert item.answerable is False
    assert item.gold_evidences == []


def test_answerable_item_without_evidence_is_rejected() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        build_item(qid="Q-EMPTY", question="没有证据", answerable=True)
