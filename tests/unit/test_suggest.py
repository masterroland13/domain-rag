"""自动挑证据句：题面抽词、句子打分、坐标换算。"""

from __future__ import annotations

from domain_rag.eval.suggest import best_from_text, question_terms

RAW = """Knowledge Pipeline Overview

A knowledge pipeline is a document processing workflow that transforms raw
data into searchable knowledge bases. You can visually combine and configure
different processing nodes.

Publish as a Knowledge Pipeline is available on Professional and Team.
"""


def test_question_terms_drops_stopwords_and_keeps_quoted() -> None:
    terms = question_terms('In the ai domain, what does "Pipeline" mean?')
    assert "pipeline" in terms
    assert "the" not in terms
    assert "what" not in terms


def test_question_terms_extracts_number_from_joined_docid() -> None:
    # 题面写 rfc793，文档里是 "RFC 793"——编号必须被单独抽出来才能命中
    terms = question_terms("Compare rfc793 with rfc9293")
    assert "793" in terms
    assert "9293" in terms


def test_best_from_text_prefers_definition_over_feature_copy() -> None:
    picks = best_from_text(RAW, ["knowledge", "pipeline"], limit=3)
    assert picks
    # 定义句应排第一；「Publish as a Knowledge Pipeline is available」是功能说明
    assert "document processing workflow" in picks[0].quote


def test_best_from_text_offsets_point_at_quote() -> None:
    picks = best_from_text(RAW, ["knowledge", "pipeline"], limit=2)
    for pick in picks:
        assert RAW[pick.span_start : pick.span_end] == pick.quote


def test_best_from_text_respects_base_offset() -> None:
    picks = best_from_text(RAW, ["knowledge"], base_offset=1000, limit=1)
    assert picks[0].span_start >= 1000


def test_best_from_text_returns_nothing_without_hits() -> None:
    assert best_from_text(RAW, ["kubernetes", "istio"], limit=3) == []
