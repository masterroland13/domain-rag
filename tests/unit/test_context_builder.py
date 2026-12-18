"""上下文组装：父块去重、版本标注、预算裁剪。"""

from __future__ import annotations

import pytest

from domain_rag.core.types import DocStatus, Domain, RetrievedChunk
from domain_rag.ingestion.chunkers import estimate_tokens
from domain_rag.retrieval.context_builder import build_context, truncate_to_tokens


def _chunk(
    i: int,
    *,
    parent: str | None = None,
    parent_content: str | None = None,
    status: DocStatus = DocStatus.ACTIVE,
    superseded_by: str | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"doc::p{i}::c0",
        parent_id=parent or f"doc::p{i}",
        doc_id="doc",
        domain=Domain.SE,
        doc_status=status,
        superseded_by=superseded_by,
        heading_path=f"第{i}章",
        content=f"子块内容 {i}",
        parent_content=parent_content or f"父块内容 {i}，包含完整上下文。",
        span_start=i * 100,
        span_end=i * 100 + 20,
        dense_score=0.9 - i * 0.1,
    )


def test_handles_are_sequential() -> None:
    blocks = build_context([_chunk(0), _chunk(1)])
    assert [b.handle for b in blocks] == ["c1", "c2"]


def test_parent_dedup_keeps_first_hit_only() -> None:
    blocks = build_context(
        [_chunk(0, parent="doc::pX", parent_content="同一个父块"), _chunk(1, parent="doc::pX")],
        dedup_parent=True,
    )
    assert len(blocks) == 1
    assert blocks[0].chunk_id == "doc::p0::c0"


def test_dedup_can_be_disabled() -> None:
    chunks = [_chunk(0, parent="doc::pX"), _chunk(1, parent="doc::pX")]
    blocks = build_context(chunks, dedup_parent=False)
    assert len(blocks) == 2


def test_budget_stops_before_overflow() -> None:
    long_text = "很长的上下文。" * 200
    chunks = [_chunk(0, parent_content=long_text), _chunk(1, parent_content=long_text)]
    blocks = build_context(chunks, max_tokens=120)

    assert len(blocks) == 1, "第一块用掉预算后，第二块应被截断丢弃"
    assert sum(b.tokens for b in blocks) <= 120


def test_first_block_over_budget_is_truncated_not_dropped() -> None:
    blocks = build_context([_chunk(0, parent_content="很长的内容。" * 500)], max_tokens=40)
    assert len(blocks) == 1
    assert blocks[0].truncated is True
    assert estimate_tokens(blocks[0].text) <= 45


def test_deprecated_status_is_annotated_only_when_enabled() -> None:
    chunk = _chunk(0, status=DocStatus.DEPRECATED, superseded_by="rfc-9293")

    annotated = build_context([chunk], annotate_version_status=True)[0].text
    plain = build_context([chunk], annotate_version_status=False)[0].text

    assert "已废弃，由 rfc-9293 替代" in annotated
    assert "已废弃" not in plain


def test_header_contains_doc_and_heading() -> None:
    block = build_context([_chunk(0)])[0]
    assert "文档: doc" in block.text
    assert "章节: 第0章" in block.text


def test_truncate_keeps_prefix_and_marker() -> None:
    text = "开头很重要。" + "填充内容。" * 100
    truncated = truncate_to_tokens(text, 30)
    assert truncated.startswith("开头很重要。")
    assert truncated.endswith("…")


def test_invalid_budget_raises() -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        build_context([_chunk(0)], max_tokens=0)
