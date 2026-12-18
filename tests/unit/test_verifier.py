"""引用校验：只允许真实存在的编号；有事实陈述必须有引用。"""

from __future__ import annotations

from domain_rag.generation.verifier import extract_citations, strip_invalid_citations, verify_answer
from domain_rag.retrieval.context_builder import ContextBlock


def _blocks() -> list[ContextBlock]:
    return [
        ContextBlock(
            handle="c1",
            chunk_id="doc::p0::c0",
            doc_id="doc",
            heading_path="第一章",
            text="[c1] 文档: doc\n正文一",
            tokens=10,
        ),
        ContextBlock(
            handle="c2",
            chunk_id="doc::p1::c0",
            doc_id="doc",
            heading_path="第二章",
            text="[c2] 文档: doc\n正文二",
            tokens=10,
        ),
    ]


def test_valid_citation_passes() -> None:
    result = verify_answer("结论一 [c1]，结论二 [c2]。", _blocks())
    assert result.ok is True
    assert result.has_any_citation is True


def test_invalid_citation_fails_and_reports_ids() -> None:
    result = verify_answer("结论 [c1]，另一个 [c7]。", _blocks())
    assert result.ok is False
    assert result.invalid_ids == ["c7"]


def test_missing_citation_fails_in_strict_mode() -> None:
    result = verify_answer("父子分块能提升命中率。", _blocks(), strict=True)
    assert result.ok is False
    assert "没有引用编号" in result.reason


def test_missing_citation_passes_in_lenient_mode() -> None:
    result = verify_answer("父子分块能提升命中率。", _blocks(), strict=False)
    assert result.ok is True


def test_no_evidence_token_is_accepted() -> None:
    result = verify_answer("NO_EVIDENCE", _blocks())
    assert result.ok is True
    assert result.has_any_citation is False


def test_extract_keeps_order_and_duplicates() -> None:
    assert extract_citations("[c2] 先说，再 [c1]，又 [c2]") == ["c2", "c1", "c2"]


def test_strip_invalid_citations_removes_only_bad_handles() -> None:
    cleaned = strip_invalid_citations("好 [c1] 坏 [c9]", _blocks())
    assert "[c1]" in cleaned
    assert "[c9]" not in cleaned
