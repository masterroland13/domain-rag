"""E7 元数据感知检索：编号抽取、意图识别、重排逻辑。"""

from __future__ import annotations

from domain_rag.core.types import DocStatus, Domain, RetrievedChunk
from domain_rag.retrieval.metadata import (
    extract_rfc_numbers,
    is_version_question,
    prioritize_metadata,
)


def _chunk(cid: str, doc_id: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        parent_id=f"p-{cid}",
        doc_id=doc_id,
        domain=Domain.NETWORK,
        doc_status=DocStatus.ACTIVE,
        content="body",
        span_start=0,
        span_end=4,
    )


def test_extract_rfc_numbers_variants() -> None:
    assert extract_rfc_numbers("Which RFC does RFC9293 replace?") == ["9293"]
    assert extract_rfc_numbers("Compare RFC 793 and RFC 9293") == ["793", "9293"]
    assert extract_rfc_numbers("rfc-5681 vs rfc5681") == ["5681"]


def test_extract_rfc_numbers_empty() -> None:
    assert extract_rfc_numbers("What is a knowledge pipeline?") == []


def test_is_version_question() -> None:
    assert is_version_question("Which RFC does RFC9293 replace?")
    assert is_version_question("What does RFC 9110 obsolete?")
    assert is_version_question("Which document supersedes RFC 7230?")
    assert not is_version_question("Compare RFC 793 and RFC 9293 three-way handshake")
    assert not is_version_question("What is a token in OAuth?")


def test_prioritize_metadata_puts_extra_and_related_first() -> None:
    base = [_chunk("c1", "other"), _chunk("c2", "rfc9293"), _chunk("c3", "other2")]
    extra = [_chunk("m1", "rfc9293")]
    out = prioritize_metadata(base, {"rfc9293"}, extra)
    assert [c.chunk_id for c in out[:2]] == ["m1", "c2"]
    assert [c.chunk_id for c in out[2:]] == ["c1", "c3"]


def test_prioritize_metadata_dedupes_by_chunk_id() -> None:
    base = [_chunk("c1", "rfc9293"), _chunk("c2", "other")]
    extra = [_chunk("c1", "rfc9293")]
    out = prioritize_metadata(base, {"rfc9293"}, extra)
    assert [c.chunk_id for c in out] == ["c1", "c2"]


def test_prioritize_metadata_noop_when_no_related() -> None:
    base = [_chunk("c1", "a"), _chunk("c2", "b")]
    assert prioritize_metadata(base, set(), []) is base
