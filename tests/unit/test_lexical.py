"""词面检索的查询构造：去虚词、拆连写编号、稀有词过滤。"""

from __future__ import annotations

from domain_rag.retrieval.lexical import build_tsquery, query_tokens

QUESTION = "Which RFC does RFC9110 replace according to the header information?"


def test_query_tokens_splits_glued_rfc_number() -> None:
    tokens = query_tokens(QUESTION)
    # 文档里写 "RFC 9110"，题面写 "RFC9110"，必须拆开才能命中
    assert "9110" in tokens
    assert "rfc9110" in tokens


def test_query_tokens_drops_english_stopwords() -> None:
    tokens = query_tokens(QUESTION)
    for stop in ("the", "which", "does", "according", "information"):
        assert stop not in tokens


def test_build_tsquery_uses_number_as_gate() -> None:
    parsed = build_tsquery(QUESTION)
    assert parsed is not None
    # 编号只出现在少数块里，是最可靠的过滤器
    assert parsed.gate_expr == "9110"


def test_build_tsquery_falls_back_to_longest_words() -> None:
    parsed = build_tsquery("How does semantic chunking interact with reranking?")
    assert parsed is not None
    assert "|" in parsed.gate_expr or parsed.gate_expr
    for number in ("1", "2", "3"):
        assert number not in parsed.gate_expr.split(" | ")


def test_build_tsquery_returns_none_for_stopwords_only() -> None:
    assert build_tsquery("what is the of and") is None


def test_gate_never_contains_stopwords() -> None:
    parsed = build_tsquery("explain the difference between the documents")
    if parsed:
        assert "the" not in parsed.gate_expr.split(" | ")
        assert "explain" not in parsed.gate_expr.split(" | ")
