"""分词：领域专词必须能被切出来，否则中文 BM25 白做。"""

from __future__ import annotations

from domain_rag.ingestion.tokenizer import load_user_dict, to_tokenized_text, tokenize


def test_user_dict_loads() -> None:
    assert load_user_dict() is True


def test_mixed_chinese_english_is_split() -> None:
    tokens = tokenize("SNMP Agent 收到 GetRequest 后查询 MIB")
    assert "getrequest" in tokens
    assert "mib" in tokens
    # 中英混排不能退化成整句一个词
    assert len(tokens) >= 5


def test_domain_term_tcp_handshake() -> None:
    tokens = tokenize("TCP三次握手过程中服务端进入SYN-RECEIVED状态")
    joined = " ".join(tokens)
    assert "tcp" in tokens
    assert "syn-received" in tokens or "syn" in joined


def test_punctuation_only_is_dropped() -> None:
    tokens = tokenize("...... ——— 【】\n")
    assert tokens == []


def test_tokenized_text_is_space_joined_and_lowercase() -> None:
    text = to_tokenized_text("RAG 与 GraphRAG 的区别")
    assert "  " not in text
    assert text == text.lower()
    assert "graphrag" in text
