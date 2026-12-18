"""切分器：span 精确性是整套评测的地基，这里全部按闸门标准断言。"""

from __future__ import annotations

from domain_rag.core.types import Domain, ParsedDocument
from domain_rag.ingestion.chunkers import (
    FixedTokenChunker,
    HeadingParentChildChunker,
    estimate_tokens,
    split_blocks,
)

DOC = """# 第一章 TCP 基础

TCP 是一种面向连接的可靠传输协议。它通过三次握手建立连接，通过四次挥手断开连接。
在 SYN-RECEIVED 状态下，服务端已经收到 SYN 并发出 SYN-ACK，正在等待最后的 ACK。

## 1.1 三次握手

客户端发送 SYN，服务端回复 SYN-ACK，客户端再发送 ACK。
这个过程保证了双方都确认了对方的收发能力，也是后续序列号同步的基础。

## 1.2 四次挥手

断开连接需要四次交互，因为 TCP 是全双工的，每个方向都要单独关闭。
TIME-WAIT 状态通常维持 2MSL，用于确保最后一个 ACK 能到达对端。

# 第二章 RAG 检索

检索增强生成把外部知识注入上下文。常见的失败模式是同名异义导致的串域召回，
例如 Agent 在 AI 语境下指智能体，在网络语境下指 SNMP 网管代理。
混合检索通过 BM25 与向量互补，缓解单一语义检索对精确标识符不敏感的问题。
"""


def _doc(raw: str = DOC, source_type: str = "markdown") -> ParsedDocument:
    return ParsedDocument(
        doc_id="test-doc",
        title="测试文档",
        domain=Domain.NETWORK,
        source_type=source_type,
        raw_text=raw,
    )


def test_blocks_are_exact_slices() -> None:
    raw = DOC
    for block in split_blocks(raw):
        assert block.text == raw[block.span_start : block.span_end]
        assert block.text.strip()


def test_heading_path_tracks_nesting() -> None:
    blocks = split_blocks(DOC)
    paths = [b.heading_path for b in blocks if b.is_heading]
    assert any("1.1 三次握手" in p for p in paths)
    # 二级标题路径必须带父级
    assert any("第一章 TCP 基础 > 1.1 三次握手" in p for p in paths)


def test_fixed_chunker_spans_are_exact_and_budgeted() -> None:
    raw = DOC
    chunker = FixedTokenChunker(size=120, overlap=20)
    chunks = chunker.chunk(_doc(raw))

    assert chunks, "必须产出 chunk"
    for chunk in chunks:
        assert chunk.content == raw[chunk.span_start : chunk.span_end]
        assert chunk.token_count <= 120
        assert chunk.chunk_strategy == "fixed_512"
        assert chunk.chunk_id == chunk.parent_id


def test_fixed_chunker_covers_whole_document() -> None:
    raw = DOC
    chunks = FixedTokenChunker(size=120, overlap=0).chunk(_doc(raw))
    meaningful = [c for c in chunks if c.content.strip()]
    # 首尾内容都应被覆盖到（允许空白差异）
    assert raw[meaningful[0].span_start :].strip().startswith(meaningful[0].content.strip()[:20])
    assert meaningful[-1].content.strip().endswith("问题。") or "BM25" in meaningful[-1].content


def test_parent_child_child_inside_parent_and_exact() -> None:
    raw = DOC
    chunker = HeadingParentChildChunker(parent_size=200, child_size=80, child_overlap=16)
    chunks = chunker.chunk(_doc(raw))

    assert len({c.parent_id for c in chunks}) >= 2, "两个一级标题应切出至少两个父块"
    for chunk in chunks:
        assert chunk.content == raw[chunk.span_start : chunk.span_end]
        assert chunk.token_count <= 80
        assert chunk.chunk_id.startswith(chunk.parent_id + "::c")

    # 同一父块内的 chunk 不应跨越两个不同的一级标题
    by_parent: dict[str, list] = {}
    for chunk in chunks:
        by_parent.setdefault(chunk.parent_id, []).append(chunk)
    for group in by_parent.values():
        tops = {c.heading_path.split(" > ")[0] for c in group if c.heading_path}
        assert len(tops) == 1, f"父块跨越了章节：{tops}"


def test_parent_child_has_overlap_between_adjacent_chunks() -> None:
    chunker = HeadingParentChildChunker(parent_size=400, child_size=60, child_overlap=24)
    chunks = chunker.chunk(_doc(DOC))
    overlaps = [
        (a, b)
        for a, b in zip(chunks, chunks[1:], strict=False)
        if a.parent_id == b.parent_id and b.span_start < a.span_end
    ]
    assert overlaps, "开启 overlap 后相邻子块应存在重叠区间"


def test_ids_are_deterministic() -> None:
    chunker = HeadingParentChildChunker(parent_size=200, child_size=80, child_overlap=16)
    first = [c.chunk_id for c in chunker.chunk(_doc(DOC))]
    second = [c.chunk_id for c in chunker.chunk(_doc(DOC))]
    assert first == second


def test_oversized_block_is_split_not_dropped() -> None:
    huge = "# 超长段落\n\n" + ("这是一句很长的中文内容。" * 200)
    chunks = FixedTokenChunker(size=100, overlap=0).chunk(_doc(huge))
    assert len(chunks) > 3
    total = sum(len(c.content) for c in chunks)
    # 允许重叠为 0 时的极少量空白差异，但内容不能被丢
    assert total >= len(huge) * 0.9


def test_rfc_numbered_heading_is_recognized() -> None:
    raw = "1.  Introduction\n\nSome text.\n\n1.1.  Terminology\n\nMore text.\n"
    blocks = split_blocks(raw, source_type="rfc")
    headings = [b for b in blocks if b.is_heading]
    assert len(headings) == 2
    assert headings[1].level == 2


def test_estimate_tokens_is_monotonic() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("a" * 400) >= estimate_tokens("a" * 40)
    assert estimate_tokens("中" * 40) >= 40
