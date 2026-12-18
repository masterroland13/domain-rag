"""切分器：FixedTokenChunker 与 HeadingParentChildChunker。

两条铁律（写进代码，不靠自觉）：
1. **span 精确**：每个 chunk 的 content 必须等于 raw_text[span_start:span_end]，
   这是坑 #2 的前提——评测集锚定原文区间，换切分策略后 Recall 仍可对比。
2. **不切碎语义**：按段落块打包，块内不硬切；只有单个块超预算时才降级为字符级切分。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from domain_rag.core.types import Chunk, ParsedDocument


def estimate_tokens(text: str) -> int:
    """轻量 token 估算：CJK 约 1 字 1 token，其余约 4 字符 1 token。

    不是精确 tokenizer，但足够做预算控制；真实用量以 API 返回为准。
    """
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return max(1, cjk + other // 4)


@dataclass(frozen=True)
class Block:
    span_start: int
    span_end: int
    text: str
    heading_path: str
    is_heading: bool = False
    level: int = 0


_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_RFC_HEADING = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+([A-Z][^\n]{1,80})$")


def _heading_of(line: str, source_type: str) -> tuple[int, str] | None:
    """返回 (level, title)；不是标题返回 None。"""
    stripped = line.strip()
    if not stripped:
        return None
    if source_type == "markdown":
        m = _MD_HEADING.match(stripped)
        if m:
            return len(m.group(1)), m.group(2).strip()
        return None
    m = _RFC_HEADING.match(stripped)
    if m:
        return m.group(1).count(".") + 1, f"{m.group(1)}. {m.group(2).strip()}"
    return None


def split_blocks(raw: str, source_type: str = "markdown") -> list[Block]:
    """把原文切成「段落块」，保证每块 content 与原文切片严格一致。

    规则：空行分段；标题行自成一块并更新 heading_path。
    块之间允许存在空行/标题，因此打包 chunk 时按首块 start 到末块 end 整体切片，
    空白与标题自然包含在内，span 依然精确。
    """
    lines: list[tuple[int, int, str]] = []
    offset = 0
    for line in raw.splitlines(keepends=True):
        lines.append((offset, offset + len(line), line))
        offset += len(line)

    blocks: list[Block] = []
    stack: list[tuple[int, str]] = []

    buf_start: int | None = None
    buf_end: int | None = None
    buf_heading = ""
    buf_is_heading = False
    buf_level = 0

    def flush() -> None:
        nonlocal buf_start, buf_end, buf_heading, buf_is_heading, buf_level
        if buf_start is None or buf_end is None:
            return
        text = raw[buf_start:buf_end]
        if text.strip():
            blocks.append(
                Block(
                    span_start=buf_start,
                    span_end=buf_end,
                    text=text,
                    heading_path=buf_heading,
                    is_heading=buf_is_heading,
                    level=buf_level,
                )
            )
        buf_start = buf_end = None
        buf_is_heading = False
        buf_level = 0

    for start, end, line in lines:
        heading = _heading_of(line, source_type)
        if heading is not None:
            flush()
            level, title = heading
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            buf_start, buf_end = start, end
            buf_heading = " > ".join(t for _, t in stack)
            buf_is_heading = True
            buf_level = level
            continue

        if not line.strip():
            flush()
            continue

        if buf_start is None:
            buf_start = start
            buf_heading = " > ".join(t for _, t in stack)
        buf_end = end

    flush()
    return blocks


def _split_oversized(block: Block, max_tokens: int) -> list[Block]:
    """单个块超过预算时，按字符近似切分，尽量落在句末标点后。"""
    if estimate_tokens(block.text) <= max_tokens:
        return [block]

    # CJK 近似 1 token/字，这里按估算比例换算出字符上限
    cjk = sum(1 for ch in block.text if "\u4e00" <= ch <= "\u9fff")
    ratio = (cjk + (len(block.text) - cjk) / 4) / max(len(block.text), 1)
    max_chars = max(1, int(max_tokens / max(ratio, 0.25)))

    pieces: list[Block] = []
    pos = 0
    text = block.text
    while pos < len(text):
        end = min(pos + max_chars, len(text))
        if end < len(text):
            window = text[pos:end]
            cut = max(
                window.rfind("。"), window.rfind("！"), window.rfind("？"), window.rfind("\n")
            )
            if cut > max_chars // 2:
                end = pos + cut + 1
        piece_text = text[pos:end]
        pieces.append(
            Block(
                span_start=block.span_start + pos,
                span_end=block.span_start + end,
                text=piece_text,
                heading_path=block.heading_path,
            )
        )
        pos = end
    return pieces


def _pack(blocks: list[Block], size: int, overlap: int) -> list[tuple[int, int, str]]:
    """把块打成预算窗口，返回 (start, end, heading_path)。

    重叠以「整块」为单位回带，避免把词切成两半。
    关键细节：只带着重叠块、还没装入新内容时不允许再开新窗口，
    否则会产出与上一窗尾部完全重复的 chunk（既浪费预算又污染召回）。
    """
    windows: list[tuple[int, int, str]] = []
    current: list[Block] = []
    current_tokens = 0
    has_new = False

    def emit(force: bool = False) -> None:
        nonlocal current, current_tokens, has_new
        if not current or (not has_new and not force):
            return
        start, end = current[0].span_start, current[-1].span_end
        window = (start, end, current[0].heading_path)
        if not windows or windows[-1][:2] != window[:2]:
            windows.append(window)
        carry: list[Block] = []
        carry_tokens = 0
        for blk in reversed(current):
            t = estimate_tokens(blk.text)
            if carry_tokens + t > overlap:
                break
            carry.insert(0, blk)
            carry_tokens += t
        current = carry
        current_tokens = carry_tokens
        has_new = False

    for block in blocks:
        for piece in _split_oversized(block, size):
            t = estimate_tokens(piece.text)
            if current and has_new and current_tokens + t > size:
                emit()
            current.append(piece)
            current_tokens += t
            has_new = True

    emit(force=True)
    return windows


def _blocks_for(doc: ParsedDocument) -> list[Block]:
    style = "rfc" if doc.source_type == "rfc" else "markdown"
    return split_blocks(doc.raw_text, source_type=style)


class FixedTokenChunker:
    """E0 基线：固定 token 窗口切分，每个 chunk 自成一个父块。"""

    def __init__(self, size: int = 512, overlap: int = 64, strategy: str = "fixed_512") -> None:
        if overlap >= size:
            raise ValueError("overlap 必须小于 size")
        self.size = size
        self.overlap = overlap
        self.strategy = strategy

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        blocks = _blocks_for(doc)
        windows = _pack(blocks, self.size, self.overlap)
        chunks: list[Chunk] = []
        for i, (start, end, heading) in enumerate(windows):
            parent_id = f"{doc.doc_id}::{self.strategy}::p{i}"
            content = doc.raw_text[start:end]
            chunks.append(
                Chunk(
                    chunk_id=parent_id,
                    doc_id=doc.doc_id,
                    parent_id=parent_id,
                    domain=doc.domain,
                    doc_status=doc.status,
                    doc_version=doc.version,
                    chunk_strategy=self.strategy,
                    heading_path=heading,
                    content=content,
                    span_start=start,
                    span_end=end,
                    token_count=estimate_tokens(content),
                )
            )
        return chunks


class HeadingParentChildChunker:
    """E1+：按标题边界切父块（~1024），父块内再切子块（~256）用于检索。"""

    def __init__(
        self,
        parent_size: int = 1024,
        child_size: int = 256,
        child_overlap: int = 32,
        split_at_level: int = 2,
        strategy: str = "parent_child",
    ) -> None:
        if child_size >= parent_size:
            raise ValueError("child_size 必须小于 parent_size")
        if child_overlap >= child_size:
            raise ValueError("child_overlap 必须小于 child_size")
        self.parent_size = parent_size
        self.child_size = child_size
        self.child_overlap = child_overlap
        self.split_at_level = split_at_level
        self.strategy = strategy

    def _parent_groups(self, blocks: list[Block]) -> list[list[Block]]:
        groups: list[list[Block]] = []
        current: list[Block] = []
        tokens = 0
        for block in blocks:
            # 遇到一级/二级标题强制开新父块，保证父块不跨章节
            if block.is_heading and block.level <= self.split_at_level and current:
                groups.append(current)
                current, tokens = [], 0
            pieces = _split_oversized(block, self.child_size)
            for piece in pieces:
                t = estimate_tokens(piece.text)
                if current and tokens + t > self.parent_size:
                    groups.append(current)
                    current, tokens = [], 0
                current.append(piece)
                tokens += t
        if current:
            groups.append(current)
        return groups

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        blocks = _blocks_for(doc)
        chunks: list[Chunk] = []
        for pi, group in enumerate(self._parent_groups(blocks)):
            parent_id = f"{doc.doc_id}::{self.strategy}::p{pi}"
            windows = _pack(group, self.child_size, self.child_overlap)
            for ci, (start, end, heading) in enumerate(windows):
                content = doc.raw_text[start:end]
                chunks.append(
                    Chunk(
                        chunk_id=f"{parent_id}::c{ci}",
                        doc_id=doc.doc_id,
                        parent_id=parent_id,
                        domain=doc.domain,
                        doc_status=doc.status,
                        doc_version=doc.version,
                        chunk_strategy=self.strategy,
                        heading_path=heading,
                        content=content,
                        span_start=start,
                        span_end=end,
                        token_count=estimate_tokens(content),
                    )
                )
        return chunks


def parent_spans(chunks: list[Chunk]) -> dict[str, tuple[int, int]]:
    """从子块反推父块范围（父子策略下父块 = 其所有子块的并集区间）。"""
    spans: dict[str, tuple[int, int]] = {}
    for chunk in chunks:
        lo, hi = spans.get(chunk.parent_id, (chunk.span_start, chunk.span_end))
        spans[chunk.parent_id] = (min(lo, chunk.span_start), max(hi, chunk.span_end))
    return spans


__all__ = [
    "Block",
    "FixedTokenChunker",
    "HeadingParentChildChunker",
    "estimate_tokens",
    "parent_spans",
    "split_blocks",
]
