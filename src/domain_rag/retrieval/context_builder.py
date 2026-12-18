"""上下文组装：父块去重、版本标注、Token 预算裁剪。

三个细节决定成败：
1. **父块去重**：同一章节的多个子块同时命中时，只投喂一次父块，否则预算被重复内容吃掉（坑 #4）。
2. **版本标注**：废弃文档必须在块头显式标注，否则模型会把新旧条款拼在一起（坑 #7）。
3. **句柄化引用**：用 [c1] [c2] 替代长 chunk_id，既省 token，也显著降低伪造引用的概率。
"""

from __future__ import annotations

from pydantic import BaseModel

from domain_rag.core.types import DocStatus, RetrievedChunk
from domain_rag.ingestion.chunkers import estimate_tokens


class ContextBlock(BaseModel):
    handle: str
    chunk_id: str
    doc_id: str
    heading_path: str
    text: str
    tokens: int
    truncated: bool = False


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """按估算 token 截断，保留前缀。"""
    if estimate_tokens(text) <= max_tokens:
        return text
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    ratio = (cjk + (len(text) - cjk) / 4) / max(len(text), 1)
    max_chars = max(16, int(max_tokens / max(ratio, 0.25)))
    return text[:max_chars].rstrip() + "…"


def _version_note(chunk: RetrievedChunk, annotate: bool) -> str:
    if not annotate:
        return ""
    if chunk.doc_status is DocStatus.DEPRECATED:
        successor = chunk.superseded_by or "新版文档"
        return f" | 状态: 已废弃，由 {successor} 替代"
    if chunk.doc_status is DocStatus.DRAFT:
        return " | 状态: 草稿"
    return " | 状态: 现行"


def build_context(
    chunks: list[RetrievedChunk],
    *,
    max_tokens: int = 3500,
    dedup_parent: bool = True,
    annotate_version_status: bool = False,
) -> list[ContextBlock]:
    if max_tokens <= 0:
        raise ValueError("max_tokens 必须为正数")

    blocks: list[ContextBlock] = []
    seen_parents: set[str] = set()
    used_tokens = 0

    for chunk in chunks:
        if dedup_parent and chunk.parent_id in seen_parents:
            continue
        body = chunk.parent_content or chunk.content
        header = (
            f"[c{len(blocks) + 1}] 文档: {chunk.doc_id}"
            f" | 章节: {chunk.heading_path or '-'}"
            f"{_version_note(chunk, annotate_version_status)}"
        )
        text = f"{header}\n{body}"
        tokens = estimate_tokens(text)

        if not blocks and tokens > max_tokens:
            # 单块就超预算：截断而不是直接丢弃，否则会返回"无依据"
            text = truncate_to_tokens(text, max_tokens)
            tokens = estimate_tokens(text)
            blocks.append(
                ContextBlock(
                    handle="c1",
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    heading_path=chunk.heading_path,
                    text=text,
                    tokens=tokens,
                    truncated=True,
                )
            )
            seen_parents.add(chunk.parent_id)
            break

        if used_tokens + tokens > max_tokens:
            break

        blocks.append(
            ContextBlock(
                handle=f"c{len(blocks) + 1}",
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                heading_path=chunk.heading_path,
                text=text,
                tokens=tokens,
            )
        )
        seen_parents.add(chunk.parent_id)
        used_tokens += tokens

    return blocks
