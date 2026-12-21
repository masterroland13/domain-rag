"""元数据感知检索（E7）：版本/替代类问题的精确文档锚定。

为什么需要它（诊断证据）：
- 版本冲突题的 gold 几乎都是新版 RFC 页眉里的 `Obsoletes:` 行；
- 问题本身通常**直接写了新版 RFC 编号**（如 "Which RFC does RFC5681 replace"）；
- 但向量/BM25 把编号当普通 token，E3 重排后版本题 Recall 只有 0.222（9 题中 7 题落空）。
纯靠语义检索去猜「RFC 5681 替代谁」是舍近求远：编号是确定性元数据，应该直接查表。

设计约束：
- 只在问题含明确的版本/替代意图词时生效（避免影响多跳 compare 题）；
- 只做**顺序重排/补入**，不改 rerank_score（门控仍只看原重排分数）；
- 只在库内确有相关文档时动作，找不到就原样返回。
"""

from __future__ import annotations

import re

from domain_rag.core.types import DocStatus, Domain, RetrievedChunk

_RFC_RE = re.compile(r"\bRFC[-\s#]*(\d{2,5})\b", re.IGNORECASE)
_VERSION_CUES = re.compile(
    r"\b(replace|replaces|replaced|obsolet\w*|supersed\w*)\b", re.IGNORECASE
)

_DOC_META_SQL = """
SELECT doc_id, superseded_by, status FROM documents
WHERE doc_id = ANY($1::text[]) OR superseded_by = ANY($1::text[])
"""

_EVIDENCE_SQL = """
SELECT chunk_id, parent_id, doc_id, domain, doc_status, doc_version, superseded_by,
       heading_path, content, span_start, span_end
FROM child_chunks
WHERE doc_id = ANY($1::text[])
  AND chunk_strategy = 'parent_child'
  AND (
      content ILIKE '%obsolet%'
      OR content ILIKE '%supersed%'
  )
ORDER BY array_position($1::text[], doc_id), span_start
LIMIT $2
"""


def extract_rfc_numbers(text: str) -> list[str]:
    """抽取问题里的 RFC 编号（支持 `RFC 793` / `RFC793` / `rfc-793`）。"""
    seen: list[str] = []
    for match in _RFC_RE.finditer(text or ""):
        number = match.group(1)
        if number not in seen:
            seen.append(number)
    return seen


def is_version_question(text: str) -> bool:
    """是否属于「谁替代谁 / 版本差异」类问题。"""
    return bool(_VERSION_CUES.search(text or ""))


def prioritize_metadata(
    chunks: list[RetrievedChunk],
    related_doc_ids: set[str],
    extra_chunks: list[RetrievedChunk],
) -> list[RetrievedChunk]:
    """把元数据证据与相关文档的 chunk 提到前面，其余保持原顺序并去重。"""
    if not related_doc_ids and not extra_chunks:
        return chunks

    head: list[RetrievedChunk] = []
    seen: set[str] = set()
    for chunk in extra_chunks:
        if chunk.chunk_id not in seen:
            seen.add(chunk.chunk_id)
            head.append(chunk)
    for chunk in chunks:
        if chunk.doc_id in related_doc_ids and chunk.chunk_id not in seen:
            seen.add(chunk.chunk_id)
            head.append(chunk)
    tail = [chunk for chunk in chunks if chunk.chunk_id not in seen]
    return head + tail


class MetadataBooster:
    """版本/替代类问题的 post-retrieval 重排器。

    调用方把它包在 rerank_fn 外面（或作为 evaluate 的 metadata_booster）：
    输入候选 chunks，输出把 gold 文档页眉 `Obsoletes:` 证据顶到前面的列表。
    """

    def __init__(self, pool, *, extra_limit: int = 4) -> None:
        self._pool = pool
        self._extra_limit = extra_limit

    async def __call__(
        self, question: str, chunks: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        if not is_version_question(question):
            return chunks
        numbers = extract_rfc_numbers(question)
        if not numbers:
            return chunks

        mentioned = [f"rfc{n}" for n in numbers]
        async with self._pool.acquire() as conn:
            docs = await conn.fetch(_DOC_META_SQL, mentioned)

        related: list[str] = []
        for doc_id in mentioned:
            if doc_id not in related:
                related.append(doc_id)
        # 如果问题提到的是旧版编号，把替代它的新版也纳入
        for row in docs:
            if row["superseded_by"] and row["superseded_by"] not in related:
                related.append(row["superseded_by"])
            # 提到新版时不必把旧版也放在最前（gold 在新版页眉）
        if not related:
            return chunks

        extra: list[RetrievedChunk] = []
        try:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(_EVIDENCE_SQL, related, self._extra_limit)
            for row in rows:
                extra.append(
                    RetrievedChunk(
                        chunk_id=row["chunk_id"],
                        parent_id=row["parent_id"],
                        doc_id=row["doc_id"],
                        domain=Domain(row["domain"]),
                        doc_status=DocStatus(row["doc_status"]),
                        doc_version=row["doc_version"] or "1.0",
                        superseded_by=row["superseded_by"],
                        heading_path=row["heading_path"] or "",
                        content=row["content"],
                        span_start=row["span_start"],
                        span_end=row["span_end"],
                    )
                )
        except Exception:  # noqa: BLE001 - 元数据补充失败时退回原排序
            extra = []

        return prioritize_metadata(chunks, set(related), extra)
