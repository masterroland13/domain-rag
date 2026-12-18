"""入库器：幂等 upsert + 批量向量化 + 父子块写入。

三种运行形态：
- `ingest_document`：单篇（CLI 试水、测试用）；
- `ingest_batch`：多篇一次性向量化（全量灌库，快 5–10 倍）；
- 两者共用 `_write_doc`，写入逻辑只有一份。

幂等策略：
1. `documents` 按 doc_id UPSERT；
2. content_hash 重复的文档直接跳过并报告（不报错，因为跨仓库重复很常见）；
3. 同 (doc_id, chunk_strategy) 的旧 parent/child 先删后插（child 随 parent cascade），
   改切分参数重跑不会残留孤儿块。

安全策略：**先向量化再落库**，且支持 `cost_budget_rmb` 预算上限；
超预算直接中止，不产生半成品数据。
"""

from __future__ import annotations

import time
from typing import Any

import asyncpg
from pydantic import BaseModel

from domain_rag.core.cost import PricingTable, load_pricing
from domain_rag.core.types import Chunk, ParsedDocument
from domain_rag.ingestion.chunkers import estimate_tokens, parent_spans
from domain_rag.ingestion.tokenizer import to_tokenized_text
from domain_rag.providers.embedding import EmbeddingProvider


class IngestStats(BaseModel):
    doc_id: str
    strategy: str
    parents: int = 0
    children: int = 0
    embed_tokens: int = 0
    cost_rmb: float = 0.0
    elapsed_s: float = 0.0
    skipped: bool = False
    reason: str = ""


class BudgetExceeded(RuntimeError):
    pass


EMBED_COST_PER_1M_DEFAULT = 0.5  # 与 configs/pricing.yaml 的 bge-m3 对齐


def embed_text(chunk: Chunk) -> str:
    """喂给 Embedding 的文本：标题路径 + 正文。

    标题路径能显著提升「这属于哪一节」的语义信号，但**存储的 content 仍是原文切片**，
    保证 span 精确性不被破坏。
    """
    return f"{chunk.heading_path}\n{chunk.content}" if chunk.heading_path else chunk.content


def _embedding_cost(pricing: PricingTable | None, model: str, tokens: int) -> float:
    table = pricing or load_pricing()
    try:
        return table.embedding_cost(model, tokens)
    except KeyError:
        return tokens / 1_000_000 * EMBED_COST_PER_1M_DEFAULT


def estimate_batch_cost(chunks_per_doc: list[list[Chunk]], *, tokens_per_1m: float) -> float:
    """落库前的成本预估（不调用 API），用于预算闸门。"""
    tokens = sum(estimate_tokens(embed_text(c)) for chunks in chunks_per_doc for c in chunks)
    return round(tokens / 1_000_000 * tokens_per_1m, 4)


async def _existing_state(
    conn: asyncpg.Connection,
) -> tuple[dict[str, str], dict[str, str], set[tuple[str, str]]]:
    """返回 (doc_id → content_hash, content_hash → doc_id, 已建的 (doc_id, strategy) 集合)。

    三个方向都要：
    - 按 doc_id 比对可判断「这篇自身是否已是最新」，避免无谓重灌；
    - 按 hash 比对可判断「内容是否与另一篇重复」，避免重复入库；
    - 按 (doc_id, strategy) 判断「这套切分是否已经建过」。

    第三条是必须的：E0 需要 `fixed_512`、E1 需要 `parent_child` 共存，
    如果只比 content_hash，第二次换策略重灌会把全部 706 篇判成「内容未变化」直接跳过，
    结果 E0 一条 chunk 都没有，跑出全 0 分还看不出原因。
    """
    rows = await conn.fetch("SELECT doc_id, content_hash FROM documents")
    by_id = {row["doc_id"]: row["content_hash"] for row in rows}
    by_hash: dict[str, str] = {}
    for row in rows:
        by_hash.setdefault(row["content_hash"], row["doc_id"])

    built = await conn.fetch(
        "SELECT DISTINCT doc_id, chunk_strategy FROM child_chunks WHERE chunk_strategy IS NOT NULL"
    )
    existing_pairs = {(row["doc_id"], row["chunk_strategy"]) for row in built}
    return by_id, by_hash, existing_pairs


async def _write_doc(
    conn: asyncpg.Connection,
    doc: ParsedDocument,
    chunks: list[Chunk],
    vectors: list[list[float]],
) -> None:
    strategy = chunks[0].chunk_strategy
    async with conn.transaction():
        await conn.execute(
            """
            INSERT INTO documents
                (doc_id, title, domain, source_type, source_url, version, status,
                 superseded_by, content_hash, raw_text, char_count)
            VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)
            ON CONFLICT (doc_id) DO UPDATE SET
                title = EXCLUDED.title,
                domain = EXCLUDED.domain,
                source_type = EXCLUDED.source_type,
                source_url = EXCLUDED.source_url,
                version = EXCLUDED.version,
                status = EXCLUDED.status,
                superseded_by = EXCLUDED.superseded_by,
                content_hash = EXCLUDED.content_hash,
                raw_text = EXCLUDED.raw_text,
                char_count = EXCLUDED.char_count
            """,
            doc.doc_id,
            doc.title,
            doc.domain.value,
            doc.source_type,
            doc.source_url,
            doc.version,
            doc.status.value,
            doc.superseded_by,
            doc.content_hash,
            doc.raw_text,
            doc.char_count,
        )

        await conn.execute(
            "DELETE FROM parent_chunks WHERE doc_id = $1 AND chunk_strategy = $2",
            doc.doc_id,
            strategy,
        )

        spans = parent_spans(chunks)
        first_heading: dict[str, str] = {}
        for chunk in chunks:
            first_heading.setdefault(chunk.parent_id, chunk.heading_path)

        await conn.executemany(
            """
            INSERT INTO parent_chunks
                (parent_id, doc_id, chunk_strategy, heading_path, content,
                 span_start, span_end, token_count)
            VALUES ($1,$2,$3,$4,$5,$6,$7,$8)
            """,
            [
                (
                    parent_id,
                    doc.doc_id,
                    strategy,
                    first_heading.get(parent_id, ""),
                    doc.raw_text[lo:hi],
                    lo,
                    hi,
                    estimate_tokens(doc.raw_text[lo:hi]),
                )
                for parent_id, (lo, hi) in spans.items()
            ],
        )

        await conn.executemany(
            """
            INSERT INTO child_chunks
                (chunk_id, parent_id, doc_id, domain, doc_status, doc_version, superseded_by,
                 chunk_strategy, heading_path, content, tokenized_text, embedding,
                 span_start, span_end, token_count)
            VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15)
            """,
            [
                (
                    chunk.chunk_id,
                    chunk.parent_id,
                    chunk.doc_id,
                    chunk.domain.value,
                    chunk.doc_status.value,
                    chunk.doc_version,
                    doc.superseded_by,
                    chunk.chunk_strategy,
                    chunk.heading_path,
                    chunk.content,
                    to_tokenized_text(embed_text(chunk)),
                    vector,
                    chunk.span_start,
                    chunk.span_end,
                    chunk.token_count,
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            ],
        )


async def ingest_document(
    conn: asyncpg.Connection,
    doc: ParsedDocument,
    chunks: list[Chunk],
    embedder: EmbeddingProvider,
    *,
    pricing: PricingTable | None = None,
) -> IngestStats:
    started = time.perf_counter()
    if not chunks:
        return IngestStats(
            doc_id=doc.doc_id, strategy="none", skipped=True, reason="没有切出任何 chunk"
        )

    stats = IngestStats(
        doc_id=doc.doc_id,
        strategy=chunks[0].chunk_strategy,
        parents=len({c.parent_id for c in chunks}),
    )

    duplicate = await conn.fetchval(
        "SELECT doc_id FROM documents WHERE content_hash = $1 AND doc_id <> $2",
        doc.content_hash,
        doc.doc_id,
    )
    if duplicate:
        stats.skipped = True
        stats.reason = f"内容与已有文档重复：{duplicate}"
        stats.elapsed_s = round(time.perf_counter() - started, 2)
        return stats

    embedded = await embedder.embed([embed_text(c) for c in chunks])
    if len(embedded.vectors) != len(chunks):
        raise RuntimeError(
            f"向量条数不符：chunk {len(chunks)} 条，向量 {len(embedded.vectors)} 条"
        )

    await _write_doc(conn, doc, chunks, embedded.vectors)

    stats.children = len(chunks)
    stats.embed_tokens = embedded.total_tokens
    stats.cost_rmb = _embedding_cost(pricing, embedder.model, embedded.total_tokens)
    stats.elapsed_s = round(time.perf_counter() - started, 2)
    return stats


async def ingest_batch(
    conn: asyncpg.Connection,
    items: list[tuple[ParsedDocument, list[Chunk]]],
    embedder: EmbeddingProvider,
    *,
    pricing: PricingTable | None = None,
    cost_budget_rmb: float | None = None,
    progress: Any = None,
    group_size: int = 20,
    reconnect: Any = None,
) -> list[IngestStats]:
    """批量入库：分小组「向量化 → 立刻落库」，任何一组失败都不丢已完成的进度。

    为什么分组而不是一次性：
    - 25k chunk 一次提交会打爆 TPM 限额，且失败后全部重来；
    - 分组后重跑会自动跳过已入库文档（content_hash 比对），天然可续跑。

    `reconnect` 用于修掉「长任务中数据库连接被服务端静默关闭」：
    Neon / pgbouncer 会回收空闲连接，而向量化期间连接可能空转几分钟。
    """

    async def _ensure_conn(current: asyncpg.Connection) -> asyncpg.Connection:
        if reconnect is None:
            return current
        try:
            if current.is_closed():
                raise asyncpg.InterfaceError("connection is closed")
        except Exception:
            return await reconnect()
        return current

    started = time.perf_counter()
    stale_by_id, by_hash, built_pairs = await _existing_state(conn)
    results: list[IngestStats] = []

    pending: list[tuple[ParsedDocument, list[Chunk]]] = []
    seen_hash: set[str] = set()
    for doc, chunks in items:
        if not chunks:
            results.append(
                IngestStats(doc_id=doc.doc_id, strategy="none", skipped=True, reason="无 chunk")
            )
            continue

        existing_hash = stale_by_id.get(doc.doc_id)
        already_built = (doc.doc_id, chunks[0].chunk_strategy) in built_pairs
        if existing_hash == doc.content_hash and already_built:
            # 这篇内容没变，且这套切分已经建过：无需重新向量化
            results.append(
                IngestStats(
                    doc_id=doc.doc_id,
                    strategy=chunks[0].chunk_strategy,
                    skipped=True,
                    reason="内容未变化且该切分已存在",
                )
            )
            continue

        duplicate_of = by_hash.get(doc.content_hash)
        if duplicate_of and duplicate_of != doc.doc_id and existing_hash is None:
            # 内容与另一篇完全一致，且本篇尚未入库：跳过（避免同内容两份记录）
            results.append(
                IngestStats(
                    doc_id=doc.doc_id,
                    strategy=chunks[0].chunk_strategy,
                    skipped=True,
                    reason=f"内容与已有文档重复：{duplicate_of}",
                )
            )
            continue

        if doc.content_hash in seen_hash:
            results.append(
                IngestStats(
                    doc_id=doc.doc_id,
                    strategy=chunks[0].chunk_strategy,
                    skipped=True,
                    reason="批内内容重复",
                )
            )
            continue

        seen_hash.add(doc.content_hash)
        pending.append((doc, chunks))

    if not pending:
        return results

    total_tokens = 0
    total_cost = 0.0

    for offset in range(0, len(pending), group_size):
        group = pending[offset : offset + group_size]
        group_chunks = [chunk for _, chunks in group for chunk in chunks]
        group_tokens_est = sum(estimate_tokens(embed_text(c)) for c in group_chunks)

        if cost_budget_rmb is not None:
            projected_group = _embedding_cost(pricing, embedder.model, group_tokens_est)
            if total_cost + projected_group > cost_budget_rmb:
                for doc, chunks in pending[offset:]:
                    results.append(
                        IngestStats(
                            doc_id=doc.doc_id,
                            strategy=chunks[0].chunk_strategy,
                            skipped=True,
                            reason=f"超出预算上限 ¥{cost_budget_rmb:.2f}，未处理",
                        )
                    )
                break

        try:
            embedded = await embedder.embed([embed_text(c) for c in group_chunks])
        except Exception as exc:
            # 这一组失败：记录原因，停止后续（避免连续打 429），已完成的保留在库里
            for doc, chunks in pending[offset:]:
                results.append(
                    IngestStats(
                        doc_id=doc.doc_id,
                        strategy=chunks[0].chunk_strategy,
                        skipped=True,
                        reason=f"向量化失败：{type(exc).__name__}: {str(exc)[:120]}",
                    )
                )
            break

        if len(embedded.vectors) != len(group_chunks):
            raise RuntimeError(
                f"向量条数不符：chunk {len(group_chunks)} 条，向量 {len(embedded.vectors)} 条"
            )

        cursor = 0
        for doc, chunks in group:
            vectors = embedded.vectors[cursor : cursor + len(chunks)]
            cursor += len(chunks)
            conn = await _ensure_conn(conn)
            try:
                await _write_doc(conn, doc, chunks, vectors)
            except (asyncpg.InterfaceError, asyncpg.ConnectionDoesNotExistError):
                # 连接在写入瞬间被断：向量已在内存，重连后重写即可，无需重新计费
                if reconnect is None:
                    raise
                conn = await reconnect()
                await _write_doc(conn, doc, chunks, vectors)
            stats = IngestStats(
                doc_id=doc.doc_id,
                strategy=chunks[0].chunk_strategy,
                parents=len({c.parent_id for c in chunks}),
                children=len(chunks),
                embed_tokens=sum(estimate_tokens(embed_text(c)) for c in chunks),
                cost_rmb=_embedding_cost(
                    pricing,
                    embedder.model,
                    sum(estimate_tokens(embed_text(c)) for c in chunks),
                ),
                elapsed_s=round(time.perf_counter() - started, 2),
            )
            results.append(stats)
            if progress is not None:
                progress(stats)

        total_tokens += embedded.total_tokens
        total_cost += _embedding_cost(pricing, embedder.model, embedded.total_tokens)

    return results
