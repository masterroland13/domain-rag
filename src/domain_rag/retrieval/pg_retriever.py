"""检索层（S1 阶段先落地稠密检索，混合检索与重排在 S2/S6 补齐）。

SQL 里的 `<=>` 是 pgvector 的余弦距离，`1 - 距离 = 余弦相似度`。
排序必须直接写 `ORDER BY embedding <=> $1`，才能命中 HNSW 索引；
若包一层子查询再排序，优化器可能退化成全表扫描。
"""

from __future__ import annotations

import asyncpg

from domain_rag.core.types import Domain, RetrievedChunk
from domain_rag.providers.embedding import EmbeddingProvider

_SELECT = """
SELECT c.chunk_id, c.parent_id, c.doc_id, c.domain, c.doc_status, c.doc_version,
       c.superseded_by, c.heading_path, c.content, p.content AS parent_content,
       c.span_start, c.span_end,
       1 - (c.embedding <=> $1) AS dense_score
FROM child_chunks c
JOIN parent_chunks p ON p.parent_id = c.parent_id
WHERE c.chunk_strategy = $2
  AND ($3::text IS NULL OR c.domain = $3)
  AND ($4::boolean IS FALSE OR c.doc_status = 'active')
ORDER BY c.embedding <=> $1
LIMIT $5
"""


async def dense_search(
    conn: asyncpg.Connection,
    embedder: EmbeddingProvider,
    query: str,
    *,
    top_k: int = 5,
    chunk_strategy: str = "parent_child",
    domain: Domain | None = None,
    only_active: bool = False,
) -> list[RetrievedChunk]:
    embedded = await embedder.embed([query])
    vector = embedded.vectors[0]
    rows = await conn.fetch(
        _SELECT,
        vector,
        chunk_strategy,
        domain.value if domain else None,
        only_active,
        top_k,
    )
    return [
        RetrievedChunk(
            chunk_id=row["chunk_id"],
            parent_id=row["parent_id"],
            doc_id=row["doc_id"],
            domain=Domain(row["domain"]),
            doc_status=row["doc_status"],
            doc_version=row["doc_version"],
            superseded_by=row["superseded_by"],
            heading_path=row["heading_path"],
            content=row["content"],
            parent_content=row["parent_content"],
            span_start=row["span_start"],
            span_end=row["span_end"],
            dense_score=float(row["dense_score"]),
        )
        for row in rows
    ]


class PgDenseRetriever:
    """把连接池封成调用点：每次检索单独借还连接。

    这样生成的 LLM 调用期间不会占着连接，50 并发压测时不会把池打空。
    """

    def __init__(
        self,
        pool: asyncpg.Pool,
        embedder: EmbeddingProvider,
        *,
        chunk_strategy: str = "parent_child",
    ) -> None:
        self._pool = pool
        self._embedder = embedder
        self._strategy = chunk_strategy

    async def __call__(
        self, query: str, *, top_k: int = 5, only_active: bool = False
    ) -> list[RetrievedChunk]:
        async with self._pool.acquire() as conn:
            return await dense_search(
                conn,
                self._embedder,
                query,
                top_k=top_k,
                chunk_strategy=self._strategy,
                only_active=only_active,
            )
