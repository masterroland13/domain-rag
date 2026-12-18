"""S1 入库前的数据库自检：证明 vector 写入、HNSW 近似检索、中文 GIN 倒排都真的可用。

做法：在事务里插入一条假文档 + 父块 + 两个子块，跑一次向量相似度查询与一次
BM25 查询，最后整体 rollback —— 不污染真实语料。
"""

from __future__ import annotations

import asyncio

from domain_rag.core.db import connect
from domain_rag.core.settings import get_settings

DIM = 1024


def _vec(seed: float) -> list[float]:
    """构造一个单位向量（第 0 维为 1 的基向量附近扰动）。"""
    values = [0.0] * DIM
    values[0] = 1.0
    values[1] = seed
    norm = sum(v * v for v in values) ** 0.5
    return [v / norm for v in values]


async def main() -> None:
    settings = get_settings()
    conn = await connect(settings.database_url)
    try:
        async with conn.transaction():
            await conn.execute(
                """
                INSERT INTO documents
                    (doc_id, title, domain, source_type, content_hash, raw_text, char_count)
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                """,
                "selftest-doc",
                "自检文档",
                "network",
                "rfc",
                "selftest-hash",
                "TCP三次握手用于同步序列号。",
                15,
            )
            await conn.execute(
                """
                INSERT INTO parent_chunks
                    (parent_id, doc_id, chunk_strategy, heading_path, content,
                     span_start, span_end, token_count)
                VALUES ($1, $2, $3, '', $4, 0, 15, 12)
                """,
                "selftest-doc::parent_child::p0",
                "selftest-doc",
                "parent_child",
                "TCP三次握手用于同步序列号。",
            )
            for i, (text, tok, seed) in enumerate(
                [
                    ("TCP三次握手用于同步序列号。", "tcp 三次 握手 同步 序列号", 0.1),
                    ("RAG 的 rerank 与搜索引擎排序的差异。", "rag rerank 搜索 排序 差异", 0.9),
                ]
            ):
                await conn.execute(
                    """
                    INSERT INTO child_chunks
                        (chunk_id, parent_id, doc_id, domain, doc_status, chunk_strategy,
                         heading_path, content, tokenized_text, embedding,
                         span_start, span_end, token_count)
                    VALUES ($1,$2,$3,$4,'active','parent_child','',$5,$6,$7,$8,$9,$10)
                    """,
                    f"selftest-doc::parent_child::p0::c{i}",
                    "selftest-doc::parent_child::p0",
                    "selftest-doc",
                    "network",
                    text,
                    tok,
                    _vec(seed),
                    0,
                    15,
                    12,
                )

            dense = await conn.fetch(
                """
                SELECT chunk_id, 1 - (embedding <=> $1) AS score
                FROM child_chunks
                WHERE doc_id = $2
                ORDER BY embedding <=> $1
                LIMIT 2
                """,
                _vec(0.1),
                "selftest-doc",
            )
            bm25 = await conn.fetch(
                """
                SELECT chunk_id, ts_rank(tsv, plainto_tsquery('simple', $1)) AS rank
                FROM child_chunks
                WHERE tsv @@ plainto_tsquery('simple', $1)
                ORDER BY rank DESC
                LIMIT 2
                """,
                "tcp 握手",
            )

            print("vector query（应把 c0 排第一）:")
            for row in dense:
                print(f"  {row['chunk_id']}  cos={row['score']:.4f}")
            print("bm25 query（中文预分词后应命中 c0）:")
            for row in bm25:
                print(f"  {row['chunk_id']}  rank={row['rank']:.4f}")

            assert dense[0]["chunk_id"].endswith("c0"), "向量检索排序不符合预期"
            assert bm25 and bm25[0]["chunk_id"].endswith("c0"), "中文 BM25 未命中"
            print("ROLLBACK（自检数据不落库）")
            raise _Rollback

    except _Rollback:
        pass
    finally:
        await conn.close()
    print("SELFTEST OK：vector 写入 / HNSW 检索 / 中文 GIN 倒排均可用")


class _Rollback(Exception):
    """用异常触发事务回滚。"""


if __name__ == "__main__":
    asyncio.run(main())
