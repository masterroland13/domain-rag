"""诊断：给定查询，分别看「BM25 倒排命中数」与「稠密检索首条」。

用途：量化语言不一致带来的风险。
语料以英文为主时，纯中文查询经 jieba 分词后与英文 tsvector 零重叠，
BM25 会召回 0 条——此时混合检索（E2）的收益会被误读成"BM25 没用"，
其实只是语言不匹配。

用法：
    uv run python scripts/check_bm25.py "三次握手如何建立连接"
    uv run python scripts/check_bm25.py "Agent 指的是什么"
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))

from domain_rag.core.db import connect  # noqa: E402
from domain_rag.core.settings import get_settings  # noqa: E402
from domain_rag.ingestion.tokenizer import tokenize  # noqa: E402
from domain_rag.providers.embedding import build_embedder  # noqa: E402
from domain_rag.retrieval.pg_retriever import dense_search  # noqa: E402

cli = typer.Typer(add_completion=False, help="对比 BM25 与稠密检索在同一查询上的表现")


async def _run(query: str) -> None:
    tokens = tokenize(query)
    typer.echo(f"查询     : {query}")
    typer.echo(f"jieba 词 : {tokens[:14]}{' …' if len(tokens) > 14 else ''}")

    conn = await connect(get_settings().database_url)
    try:
        # 注意：plainto_tsquery 是 AND 语义，中文词几乎必然零命中；
        # 要模拟真实的混合检索必须用 to_tsquery 的 OR 语义，并把每个词加引号，
        # 否则 `+` `-` `.` 会被当成 tsquery 运算符。
        quoted = " | ".join(f"'{token}'" for token in tokens)
        bm25_or = await conn.fetchval(
            "SELECT count(*) FROM child_chunks WHERE tsv @@ to_tsquery('simple', $1)", quoted
        )
        bm25_and = await conn.fetchval(
            "SELECT count(*) FROM child_chunks WHERE tsv @@ to_tsquery('simple', $1)",
            " & ".join(f"'{token}'" for token in tokens),
        )
        chinese_tokens = [t for t in tokens if any("\u4e00" <= c <= "\u9fff" for c in t)]
        matched_chinese = (
            await conn.fetchval(
                "SELECT count(*) FROM child_chunks WHERE tsv @@ to_tsquery('simple', $1)",
                " | ".join(f"'{token}'" for token in chinese_tokens),
            )
            if chinese_tokens
            else 0
        )
        typer.echo(f"BM25(OR)  命中片段 : {bm25_or}")
        typer.echo(f"BM25(AND) 命中片段 : {bm25_and}")
        typer.echo(f"仅中文词命中片段 : {matched_chinese}")

        if bm25_or:
            top_docs = await conn.fetch(
                """
                SELECT doc_id, count(*) AS hits
                FROM child_chunks
                WHERE tsv @@ to_tsquery('simple', $1)
                GROUP BY doc_id ORDER BY hits DESC LIMIT 6
                """,
                quoted,
            )
            typer.echo("BM25 命中最多的文档 :")
            for row in top_docs:
                typer.echo(f"  {row['hits']:>4} 片段  {row['doc_id'][:64]}")
    finally:
        await conn.close()

    embedder = build_embedder(get_settings())
    conn = await connect(get_settings().database_url)
    try:
        hits = await dense_search(conn, embedder, query, top_k=3)
    finally:
        await conn.close()

    typer.echo("稠密检索 top-3 :")
    for i, hit in enumerate(hits, 1):
        typer.echo(f"  #{i} {hit.dense_score:.4f}  {hit.doc_id}  [{hit.heading_path[:40]}]")

    if not bm25_or and hits:
        typer.echo(
            "\n⚠ BM25 零命中但稠密有结果：中文查询 vs 英文语料的跨语言问题，"
            "混合检索的 BM25 分支在此场景下等于空转。"
        )
    elif bm25_or and chinese_tokens and not matched_chinese and hits:
        typer.echo(
            "\n⚠ BM25 只靠查询里的英文词命中（中文词零贡献）："
            "纯中文提问时该分支会完全失效。"
        )


@cli.command()
def main(query: str = typer.Argument(...)) -> None:
    asyncio.run(_run(query))


if __name__ == "__main__":
    cli()
