"""从数据库导出真实语料清单——简历上写的每个规模数字都以这里为准。

不统计"下载了多少文件"，只统计"真正进了库、能被检索到"的文档与切片，
避免把重复内容或多语言副本算成规模。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_ROOT, write_json  # noqa: E402

from domain_rag.core.db import connect  # noqa: E402
from domain_rag.core.settings import get_settings  # noqa: E402

cli = typer.Typer(add_completion=False, help="导出真实语料规模清单")


@cli.command()
def main() -> None:
    import asyncio

    async def _run() -> None:
        settings = get_settings()
        conn = await connect(settings.database_url)
        try:
            rows = await conn.fetch(
                """
                SELECT d.domain,
                       d.status,
                       count(DISTINCT d.doc_id) AS docs,
                       coalesce(sum(DISTINCT d.char_count), 0) AS chars
                FROM documents d
                GROUP BY 1, 2
                ORDER BY 1, 2
                """
            )
            totals = await conn.fetchrow(
                """
                SELECT count(*) AS docs, coalesce(sum(char_count), 0) AS chars,
                       count(*) FILTER (WHERE status = 'deprecated') AS deprecated
                FROM documents
                """
            )
            chunk_rows = await conn.fetch(
                """
                SELECT chunk_strategy,
                       count(*) AS chunks,
                       count(DISTINCT doc_id) AS docs,
                       count(DISTINCT parent_id) AS parents
                FROM child_chunks
                GROUP BY 1 ORDER BY 1
                """
            )
            source_rows = await conn.fetch(
                """
                SELECT source_type, count(*) AS docs FROM documents
                GROUP BY 1 ORDER BY 2 DESC
                """
            )
        finally:
            await conn.close()

        typer.echo(f"{'domain':<10}{'status':<12}{'docs':>6}{'chars':>12}")
        for row in rows:
            typer.echo(
                f"{row['domain']:<10}{row['status']:<12}{row['docs']:>6}{int(row['chars']):>12,}"
            )
        typer.echo(f"{'TOTAL':<10}{'':<12}{totals['docs']:>6}{int(totals['chars']):>12,}")

        typer.echo("\n" + f"{'strategy':<16}{'docs':>6}{'parents':>9}{'chunks':>9}")
        for row in chunk_rows:
            typer.echo(
                f"{row['chunk_strategy']:<16}{row['docs']:>6}{row['parents']:>9}{row['chunks']:>9}"
            )

        typer.echo("\n按来源类型：")
        for row in source_rows:
            typer.echo(f"  {row['source_type']:<14} {row['docs']:>4} 篇")

        write_json(
            EVAL_ROOT / "corpus_manifest.json",
            {
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "source": "database (documents + child_chunks)",
                "totals": {
                    "docs": totals["docs"],
                    "chars": int(totals["chars"]),
                    "deprecated_docs": totals["deprecated"],
                },
                "by_domain_status": [
                    {
                        "domain": row["domain"],
                        "status": row["status"],
                        "docs": row["docs"],
                        "chars": int(row["chars"]),
                    }
                    for row in rows
                ],
                "by_strategy": [
                    {
                        "strategy": row["chunk_strategy"],
                        "docs": row["docs"],
                        "parents": row["parents"],
                        "chunks": row["chunks"],
                    }
                    for row in chunk_rows
                ],
                "by_source_type": [
                    {"source_type": row["source_type"], "docs": row["docs"]} for row in source_rows
                ],
            },
        )
        typer.echo(f"\n清单：{EVAL_ROOT / 'corpus_manifest.json'}")

    asyncio.run(_run())


if __name__ == "__main__":
    cli()
