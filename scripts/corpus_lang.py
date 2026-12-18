"""统计语料的语言构成：哪些文档是英文、哪些含中文、中文占比多少。

为什么必须量化：评测问题若用中文，而语料几乎全英文，
则 BM25 侧基本失效（词不匹配），E2 混合检索的结论会被语言差异污染，
不再是纯粹的「检索策略」对比。这类混淆变量必须在跑实验前就知道。

用法：
    uv run python scripts/corpus_lang.py
    uv run python scripts/corpus_lang.py --top 20
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_ROOT, write_json  # noqa: E402

from domain_rag.core.db import connect  # noqa: E402
from domain_rag.core.settings import get_settings  # noqa: E402

# 用字面量中日韩区间构造正则，避免依赖 \\u 转义（PostgreSQL 正则不认）
CJK_CLASS = "[一-鿿]"  # U+4E00 – U+9FFF

cli = typer.Typer(add_completion=False, help="统计语料语言构成")


@cli.command()
def main(top: int = typer.Option(15, help="列出中文占比最高的多少篇")) -> None:
    async def _run() -> None:
        conn = await connect(get_settings().database_url)
        try:
            rows = await conn.fetch(
                f"""
                SELECT doc_id, domain, title, char_count,
                       regexp_count(raw_text, '{CJK_CLASS}') AS cjk
                FROM documents
                """
            )
        finally:
            await conn.close()

        by_domain: dict[str, dict[str, float]] = {}
        for row in rows:
            total = max(row["char_count"], 1)
            ratio = row["cjk"] / total
            bucket = by_domain.setdefault(
                row["domain"], {"docs": 0, "chars": 0, "cjk": 0, "zh_docs": 0, "mixed_docs": 0}
            )
            bucket["docs"] += 1
            bucket["chars"] += total
            bucket["cjk"] += row["cjk"]
            if ratio >= 0.15:
                bucket["zh_docs"] += 1
            elif ratio >= 0.02:
                bucket["mixed_docs"] += 1

        typer.echo(f"{'domain':<10}{'docs':>6}{'chars':>12}{'中文占比':>10}{'中文文档':>10}{'含中文':>8}")
        for domain, b in sorted(by_domain.items()):
            ratio = b["cjk"] / max(b["chars"], 1) * 100
            typer.echo(
                f"{domain:<10}{int(b['docs']):>6}{int(b['chars']):>12,}"
                f"{ratio:>9.2f}%{int(b['zh_docs']):>10}{int(b['mixed_docs']):>8}"
            )
        total_chars = sum(b["chars"] for b in by_domain.values())
        total_cjk = sum(b["cjk"] for b in by_domain.values())
        typer.echo(
            f"{'TOTAL':<10}{len(rows):>6}{total_chars:>12,}"
            f"{total_cjk / max(total_chars, 1) * 100:>9.2f}%"
        )

        ranked = sorted(rows, key=lambda r: r["cjk"] / max(r["char_count"], 1), reverse=True)
        typer.echo(f"\n中文占比最高的 {top} 篇（占比 ≥15% 视为中文文档）：")
        for row in ranked[:top]:
            ratio = row["cjk"] / max(row["char_count"], 1) * 100
            if ratio < 2:
                break
            typer.echo(
                f"  {ratio:>6.1f}%  {row['domain']:<8}{row['doc_id'][:58]:<58}"
                f"{int(row['char_count']):>8,} 字"
            )

        write_json(
            EVAL_ROOT / "corpus_language.json",
            {
                "by_domain": {
                    k: {
                        "docs": int(v["docs"]),
                        "chars": int(v["chars"]),
                        "cjk_ratio": round(v["cjk"] / max(v["chars"], 1), 4),
                        "chinese_docs": int(v["zh_docs"]),
                        "mixed_docs": int(v["mixed_docs"]),
                    }
                    for k, v in by_domain.items()
                },
                "total_cjk_ratio": round(total_cjk / max(total_chars, 1), 4),
            },
        )
        typer.echo(f"\n清单：{EVAL_ROOT / 'corpus_language.json'}")

    asyncio.run(_run())


if __name__ == "__main__":
    cli()
