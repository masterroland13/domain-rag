"""一次性维护脚本：删除演示文档、给已标注条目补齐英文题面。

背景：
- `langchain-rag-demo` 是我为验证链路写的示例文档，不属于真实语料；
- 语料改为英文主实验后，已有评测项需要补 `question_en`，
  否则 runner 会退回中文题面，BM25 分支又失效。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_ROOT  # noqa: E402

from domain_rag.core.db import connect  # noqa: E402
from domain_rag.core.settings import get_settings  # noqa: E402
from domain_rag.eval.labeling import load_candidates, read_jsonl, write_jsonl  # noqa: E402

DEMO_DOCS = ("langchain-rag-demo",)

cli = typer.Typer(add_completion=False, help="一次性维护脚本")


def _sync_questions() -> int:
    """用候选里的英文题面回填 eval_set。"""
    candidates = {row["qid"]: row for row in load_candidates()}
    path = EVAL_ROOT / "eval_set.jsonl"
    rows = read_jsonl(path)
    updated = 0
    for row in rows:
        cand = candidates.get(row["qid"], {})
        if not row.get("question_en") and cand.get("question_en"):
            row["question_en"] = cand["question_en"]
            updated += 1
    if updated:
        write_jsonl(path, rows)
    return updated


@cli.command()
def main(
    drop_demo: bool = typer.Option(False, "--drop-demo", help="删除示例文档"),
) -> None:
    if drop_demo:

        async def _run() -> int:
            conn = await connect(get_settings().database_url)
            try:
                deleted = await conn.fetchval(
                    "WITH d AS (DELETE FROM documents WHERE doc_id = ANY($1::text[]) RETURNING 1) "
                    "SELECT count(*) FROM d",
                    list(DEMO_DOCS),
                )
                total = await conn.fetchval("SELECT count(*) FROM documents")
            finally:
                await conn.close()
            typer.echo(f"删除示例文档 {deleted} 篇，当前总数 {total}")
            return total

        asyncio.run(_run())

    updated = _sync_questions()
    typer.echo(f"回填英文题面：{updated} 条")


if __name__ == "__main__":
    cli()
