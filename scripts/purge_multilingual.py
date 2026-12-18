"""清除「同一内容的多语言副本」，避免 BM25 / 向量召回到译本而非原文。

为什么必须清理：
语料以英文为主，而库里有 LightRAG 文档的 -zh 版、Node 最佳实践的 -chinese 版。
它们是英文原文的译本 —— 同一知识存在两条记录，会造成：
1. 中文查询的 BM25 只匹配得到译本，把真正的英文原文挤下去；
2. gold_span 标在英文原文上，召回译本会被判为"未命中"，制造假失败。

默认只预览（dry-run），加 --apply 才真正删除文件和数据库记录。
删除后可用 fetch_repo_docs.py 重新拉取，不是不可逆操作。
"""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path

import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW_ROOT  # noqa: E402

from domain_rag.core.db import connect  # noqa: E402
from domain_rag.core.settings import get_settings  # noqa: E402

# 文档级匹配：-zh / -zh-tw / -chinese 结尾，或本地化目录下的文件
DOC_PATTERNS = (
    re.compile(r"-zh(-tw|_tw)?(-|$)"),
    re.compile(r"-chinese($|-)"),
    re.compile(r"locales__(zh|zh_tw)__"),
)

# 文件级匹配：*-zh.md / *-zh-tw.md / *.chinese.md / *-chinese.md / locales/zh*
FILE_PATTERNS = (
    re.compile(r"[-.]zh(-tw)?\.mdx?$"),
    re.compile(r"[-.]chinese\.mdx?$"),
    re.compile(r"[\\/]locales[\\/]zh"),
)

cli = typer.Typer(add_completion=False, help="清除多语言重复语料")


def _is_target_doc(doc_id: str) -> bool:
    return any(p.search(doc_id) for p in DOC_PATTERNS)


def _is_target_file(path: Path) -> bool:
    text = str(path).replace("\\", "/")
    return any(p.search(text) for p in FILE_PATTERNS)


def _iter_raw_files() -> list[Path]:
    out: list[Path] = []
    for domain in ("ai", "se", "network"):
        root = RAW_ROOT / domain / "docs"
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".md", ".mdx"} and _is_target_file(path):
                out.append(path)
    return out


@cli.command()
def main(
    apply: bool = typer.Option(False, "--apply", help="真正删除（默认只预览）"),
) -> None:
    files = _iter_raw_files()

    async def _run() -> tuple[list[tuple[str, int]], int, int]:
        conn = await connect(get_settings().database_url)
        try:
            rows = await conn.fetch("SELECT doc_id, char_count FROM documents")
            targets = [(r["doc_id"], r["char_count"]) for r in rows if _is_target_doc(r["doc_id"])]
            if apply and targets:
                ids = [doc_id for doc_id, _ in targets]
                await conn.execute(
                    "DELETE FROM documents WHERE doc_id = ANY($1::text[])", ids
                )
            total_after = await conn.fetchval("SELECT count(*) FROM documents")
            return targets, len(rows), total_after
        finally:
            await conn.close()

    targets, total_before, total_after = asyncio.run(_run())

    typer.echo(f"匹配到的数据库记录：{len(targets)} 条")
    for doc_id, chars in targets[:12]:
        typer.echo(f"  {doc_id[:70]:<70}{chars:>8,} 字")
    if len(targets) > 12:
        typer.echo(f"  … 另有 {len(targets) - 12} 条")

    typer.echo(f"\n匹配到的原始文件：{len(files)} 个")
    for path in files[:10]:
        typer.echo(f"  {path.relative_to(RAW_ROOT.parents[1])}")
    if len(files) > 10:
        typer.echo(f"  … 另有 {len(files) - 10} 个")

    if not apply:
        typer.echo("\n[预览] 未做任何修改。确认无误后加 --apply 执行。")
        return

    for path in files:
        path.unlink(missing_ok=True)

    typer.echo(
        f"\n已删除：数据库 {len(targets)} 条记录、磁盘 {len(files)} 个文件。"
        f"文档总数 {total_before} → {total_after}"
    )


if __name__ == "__main__":
    cli()
