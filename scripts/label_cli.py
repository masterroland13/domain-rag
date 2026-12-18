"""评测集标注命令行（与网页版共用同一套定位逻辑）。

日常标 200 条建议用网页：`uv run uvicorn domain_rag.api.app:app --port 8000` → /label
命令行适合脚本化：批量导入、CI 校验、检查单条。

用法：
    uv run python scripts/label_cli.py list
    uv run python scripts/label_cli.py show Q-HOM-AGENT-network
    uv run python scripts/label_cli.py set QID --doc DOC --clip
    uv run python scripts/label_cli.py verify
    uv run python scripts/label_cli.py stats
"""

from __future__ import annotations

import sys
from pathlib import Path

import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import write_json  # noqa: E402

from domain_rag.core.db import connect  # noqa: E402
from domain_rag.core.settings import get_settings  # noqa: E402
from domain_rag.core.types import EvalItem  # noqa: E402
from domain_rag.eval.labeling import (  # noqa: E402
    CATEGORY_LABELS,
    EVAL_DIR,
    SpanNotFound,
    build_item,
    find_span,
    load_candidates,
    load_eval_set,
    normalize,
    pending_candidates,
    quota_progress,
    upsert_item,
)

cli = typer.Typer(add_completion=False, help="评测集标注工具")


def _read_clipboard() -> str:
    """读 Windows 剪贴板。避免长引文经 PowerShell 传参时被吃掉内嵌双引号。"""
    import ctypes
    from ctypes import wintypes

    CF_UNICODETEXT = 13
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    user32.GetClipboardData.restype = wintypes.HANDLE
    user32.CloseClipboard.restype = wintypes.BOOL
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]

    if not user32.OpenClipboard(None):
        raise RuntimeError("无法打开剪贴板（可能被其他程序占用，稍后重试）")
    try:
        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            raise RuntimeError("剪贴板里没有文本")
        pointer = kernel32.GlobalLock(handle)
        if not pointer:
            raise RuntimeError("无法读取剪贴板内容")
        try:
            return ctypes.wstring_at(pointer)
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


async def _fetch_doc(doc_id: str) -> tuple[str, str]:
    conn = await connect(get_settings().database_url)
    try:
        row = await conn.fetchrow(
            "SELECT title, raw_text FROM documents WHERE doc_id = $1", doc_id
        )
    finally:
        await conn.close()
    if row is None:
        raise SystemExit(f"文档不存在：{doc_id}")
    return row["title"], row["raw_text"]


@cli.command()
def list(
    category: str = typer.Option("", help="只看某类：homonym | multi_hop | version_conflict"),
    limit: int = typer.Option(20),
) -> None:
    """列出还没标注的候选问题。"""
    todo = pending_candidates()
    if category:
        todo = [row for row in todo if row["category"] == category]
    typer.echo(f"待标注 {len(todo)} 条（已标注 {len(load_eval_set())} 条）\n")
    for row in todo[:limit]:
        label = CATEGORY_LABELS.get(row["category"], row["category"])
        typer.echo(f"[{label}] {row['qid']}")
        typer.echo(f"    {row['question']}")
    if len(todo) > limit:
        typer.echo(f"... 另有 {len(todo) - limit} 条")


@cli.command()
def show(qid: str = typer.Argument(...), context: int = typer.Option(700)) -> None:
    """展示一条候选问题及其建议文档的原文开头。"""
    candidates = {row["qid"]: row for row in load_candidates()}
    if qid not in candidates:
        raise SystemExit(f"没有这个候选：{qid}")
    row = candidates[qid]

    typer.echo(f"qid      : {row['qid']}")
    typer.echo(f"类别     : {row['category']}")
    typer.echo(f"问题     : {row['question']}")
    if row.get("sense"):
        typer.echo(f"正确语义 : {row['sense']}")
    docs = row.get("gold_doc_candidates") or []
    typer.echo(f"建议文档 : {', '.join(docs) if docs else '(无)'}\n")

    import asyncio

    async def _run() -> None:
        conn = await connect(get_settings().database_url)
        try:
            for doc_id in docs[:3]:
                rec = await conn.fetchrow(
                    "SELECT title, left(raw_text, $2) AS head, char_count "
                    "FROM documents WHERE doc_id = $1",
                    doc_id,
                    context,
                )
                if rec is None:
                    typer.echo(f"--- {doc_id}: 不存在 ---")
                    continue
                typer.echo(f"--- {doc_id} | {rec['title']} | {rec['char_count']} 字 ---")
                typer.echo(rec["head"].strip())
                typer.echo("")
        finally:
            await conn.close()

    asyncio.run(_run())
    typer.echo("提示：更方便的方式是跑 uv run uvicorn domain_rag.api.app:app --port 8000，打开 /label")


@cli.command()
def set(  # noqa: A001
    qid: str = typer.Argument(...),
    doc: str = typer.Option("", help="证据所在文档 id"),
    quote: str = typer.Option("", help="引文（短句用这个）"),
    quote_file: str = typer.Option("", "--quote-file", help="引文写在文件里（长句/含引号）"),
    clip: bool = typer.Option(False, "--clip", help="从剪贴板读取引文"),
    answer: str = typer.Option("", help="标准答案"),
    domain: str = typer.Option("", help="ai | network | se"),
    phrases: str = typer.Option("", help="关键短语，逗号分隔"),
    unanswerable: bool = typer.Option(False, "--unanswerable", help="标记为应拒答题"),
) -> None:
    """把引文定位成坐标并写入评测集（同一 qid 重复执行即覆盖）。"""
    candidates = {row["qid"]: row for row in load_candidates()}
    base = candidates.get(qid, {})

    if unanswerable:
        item = EvalItem(
            qid=qid,
            category="unanswerable",
            question=base.get("question") or answer or "（缺少问题文本）",
            answerable=False,
            gold_evidences=[],
            notes="库内无依据，期望返回 NO_EVIDENCE",
        )
    else:
        if not doc:
            typer.echo("缺少 --doc")
            raise typer.Exit(code=1)
        source = quote
        if clip:
            try:
                source = _read_clipboard()
            except RuntimeError as exc:
                typer.echo(f"读剪贴板失败：{exc}")
                raise typer.Exit(code=1) from exc
        elif quote_file:
            source = Path(quote_file).read_text(encoding="utf-8")
        if not source.strip():
            typer.echo("缺少引文：用 --quote / --quote-file / --clip")
            raise typer.Exit(code=1)

        import asyncio

        title, raw = asyncio.run(_fetch_doc(doc))
        try:
            item = build_item(
                qid=qid,
                doc_id=doc,
                raw_text=raw,
                quote=source,
                answer=answer or base.get("sense", ""),
                domain=domain,
                phrases=[p.strip() for p in phrases.split(",") if p.strip()],
                category=base.get("category", "single_hop"),
                question=base.get("question", ""),
                question_en=base.get("question_en", ""),
                notes=f"标注自 {title}",
            )
        except SpanNotFound as exc:
            typer.echo(f"定位失败：{exc}")
            raise typer.Exit(code=1) from exc

    total = upsert_item(item)
    typer.echo(f"已写入 {item.qid}")
    if item.gold_evidences:
        ev = item.gold_evidences[0]
        typer.echo(
            f"  坐标 : {ev.doc_id}[{ev.span_start}:{ev.span_end}] ({ev.span_end - ev.span_start} 字)"
        )
        typer.echo(f"  原文 : {ev.quote.strip()[:100]}")
    typer.echo(f"  当前评测集共 {total} 条")


@cli.command()
def verify() -> None:
    """全量校验：坐标必须落在原文范围内，引文必须能对上原文。"""
    import asyncio

    async def _run() -> int:
        conn = await connect(get_settings().database_url)
        try:
            cache: dict[str, str] = {}
            bad = 0
            rows = load_eval_set()
            for row in rows:
                item = EvalItem(**row)
                for ev in item.gold_evidences:
                    if ev.doc_id not in cache:
                        rec = await conn.fetchrow(
                            "SELECT raw_text FROM documents WHERE doc_id = $1", ev.doc_id
                        )
                        if rec is None:
                            typer.echo(f"FAIL {item.qid}: 文档不存在 {ev.doc_id}")
                            bad += 1
                            continue
                        cache[ev.doc_id] = rec["raw_text"]
                    raw = cache[ev.doc_id]
                    if not (0 <= ev.span_start < ev.span_end <= len(raw)):
                        typer.echo(f"FAIL {item.qid}: 坐标越界 {ev.span_start}:{ev.span_end}")
                        bad += 1
                        continue
                    if ev.quote and normalize(raw[ev.span_start : ev.span_end]) != normalize(
                        ev.quote
                    ):
                        typer.echo(f"FAIL {item.qid}: 坐标处原文与引文不一致")
                        bad += 1
            typer.echo(f"\n校验完成：{len(rows)} 条，问题 {bad} 处")
            return bad
        finally:
            await conn.close()

    bad = asyncio.run(_run())
    raise typer.Exit(code=1 if bad else 0)


@cli.command()
def repair(
    dry_run: bool = typer.Option(False, "--dry-run", help="只报告，不写回"),
) -> None:
    """文本变更后重新定位所有证据坐标。

    典型场景：清洗了语料里的组件标签、或更换了文档版本，
    原文长度变了 → 已标注的 span 全部错位。
    因为每条证据都存了原文引文（quote），可以自动重新定位，
    定位不到的才需要人工复核。
    """
    import asyncio

    from domain_rag.eval.labeling import write_jsonl

    async def _run() -> None:
        rows = load_eval_set()
        if not rows:
            typer.echo("评测集为空")
            return

        conn = await connect(get_settings().database_url)
        try:
            fixed = 0
            missing = 0
            for row in rows:
                changed = False
                for ev in row.get("gold_evidences", []):
                    rec = await conn.fetchrow(
                        "SELECT raw_text FROM documents WHERE doc_id = $1", ev["doc_id"]
                    )
                    if rec is None:
                        typer.echo(f"MISS {row['qid']}: 文档已不存在 {ev['doc_id']}")
                        missing += 1
                        continue
                    raw = rec["raw_text"]
                    old_slice = raw[ev["span_start"] : ev["span_end"]]
                    if ev.get("quote") and normalize(old_slice) == normalize(ev["quote"]):
                        continue  # 坐标仍然正确
                    try:
                        start, end = find_span(raw, ev["quote"], hint_start=ev["span_start"])
                    except SpanNotFound:
                        typer.echo(f"MISS {row['qid']}: 引文在新文本中找不到，需人工重标")
                        missing += 1
                        continue
                    typer.echo(
                        f"FIX  {row['qid']}: [{ev['span_start']}:{ev['span_end']}] → "
                        f"[{start}:{end}]"
                    )
                    ev["span_start"], ev["span_end"] = start, end
                    ev["quote"] = raw[start:end]
                    changed = True
                if changed:
                    fixed += 1
            typer.echo(f"\n需要修复 {fixed} 条，无法定位 {missing} 条")
            if not dry_run and fixed:
                write_jsonl(EVAL_DIR / "eval_set.jsonl", rows)
                typer.echo("已写回 eval_set.jsonl")
            elif dry_run:
                typer.echo("[dry-run] 未写回")
        finally:
            await conn.close()

    asyncio.run(_run())


@cli.command()
def stats() -> None:
    """显示评测集分布与配额差距。"""
    rows = load_eval_set()
    progress = quota_progress(rows)
    typer.echo(f"{'category':<20}{'current':>8}{'target':>8}{'gap':>8}")
    for name, info in progress.items():
        typer.echo(
            f"{name:<20}{info['current']:>8}{info['target']:>8}"
            f"{info['target'] - info['current']:>8}"
        )
    total = sum(info["current"] for info in progress.values())
    target = sum(info["target"] for info in progress.values())
    typer.echo(f"{'TOTAL':<20}{total:>8}{target:>8}{target - total:>8}")
    write_json(EVAL_DIR / "eval_stats.json", {"progress": progress, "total": total})


if __name__ == "__main__":
    cli()
