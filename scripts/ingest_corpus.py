"""把 data/raw 下的全部语料按领域入库，并产出真实语料清单。

约定目录 → 解析器：
    data/raw/ai/docs/**            → ai,      markdown
    data/raw/se/docs/**            → se,      markdown
    data/raw/network/docs/**       → network, markdown
    data/raw/network/rfc/*.txt     → network, rfc

doc_id 由「来源目录 + 相对路径」生成，保证跨仓库同名文件不会互相覆盖
（两个仓库都有 `first-steps.md` 是常态，用文件名当 id 会静默丢数据）。

用法：
    uv run python scripts/ingest_corpus.py --dry-run          # 只统计，不花钱
    uv run python scripts/ingest_corpus.py --max-cost 20     # 真入库，带预算闸门
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_ROOT, RAW_ROOT, write_json  # noqa: E402

from domain_rag.core.cost import load_pricing  # noqa: E402
from domain_rag.core.db import connect  # noqa: E402
from domain_rag.core.settings import get_settings  # noqa: E402
from domain_rag.core.types import Chunk, Domain, ParsedDocument  # noqa: E402
from domain_rag.ingestion.chunkers import (  # noqa: E402
    FixedTokenChunker,
    HeadingParentChildChunker,
    estimate_tokens,
)
from domain_rag.ingestion.indexer import embed_text, ingest_batch  # noqa: E402
from domain_rag.ingestion.parsers import MarkdownParser, RfcTextParser, slugify  # noqa: E402
from domain_rag.providers.embedding import build_embedder  # noqa: E402

DOMAINS = {"ai": Domain.AI, "se": Domain.SE, "network": Domain.NETWORK}


def discover(domain_filter: str, *, limit: int = 0) -> list[tuple[Path, Domain, str]]:
    """返回 [(文件路径, 领域, source_type)]。"""
    found: list[tuple[Path, Domain, str]] = []
    for domain_name, domain in DOMAINS.items():
        if domain_filter and domain_name != domain_filter:
            continue
        docs_root = RAW_ROOT / domain_name / "docs"
        if docs_root.exists():
            for path in sorted(docs_root.rglob("*")):
                if path.is_file() and path.suffix.lower() in {".md", ".mdx"}:
                    found.append((path, domain, "markdown"))
        if domain_name == "network":
            rfc_root = RAW_ROOT / "network" / "rfc"
            if rfc_root.exists():
                for path in sorted(rfc_root.glob("rfc*.txt")):
                    found.append((path, domain, "rfc"))
    if limit > 0:
        found = found[:limit]
    return found


def make_doc_id(path: Path, domain: str) -> str:
    """`ai/docs/fastapi-docs/tutorial/first-steps.md` → `fastapi-docs__tutorial__first-steps`。"""
    root = RAW_ROOT / domain / "docs"
    try:
        rel = path.relative_to(root)
    except ValueError:
        return slugify(path.stem)
    parts = [*rel.parts[:-1], Path(rel.parts[-1]).stem]
    return "__".join(slugify(p) for p in parts)


def build_chunker(strategy: str):
    if strategy == "fixed_512":
        return FixedTokenChunker(size=512, overlap=64)
    return HeadingParentChildChunker(parent_size=1024, child_size=256, child_overlap=32)


cli = typer.Typer(add_completion=False, help="按领域批量入库语料")


@cli.command()
def main(
    strategy: str = typer.Option("parent_child", help="parent_child | fixed_512"),
    domain: str = typer.Option("", help="只入库某个领域：ai | se | network"),
    limit: int = typer.Option(0, help="最多处理多少篇（调试用）"),
    max_cost: float = typer.Option(20.0, help="向量化费用上限（人民币），超限即中止"),
    dry_run: bool = typer.Option(False, "--dry-run", help="只解析切分并统计，不调 API 不写库"),
    manifest: bool = typer.Option(True, help="是否写 data/eval/corpus_manifest.json"),
) -> None:
    files = discover(domain, limit=limit)
    if not files:
        typer.echo("没有发现语料。先运行 fetch_rfc.py / fetch_docs.py / fetch_repo_docs.py")
        raise typer.Exit(code=1)

    typer.echo(f"发现 {len(files)} 个文件，策略 {strategy}，开始解析切分…")
    started = time.perf_counter()
    chunker = build_chunker(strategy)
    md_parser, rfc_parser = MarkdownParser(), RfcTextParser()

    items: list[tuple[ParsedDocument, list[Chunk]]] = []
    failures: list[tuple[str, str]] = []
    per_domain: dict[str, dict[str, int]] = {}

    for i, (path, domain_enum, source_type) in enumerate(files, 1):
        try:
            if source_type == "rfc":
                doc = rfc_parser.parse(path, domain=domain_enum, doc_id=path.stem)
            else:
                doc = md_parser.parse(
                    path, domain=domain_enum, doc_id=make_doc_id(path, domain_enum.value)
                )
            chunks = chunker.chunk(doc)
            for chunk in chunks:
                chunk.validate_span(doc.raw_text)
        except Exception as exc:
            failures.append((str(path.relative_to(RAW_ROOT)), f"{type(exc).__name__}: {exc}"))
            continue

        items.append((doc, chunks))
        bucket = per_domain.setdefault(
            domain_enum.value, {"docs": 0, "chars": 0, "parents": 0, "children": 0}
        )
        bucket["docs"] += 1
        bucket["chars"] += doc.char_count
        bucket["parents"] += len({c.parent_id for c in chunks})
        bucket["children"] += len(chunks)
        if i % 100 == 0:
            typer.echo(f"  … 已解析 {i}/{len(files)}")

    all_chunks = [c for _, chunks in items for c in chunks]
    est_tokens = sum(estimate_tokens(embed_text(c)) for c in all_chunks)
    pricing = load_pricing()
    try:
        est_cost = pricing.embedding_cost(get_settings().embedding_model, est_tokens)
    except KeyError:
        est_cost = est_tokens / 1_000_000 * 0.5

    parse_s = round(time.perf_counter() - started, 1)
    typer.echo(f"\n解析完成 {len(items)} 篇（失败 {len(failures)}），耗时 {parse_s}s")
    for name, b in sorted(per_domain.items()):
        typer.echo(
            f"  {name:<8} {b['docs']:>4} 篇  {b['chars']:>10,} 字  "
            f"{b['parents']:>6} 父块  {b['children']:>7} 子块"
        )
    typer.echo(f"  合计片段 {len(all_chunks):,} 个，预估 {est_tokens:,} tokens，约 ¥{est_cost:.3f}")
    if failures:
        for name, err in failures[:5]:
            typer.echo(f"  FAIL {name}: {err}")
        if len(failures) > 5:
            typer.echo(f"  … 另有 {len(failures) - 5} 个失败")

    if dry_run:
        typer.echo("\n--dry-run：未调用 API，未写库")
        if manifest:
            write_json(
                EVAL_ROOT / "corpus_manifest_dryrun.json",
                {
                    "strategy": strategy,
                    "dry_run": True,
                    "domains": per_domain,
                    "chunks": len(all_chunks),
                    "est_tokens": est_tokens,
                    "est_cost_rmb": est_cost,
                    "failures": failures[:50],
                },
            )
        return

    if est_cost > max_cost:
        typer.echo(f"\n中止：预估 ¥{est_cost:.3f} 超过上限 ¥{max_cost:.2f}")
        raise typer.Exit(code=1)

    async def _run() -> None:
        settings = get_settings()
        embedder = build_embedder(settings)
        conn = await connect(settings.database_url)
        counter = {"done": 0}

        async def reconnect() -> object:
            typer.echo("  ! 数据库连接已断开，正在重连…")
            return await connect(settings.database_url)

        def progress(stats) -> None:
            counter["done"] += 1
            if counter["done"] % 50 == 0:
                typer.echo(f"  … 已入库 {counter['done']}/{len(items)}")

        try:
            results = await ingest_batch(
                conn,
                items,
                embedder,
                pricing=pricing,
                cost_budget_rmb=max_cost,
                progress=progress,
                reconnect=reconnect,
            )
        finally:
            try:
                await conn.close()
            except Exception:
                pass

        written = [r for r in results if not r.skipped]
        skipped = [r for r in results if r.skipped]
        cost = sum(r.cost_rmb for r in written)
        typer.echo(f"\n入库完成：{len(written)} 篇写入，{len(skipped)} 篇跳过，费用 ¥{cost:.4f}")
        reason_count: dict[str, int] = {}
        for r in skipped:
            key = r.reason.split("：")[0][:30]
            reason_count[key] = reason_count.get(key, 0) + 1
        for reason, count in sorted(reason_count.items(), key=lambda kv: -kv[1]):
            typer.echo(f"  跳过原因 {reason}: {count}")

        if manifest:
            write_json(
                EVAL_ROOT / "corpus_manifest.json",
                {
                    "strategy": strategy,
                    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "domains": per_domain,
                    "docs": len(written),
                    "skipped": len(skipped),
                    "chunks": len(all_chunks),
                    "chars": sum(b["chars"] for b in per_domain.values()),
                    "est_tokens": est_tokens,
                    "cost_rmb": round(cost, 4),
                    "parse_seconds": parse_s,
                    "failures": failures[:50],
                },
            )
            typer.echo(f"清单：{EVAL_ROOT / 'corpus_manifest.json'}")

    import asyncio

    asyncio.run(_run())


if __name__ == "__main__":
    cli()
