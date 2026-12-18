"""命令行工具：建库、探活、查看实验配置差异。

用法（在仓库根目录）：
    uv run python -m domain_rag.cli initdb
    uv run python -m domain_rag.cli healthz
    uv run python -m domain_rag.cli configs
"""

from __future__ import annotations

import asyncio

import typer

from domain_rag.core.config import load_all_configs
from domain_rag.core.db import apply_migrations, connect, create_pool, healthcheck
from domain_rag.core.settings import get_settings

cli = typer.Typer(add_completion=False, help="domain-rag 运维命令")


@cli.command()
def initdb() -> None:
    """执行 migrations/ 下所有未应用的 SQL，并回显表与索引。"""

    async def _run() -> None:
        settings = get_settings()
        conn = await connect(settings.database_url)
        try:
            applied = await apply_migrations(conn)
            info = await healthcheck(conn)
        finally:
            await conn.close()
        typer.echo(f"applied: {applied or '(already up to date)'}")
        typer.echo(f"tables : {', '.join(info['tables'])}")
        typer.echo(f"indexes: {', '.join(info['indexes'])}")
        typer.echo(f"pgvector installed: {info['pgvector_installed']}")

    asyncio.run(_run())


@cli.command()
def healthz() -> None:
    """打印数据库连通性与已建表。"""

    async def _run() -> None:
        settings = get_settings()
        conn = await connect(settings.database_url)
        try:
            info = await healthcheck(conn)
        finally:
            await conn.close()
        typer.echo(f"server: {info['server']}")
        typer.echo(f"pgvector: {info['pgvector_installed']}")
        typer.echo(f"tables: {', '.join(info['tables'])}")

    asyncio.run(_run())


@cli.command()
def configs() -> None:
    """列出 E0–E6 的指纹与相邻组变化块（自检单变量纪律）。"""
    all_cfg = load_all_configs()
    prev = None
    for name, cfg in all_cfg.items():
        changed = cfg.changed_blocks(prev) if prev else []
        typer.echo(f"{name:<22} fp={cfg.fingerprint()}  changed={changed or '-'}")
        prev = cfg


@cli.command()
def inspect(
    path: str = typer.Argument(..., help="待检查的文件路径"),
    domain: str = typer.Option("ai", help="ai | network | se"),
    source_type: str = typer.Option("markdown", help="markdown | rfc"),
    strategy: str = typer.Option("parent_child", help="fixed_512 | parent_child"),
) -> None:
    """不连数据库，直接看「解析 → 切分」的质量与 span 精确性。"""
    from pathlib import Path

    from domain_rag.core.types import Domain
    from domain_rag.ingestion.chunkers import FixedTokenChunker, HeadingParentChildChunker
    from domain_rag.ingestion.parsers import get_parser
    from domain_rag.ingestion.tokenizer import to_tokenized_text

    doc = get_parser(source_type).parse(Path(path), domain=Domain(domain))
    if strategy == "fixed_512":
        chunks = FixedTokenChunker(size=512, overlap=64).chunk(doc)
    else:
        chunks = HeadingParentChildChunker(parent_size=1024, child_size=256).chunk(doc)

    bad_spans = 0
    for chunk in chunks:
        try:
            chunk.validate_span(doc.raw_text)
        except ValueError:
            bad_spans += 1

    parents = {c.parent_id for c in chunks}
    tokens = [c.token_count for c in chunks]
    typer.echo(f"doc_id      : {doc.doc_id}")
    typer.echo(f"title       : {doc.title}")
    typer.echo(f"chars       : {doc.char_count}")
    typer.echo(f"status      : {doc.status}")
    typer.echo(f"strategy    : {strategy}")
    typer.echo(f"parents     : {len(parents)}")
    typer.echo(f"chunks      : {len(chunks)}")
    typer.echo(f"tokens/chunk: min={min(tokens)} max={max(tokens)} avg={sum(tokens)//len(tokens)}")
    typer.echo(f"span errors : {bad_spans}")
    typer.echo(f"first chunk : {chunks[0].content[:80]!r}")
    typer.echo(f"tokenized   : {to_tokenized_text(chunks[0].content)[:100]!r}")


@cli.command()
def ingest(
    paths: list[str] = typer.Argument(..., help="文件或目录路径，可多个"),
    domain: str = typer.Option("ai", help="ai | network | se"),
    source_type: str = typer.Option("markdown", help="markdown | rfc"),
    strategy: str = typer.Option("parent_child", help="fixed_512 | parent_child"),
    mock: bool = typer.Option(False, "--mock", help="用确定性假向量，不调用 API"),
) -> None:
    """解析 → 切分 → 向量化 → 入库（幂等）。"""
    from pathlib import Path

    from domain_rag.core.types import Domain
    from domain_rag.ingestion.chunkers import FixedTokenChunker, HeadingParentChildChunker
    from domain_rag.ingestion.indexer import ingest_document
    from domain_rag.ingestion.parsers import get_parser
    from domain_rag.providers.embedding import build_embedder

    async def _run() -> None:
        settings = get_settings()
        embedder = build_embedder(settings, use_mock=mock)
        conn = await connect(settings.database_url)
        files: list[Path] = []
        for raw in paths:
            p = Path(raw)
            if p.is_dir():
                pattern = "*.txt" if source_type == "rfc" else "*.md"
                files.extend(sorted(p.glob(pattern)))
            else:
                files.append(p)
        if not files:
            typer.echo("没有找到可入库的文件")
            raise typer.Exit(code=1)

        try:
            total_cost = 0.0
            total_children = 0
            for path in files:
                doc = get_parser(source_type).parse(path, domain=Domain(domain))
                if strategy == "fixed_512":
                    chunks = FixedTokenChunker(size=512, overlap=64).chunk(doc)
                else:
                    chunks = HeadingParentChildChunker(parent_size=1024, child_size=256).chunk(doc)
                stats = await ingest_document(conn, doc, chunks, embedder)
                total_cost += stats.cost_rmb
                total_children += stats.children
                status = "SKIP" if stats.skipped else "OK"
                typer.echo(
                    f"[{status}] {stats.doc_id:<32} parents={stats.parents:<3} "
                    f"children={stats.children:<4} tokens={stats.embed_tokens:<7} "
                    f"cost=¥{stats.cost_rmb:.6f} {stats.elapsed_s:.1f}s "
                    f"{stats.reason}"
                )
            typer.echo(f"合计：{len(files)} 篇 / {total_children} 个 chunk / ¥{total_cost:.6f}")
        finally:
            await conn.close()

    asyncio.run(_run())


@cli.command()
def dbstats() -> None:
    """按领域 / 切分策略统计语料规模（简历里那些数字的真实来源）。"""

    async def _run() -> None:
        settings = get_settings()
        conn = await connect(settings.database_url)
        try:
            rows = await conn.fetch(
                """
                SELECT d.domain,
                       c.chunk_strategy,
                       count(DISTINCT d.doc_id) AS docs,
                       count(c.chunk_id) AS chunks
                FROM documents d
                LEFT JOIN child_chunks c ON c.doc_id = d.doc_id
                GROUP BY 1, 2
                ORDER BY 1, 2
                """
            )
            totals = await conn.fetchrow(
                """
                SELECT count(*) AS docs, coalesce(sum(char_count), 0) AS chars
                FROM documents
                """
            )
        finally:
            await conn.close()

        typer.echo(f"{'domain':<10}{'strategy':<16}{'docs':>6}{'chunks':>9}")
        for row in rows:
            typer.echo(
                f"{row['domain']:<10}{str(row['chunk_strategy']):<16}"
                f"{row['docs']:>6}{row['chunks']:>9}"
            )
        typer.echo(
            f"合计：{totals['docs']} 篇 / {int(totals['chars']):,} 字"
        )

    asyncio.run(_run())


@cli.command()
def search(
    query: str = typer.Argument(..., help="检索问题"),
    top_k: int = typer.Option(5, help="返回条数"),
    domain: str = typer.Option("", help="留空则全库；ai | network | se"),
    strategy: str = typer.Option("parent_child"),
) -> None:
    """稠密检索冒烟：验证向量真的能召回相关内容。"""
    from domain_rag.core.types import Domain
    from domain_rag.providers.embedding import build_embedder
    from domain_rag.retrieval.pg_retriever import dense_search

    async def _run() -> None:
        settings = get_settings()
        embedder = build_embedder(settings)
        conn = await connect(settings.database_url)
        try:
            hits = await dense_search(
                conn,
                embedder,
                query,
                top_k=top_k,
                chunk_strategy=strategy,
                domain=Domain(domain) if domain else None,
            )
        finally:
            await conn.close()

        if not hits:
            typer.echo("没有召回任何 chunk（检查是否已入库、strategy 是否一致）")
            raise typer.Exit(code=1)
        for i, hit in enumerate(hits, 1):
            typer.echo(f"\n#{i}  score={hit.dense_score:.4f}  {hit.doc_id}  [{hit.heading_path}]")
            typer.echo(f"    {hit.content.strip()[:160].replace(chr(10), ' ')}")

    asyncio.run(_run())


@cli.command()
def ask(
    question: str = typer.Argument(..., help="问题"),
    config_name: str = typer.Option("e0_baseline", "--config", help="实验配置名"),
    offline: bool = typer.Option(False, "--offline", help="用离线复述器，不调用生成模型"),
) -> None:
    """端到端问答：检索 → 组装 → 生成 → 引用校验。"""
    from domain_rag.core.config import DEFAULT_CONFIG_DIR, load_config
    from domain_rag.pipeline import RagPipeline
    from domain_rag.providers.embedding import build_embedder
    from domain_rag.providers.llm import EchoChat, build_chat
    from domain_rag.retrieval.pg_retriever import PgDenseRetriever

    async def _run() -> None:
        settings = get_settings()
        cfg = load_config(DEFAULT_CONFIG_DIR / f"{config_name}.yaml")
        embedder = build_embedder(settings)
        chat = EchoChat() if offline else build_chat(settings)
        pool = await create_pool(
            settings.database_url, statement_cache_size=0 if settings.is_neon_like else 100
        )
        try:
            retrieve = PgDenseRetriever(pool, embedder, chunk_strategy=cfg.corpus.chunk_strategy)
            pipeline = RagPipeline(cfg, retrieve=retrieve, chat=chat)
            resp = await pipeline.answer(question)
        finally:
            await pool.close()

        typer.echo(f"status : {resp.status}")
        typer.echo(f"answer : {resp.answer}")
        if resp.error:
            typer.echo(f"error  : {resp.error}")
        for c in resp.citations:
            typer.echo(f"  ↳ [{c.doc_id}] {c.heading_path or '-'} | {c.quote[:60]}")
        typer.echo(f"latency: {resp.latency_ms}")
        typer.echo(f"tokens : {resp.token_usage}  cost=¥{resp.cost_rmb:.6f}")

    asyncio.run(_run())


if __name__ == "__main__":
    cli()
