"""数据库连接与迁移执行。

三个真实踩过的坑，都在这里兜住：
1. pgvector 必须为每个连接注册 vector 类型，但**首次建库时 extension 还不存在**，
   注册会抛 `unknown type: public.vector` —— 因此注册必须容错，建表后再注册一次。
2. Neon / Supabase 走 pgbouncer 池化连接，必须关闭 asyncpg 语句缓存。
3. Neon 连接串常带 `channel_binding=require`，asyncpg 不认这个参数（会被当服务器设置下发），需剔除。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import asyncpg
from pgvector.asyncpg import register_vector

MIGRATIONS_DIR = Path(__file__).resolve().parents[3] / "migrations"

# asyncpg 不认识的 DSN 参数会被当成服务器设置下发，导致 "unrecognized configuration parameter"。
# URL 里常见的 channel_binding 就属于这类，ssl 由 sslmode 决定，因此直接剔除。
_UNSUPPORTED_DSN_PARAMS = {"channel_binding"}


def sanitize_dsn(dsn: str) -> str:
    if dsn.startswith("postgres://"):
        dsn = "postgresql://" + dsn[len("postgres://") :]
    base, sep, query = dsn.partition("?")
    if not sep:
        return dsn
    kept = [
        part
        for part in query.split("&")
        if part and part.split("=", 1)[0] not in _UNSUPPORTED_DSN_PARAMS
    ]
    return f"{base}?{'&'.join(kept)}" if kept else base


async def register_vector_if_available(conn: asyncpg.Connection) -> bool:
    try:
        await register_vector(conn)
        return True
    except Exception:
        return False


async def _init_connection(conn: asyncpg.Connection) -> None:
    await register_vector_if_available(conn)


async def connect(dsn: str) -> asyncpg.Connection:
    """单连接（迁移与 CI 用）。池化连接必须关掉语句缓存。"""
    conn = await asyncpg.connect(sanitize_dsn(dsn), statement_cache_size=0)
    await register_vector_if_available(conn)
    return conn


async def create_pool(
    dsn: str,
    *,
    min_size: int = 1,
    max_size: int = 10,
    statement_cache_size: int = 100,
) -> asyncpg.Pool:
    return await asyncpg.create_pool(
        dsn=sanitize_dsn(dsn),
        min_size=min_size,
        max_size=max_size,
        init=_init_connection,
        statement_cache_size=statement_cache_size,
    )


async def _run_migrations(conn: asyncpg.Connection, migrations_dir: Path) -> list[str]:
    applied: list[str] = []
    await conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            filename   TEXT PRIMARY KEY,
            applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    done = {r["filename"] for r in await conn.fetch("SELECT filename FROM schema_migrations")}
    for path in sorted(migrations_dir.glob("*.sql")):
        if path.name in done:
            continue
        async with conn.transaction():
            await conn.execute(path.read_text(encoding="utf-8"))
            await conn.execute("INSERT INTO schema_migrations (filename) VALUES ($1)", path.name)
        applied.append(path.name)

    # extension 建好之后，当前连接需要重新注册 vector 类型
    await register_vector_if_available(conn)
    return applied


async def apply_migrations(
    target: asyncpg.Connection | asyncpg.Pool,
    migrations_dir: Path = MIGRATIONS_DIR,
) -> list[str]:
    if isinstance(target, asyncpg.Pool):
        async with target.acquire() as conn:
            return await _run_migrations(conn, migrations_dir)
    return await _run_migrations(target, migrations_dir)


async def healthcheck(target: asyncpg.Connection | asyncpg.Pool) -> dict[str, Any]:
    async def _probe(conn: asyncpg.Connection) -> dict[str, Any]:
        version = await conn.fetchval("SELECT version()")
        tables = await conn.fetch(
            """
            SELECT table_name FROM information_schema.tables
            WHERE table_schema = 'public' ORDER BY table_name
            """
        )
        has_vector = await conn.fetchval(
            "SELECT count(*) FROM pg_extension WHERE extname = 'vector'"
        )
        indexes = await conn.fetch(
            """
            SELECT indexname FROM pg_indexes
            WHERE schemaname = 'public' AND indexname LIKE 'idx_%'
            ORDER BY indexname
            """
        )
        return {
            "server": str(version).split(" on ")[0],
            "pgvector_installed": bool(has_vector),
            "tables": [r["table_name"] for r in tables if r["table_name"] != "schema_migrations"],
            "indexes": [r["indexname"] for r in indexes],
        }

    if isinstance(target, asyncpg.Pool):
        async with target.acquire() as conn:
            return await _probe(conn)
    return await _probe(target)
