"""共享依赖：按事件循环绑定连接池。

asyncpg 的连接绑定创建它的 event loop，跨 loop 复用会报
`another operation is in progress`。TestClient / 多次 uvicorn reload 都会触发，
所以池的获取必须集中在唯一一处。
"""

from __future__ import annotations

import asyncio

import asyncpg

from domain_rag.core.db import create_pool
from domain_rag.core.settings import get_settings

_pool: asyncpg.Pool | None = None
_pool_loop_id: int | None = None


async def get_pool() -> asyncpg.Pool:
    global _pool, _pool_loop_id
    loop_id = id(asyncio.get_running_loop())
    if _pool is not None and _pool_loop_id != loop_id:
        try:
            await _pool.close()
        except Exception:
            pass
        _pool = None
    if _pool is None:
        settings = get_settings()
        _pool = await create_pool(
            settings.database_url,
            statement_cache_size=0 if settings.is_neon_like else 100,
        )
        _pool_loop_id = loop_id
    return _pool


async def close_pool() -> None:
    global _pool, _pool_loop_id
    if _pool is not None:
        try:
            await _pool.close()
        except Exception:
            pass
        _pool = None
        _pool_loop_id = None


async def reset_pool() -> None:
    """丢弃可能已失效的连接池（Neon 会回收空闲连接）。"""
    await close_pool()


_CONNECTION_ERRORS = (
    asyncpg.InterfaceError,
    asyncpg.ConnectionDoesNotExistError,
    asyncpg.PostgresConnectionError,
    ConnectionResetError,
    TimeoutError,
)


async def with_pool(fn, *, retries: int = 1):
    """执行一次数据库操作；连接失效时重建池并重试一次。

    为什么必须这样：Neon / pgbouncer 会静默关闭空闲连接，
    连接池里残留的句柄在下一次请求时报 `connection is closed`。
    没有这一层，服务跑几分钟就会永久处于 degraded，直到手动重启。
    """
    attempt = 0
    while True:
        pool = await get_pool()
        try:
            return await fn(pool)
        except _CONNECTION_ERRORS:
            await reset_pool()
            if attempt >= retries:
                raise
            attempt += 1
