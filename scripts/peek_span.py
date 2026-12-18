"""调试用：打印指定文档某区间的原文，并标出非常规空白字符。

排查「引文找不到」时用它看真实字符，比反复猜快得多。
"""

from __future__ import annotations

import asyncio
import sys

from domain_rag.core.db import connect
from domain_rag.core.settings import get_settings


async def main(doc_id: str, start: int, length: int = 600) -> None:
    conn = await connect(get_settings().database_url)
    try:
        raw = await conn.fetchval("SELECT raw_text FROM documents WHERE doc_id = $1", doc_id)
    finally:
        await conn.close()
    if raw is None:
        print("doc not found")
        return
    segment = raw[start : start + length]
    print(f"len={len(raw)} slice=[{start}:{start + length}]")
    print(repr(segment))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 600))
