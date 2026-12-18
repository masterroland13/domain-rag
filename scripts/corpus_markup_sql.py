"""用 SQL 统计标签密度（避免把 15MB 原文全量传到本地）。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from domain_rag.core.db import connect  # noqa: E402
from domain_rag.core.settings import get_settings  # noqa: E402

PATTERN = (
    r"</?(Card|Cards|Steps|Step|Frame|Tabs|Tab|Info|Tip|Warning|Note|Check|CodeGroup|"
    r"Accordion|AccordionGroup|Columns|Column|ParamField|ResponseField|Expandable|"
    r"div|img|br|p|h[1-6]|a|center|strong|code|pre|table|tr|td|th|ul|li)[ \t/>]"
)


async def main() -> None:
    conn = await connect(get_settings().database_url)
    try:
        rows = await conn.fetch(
            """
            SELECT domain,
                   count(*) AS docs,
                   count(*) FILTER (WHERE raw_text ~* $1) AS docs_with_tags,
                   sum(regexp_count(raw_text, $1, 1, 'i')) AS tags,
                   sum(char_count) AS chars
            FROM documents
            GROUP BY domain ORDER BY domain
            """,
            PATTERN,
        )
        top = await conn.fetch(
            """
            SELECT doc_id, char_count, regexp_count(raw_text, $1, 1, 'i') AS tags
            FROM documents
            WHERE raw_text ~* $1
            ORDER BY regexp_count(raw_text, $1, 1, 'i') DESC
            LIMIT 10
            """,
            PATTERN,
        )
    finally:
        await conn.close()

    print(f"{'domain':<10}{'docs':>6}{'含标签':>8}{'标签总数':>10}{'标签/千字':>11}")
    tot_docs = tot_with = tot_tags = tot_chars = 0
    for r in rows:
        density = (r["tags"] or 0) / max(r["chars"], 1) * 1000
        print(
            f"{r['domain']:<10}{r['docs']:>6}{r['docs_with_tags']:>8}"
            f"{(r['tags'] or 0):>10}{density:>11.2f}"
        )
        tot_docs += r["docs"]
        tot_with += r["docs_with_tags"]
        tot_tags += r["tags"] or 0
        tot_chars += r["chars"] or 0
    print(
        f"{'TOTAL':<10}{tot_docs:>6}{tot_with:>8}{tot_tags:>10}"
        f"{tot_tags / max(tot_chars, 1) * 1000:>11.2f}"
    )

    print("\n标签最多的 10 篇：")
    for r in top:
        print(f"  {r['tags']:>5} 个  {r['doc_id'][:64]:<64}{r['char_count']:>8,} 字")


if __name__ == "__main__":
    asyncio.run(main())
