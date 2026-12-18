"""检验「自动挑证据句」的命中质量：人工看前几条是否真像答案。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from domain_rag.core.db import connect  # noqa: E402
from domain_rag.core.settings import get_settings  # noqa: E402
from domain_rag.eval.labeling import load_candidates  # noqa: E402
from domain_rag.eval.suggest import suggest_for_docs, supersede_evidence  # noqa: E402


async def main() -> None:
    cands = {c["qid"]: c for c in load_candidates()}
    conn = await connect(get_settings().database_url)
    try:
        for qid in (
            "Q-MH-TCP-HANDSHAKE",
            "Q-HOM-PIPELINE-ai",
            "Q-VER-rfc793",
            "Q-SH-HTTPSTRICTTRANSPORTSECURI",
        ):
            row = cands.get(qid)
            if not row:
                print(f"{qid} 不在候选里")
                continue
            docs = row.get("gold_doc_candidates") or []
            sug = await suggest_for_docs(
                conn,
                docs,
                row.get("question_en", ""),
                sense=row.get("sense", ""),
                extra_terms=(
                    ["obsoletes", "obsoleted", "supersedes", "changes"]
                    if row.get("category") == "version_conflict"
                    else None
                ),
                prefer_headings=(
                    ("change", "obsolet", "supersed")
                    if row.get("category") == "version_conflict"
                    else ()
                ),
                limit=4,
            )
            print(f"\n--- {qid}  docs={docs}")
            print(f"    Q: {row.get('question_en','')[:100]}")
            head: list[dict] = []
            if row.get("category") == "version_conflict":
                for d in docs:
                    head.extend(await supersede_evidence(conn, d))
            for s in head + sug:
                print(f"    [{s['source']:<5}] {s['doc_id']:<12} {s['score']:>7} :: {s['quote'][:120]}")
    finally:
        await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
