"""多跳题标注：两篇文档各取一条句子级证据。

多跳题的评测价值在于「必须同时拿到两篇文档才算成功」，所以每条必须有两处证据，
且必须来自不同文档。只拿到一篇就丢弃——否则 full_recall 永远算不出来。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from domain_rag.api.deps import get_pool  # noqa: E402
from domain_rag.core.types import Domain, EvalEvidence, EvalItem  # noqa: E402
from domain_rag.eval.labeling import (  # noqa: E402
    find_span,
    load_candidates,
    load_eval_set,
    upsert_item,
)
from domain_rag.eval.suggest import question_terms, suggest_for_docs  # noqa: E402


def terms_of(question: str) -> list[str]:
    return [t for t in question_terms(question) if len(t) >= 4][:8]


def relevant(quote: str, terms: list[str]) -> bool:
    low = quote.lower()
    return any(t in low for t in terms)


async def main() -> None:
    rows = [r for r in load_candidates() if r["category"] == "multi_hop"]
    labelled = {r["qid"] for r in load_eval_set()}
    pool = await get_pool()
    saved: list[str] = []
    skipped: list[tuple[str, str]] = []
    try:
        for i, row in enumerate(rows, 1):
            qid = row["qid"]
            if qid in labelled:
                continue
            docs = list(dict.fromkeys(row.get("gold_doc_candidates") or []))[:2]
            q_en = row.get("question_en", "")
            terms = terms_of(q_en)
            if len(docs) < 2:
                skipped.append((qid, f"只有 {len(docs)} 篇候选文档"))
                continue

            evidences: list[EvalEvidence] = []
            failed = ""
            for doc_id in docs:
                async with pool.acquire() as conn:
                    sugs = await suggest_for_docs(conn, [doc_id], q_en, limit=3)
                picked = next((s for s in sugs if relevant(s["quote"], terms)), None)
                if picked is None:
                    failed = f"{doc_id} 没挑到相关句子"
                    break
                async with pool.acquire() as conn:
                    raw = await conn.fetchval(
                        "SELECT raw_text FROM documents WHERE doc_id = $1", doc_id
                    )
                if not raw:
                    failed = f"{doc_id} 文档不存在"
                    break
                try:
                    start, end = find_span(raw, picked["quote"])
                except Exception as exc:  # noqa: BLE001
                    failed = f"{doc_id} 定位失败 {type(exc).__name__}"
                    break
                stored = raw[start:end]
                if len(stored) > 700:
                    failed = f"{doc_id} 证据过长 {len(stored)}"
                    break
                evidences.append(
                    EvalEvidence(
                        doc_id=doc_id,
                        span_start=start,
                        span_end=end,
                        key_phrases=terms[:4],
                        quote=stored,
                    )
                )

            if failed or len(evidences) < 2:
                skipped.append((qid, failed or "证据不足两条"))
                continue

            domain_value = row.get("expected_domain") or ""
            item = EvalItem(
                qid=qid,
                category="multi_hop",
                expected_domain=Domain(domain_value) if domain_value else None,
                question=row.get("question", ""),
                question_en=q_en,
                answerable=True,
                gold_answer=row.get("answer_summary", ""),
                gold_evidences=evidences,
                notes="自动预标：多跳，两篇文档各一条句子级证据，待抽查",
            )
            upsert_item(item)
            saved.append(qid)
            if i % 10 == 0:
                print(f"  … 处理 {i}/{len(rows)}，已标 {len(saved)}")
    finally:
        await pool.close()

    print(f"\n多跳：标注 {len(saved)} 条，跳过 {len(skipped)} 条")
    for qid, why in skipped[:20]:
        print(f"  ✗ {qid:<32} {why}")
    print(f"评测集合计 {len(load_eval_set())} 条")


asyncio.run(main())
