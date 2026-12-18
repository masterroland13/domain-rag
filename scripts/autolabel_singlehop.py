"""单跳题标注：把黄金证据收缩到「回答问题的那一句」。

为什么不用生成时的 seed_span：那是整个 chunk（常 500+ 字），
把一大段都当 gold 会让"命中"变得非常容易，召回率虚高、失去区分度。
评测要的是「检索能否找到包含答案的具体句子」，所以用句子级证据。

判据：证据必须含该题的 key_terms 中至少一个，否则说明挑偏了，丢弃。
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


def overlap_terms(question_en: str, terms: list[str]) -> list[str]:
    """题面实词 + 候选自带短语，用于判断挑出来的句子是否对上问题。"""
    merged = [t for t in question_terms(question_en) if len(t) >= 4]
    merged += [str(t).strip() for t in terms if str(t).strip()]
    return sorted({t.lower() for t in merged}, key=len, reverse=True)[:8]


def has_any_key_term(quote: str, terms: list[str]) -> bool:
    low = quote.lower()
    return any(t in low for t in terms if len(t) >= 4)


async def main() -> None:
    rows = [r for r in load_candidates() if r["category"] == "single_hop"]
    labelled = {r["qid"] for r in load_eval_set()}
    pool = await get_pool()
    saved: list[str] = []
    skipped: list[tuple[str, str]] = []
    try:
        for i, row in enumerate(rows, 1):
            qid = row["qid"]
            if qid in labelled:
                continue
            docs = row.get("gold_doc_candidates") or []
            terms = overlap_terms(row.get("question_en", ""), row.get("key_terms") or [])
            if not docs:
                skipped.append((qid, "无候选文档"))
                continue

            async with pool.acquire() as conn:
                sugs = await suggest_for_docs(
                    conn, docs, row.get("question_en", ""), extra_terms=terms, limit=3
                )
            if not sugs:
                skipped.append((qid, "没有挑到候选句"))
                continue

            picked = next((s for s in sugs if has_any_key_term(s["quote"], terms)), None)
            if picked is None:
                skipped.append((qid, f"候选句不含关键短语 {terms[:2]}"))
                continue

            async with pool.acquire() as conn:
                raw = await conn.fetchval(
                    "SELECT raw_text FROM documents WHERE doc_id = $1", picked["doc_id"]
                )
            if not raw:
                skipped.append((qid, "文档不存在"))
                continue
            try:
                start, end = find_span(raw, picked["quote"])
            except Exception as exc:  # noqa: BLE001
                skipped.append((qid, f"定位失败 {type(exc).__name__}"))
                continue

            stored = raw[start:end]
            if len(stored) > 700:
                skipped.append((qid, f"证据过长 {len(stored)} 字，不是句子级"))
                continue

            domain_value = row.get("expected_domain") or ""
            item = EvalItem(
                qid=qid,
                category="single_hop",
                expected_domain=Domain(domain_value) if domain_value else None,
                question=row.get("question", ""),
                question_en=row.get("question_en", ""),
                answerable=True,
                gold_answer=row.get("answer_summary", ""),
                gold_evidences=[
                    EvalEvidence(
                        doc_id=picked["doc_id"],
                        span_start=start,
                        span_end=end,
                        key_phrases=terms[:4],
                        quote=stored,
                    )
                ],
                notes="自动预标：单跳，证据为句子级，待抽查",
            )
            upsert_item(item)
            saved.append(qid)
            if i % 10 == 0:
                print(f"  … 处理 {i}/{len(rows)}，已标 {len(saved)}")
    finally:
        await pool.close()

    print(f"\n单跳：标注 {len(saved)} 条，跳过 {len(skipped)} 条")
    for qid, why in skipped[:20]:
        print(f"  ✗ {qid:<30} {why}")
    total = len(load_eval_set())
    print(f"评测集合计 {total} 条")


asyncio.run(main())
