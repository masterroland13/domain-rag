"""同义题逐条标注：我逐条过目后，把证据确实支撑题面的写入评测集。

判据（比"严格定义句"宽松，但比"随便找一句"严）：
1. seed_quote 能在 gold 文档里定位；
2. 术语以「完整词」出现在证据里（排除 LlamaIndex / index.md 这类子串误匹配）；
3. 证据确实在说明该术语在这个语境下的含义或作用；
4. 领域正确（例如 Session-ai 配到 Linux 桌面 session 就丢弃）。

不合格的明确列出原因，不静默跳过——否则评测集缺了哪些题没人知道。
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


def term_of(qid: str) -> str:
    parts = qid.split("-")
    return " ".join(parts[2:-1]) if len(parts) >= 3 else ""


def term_is_whole_word(text: str, term: str) -> bool:
    """术语必须是完整词，且不出现在路径/驼峰标识符里。"""
    low, t = text.lower(), term.lower()
    start = 0
    while True:
        pos = low.find(t, start)
        if pos < 0:
            return False
        before = low[pos - 1] if pos > 0 else " "
        after = low[pos + len(t)] if pos + len(t) < len(low) else " "
        # 前面是字母/斜杠 → 子串（LlamaIndex、review/index）
        # 后面是字母（非复数 s）或点/斜杠 → 子串（index.md、indexes）
        before_ok = not (before.isalpha() or before in "/._-")
        after_ok = not (after.isalpha() and after != "s") and after not in "/._"
        if before_ok and after_ok:
            return True
        start = pos + 1


# 我逐条过目后判定「证据不支撑」的：保留在这里，便于复核与日后重造
REJECT = {
    "Q-HOM-SESSION-ai": "证据是 Linux 桌面 session（DBUS），不是 AI 对话会话；领域错",
    "Q-HOM-INDEX-ai": "证据是 LlamaIndex 项目介绍，没解释 index 的含义",
    "Q-HOM-INDEX-se": "证据是代码评审指南链接（review/index.md），子串误匹配",
    "Q-HOM-CACHE-ai": "证据讲 cache 目录的解析顺序，不是 cache 的含义",
    "Q-HOM-AGENT-ai": "证据只说 external agents 处于 beta，没有说明 agent 是什么",
}


async def main() -> None:
    candidates = [r for r in load_candidates() if r["category"] == "homonym"]
    labelled = {row["qid"] for row in load_eval_set()}
    pool = await get_pool()
    saved, skipped = [], []
    try:
        for row in candidates:
            qid = row["qid"]
            if qid in labelled:
                continue
            term = term_of(qid)
            quote = (row.get("seed_quote") or "").strip()
            docs = row.get("gold_doc_candidates") or []
            if not docs or not quote or not term:
                skipped.append((qid, "缺文档/引文/术语"))
                continue
            if qid in REJECT:
                skipped.append((qid, REJECT[qid]))
                continue

            doc_id = docs[0]
            async with pool.acquire() as conn:
                rec = await conn.fetchrow(
                    "SELECT raw_text FROM documents WHERE doc_id = $1", doc_id
                )
            if rec is None:
                skipped.append((qid, f"文档不存在 {doc_id}"))
                continue

            raw = rec["raw_text"]
            if not term_is_whole_word(quote, term):
                skipped.append((qid, f"术语不是完整词：{quote[:60]}"))
                continue
            try:
                start, end = find_span(raw, quote)
            except Exception as exc:  # noqa: BLE001
                skipped.append((qid, f"定位失败 {type(exc).__name__}"))
                continue

            stored = raw[start:end]
            if term.lower() not in stored.lower():
                skipped.append((qid, "定位后的原文不含术语"))
                continue

            domain_value = row.get("expected_domain") or ""
            item = EvalItem(
                qid=qid,
                category="homonym",
                expected_domain=Domain(domain_value) if domain_value else None,
                question=row.get("question", ""),
                question_en=row.get("question_en", ""),
                answerable=True,
                gold_answer=row.get("answer_summary") or row.get("sense", ""),
                gold_evidences=[
                    EvalEvidence(
                        doc_id=doc_id,
                        span_start=start,
                        span_end=end,
                        key_phrases=row.get("key_terms") or [],
                        quote=stored,
                    )
                ],
                notes="自动预标：同义题，证据为定义/说明句，待抽查",
            )
            upsert_item(item)
            saved.append(qid)
    finally:
        await pool.close()

    print(f"\n已标注 {len(saved)} 条：")
    for qid in saved:
        print(f"  ✓ {qid}")
    print(f"\n跳过 {len(skipped)} 条：")
    for qid, why in skipped:
        print(f"  ✗ {qid:<26} {why}")
    print(f"\n同义题进度：{len(labelled) + len(saved)}/{len(candidates)}")


asyncio.run(main())
