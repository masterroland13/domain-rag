"""检查新生成的候选：分布、多跳指向是否合理、应拒答缺了哪条。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_ROOT  # noqa: E402

path = EVAL_ROOT / "eval_candidates.jsonl"
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

by_cat: dict[str, list[dict]] = {}
for r in rows:
    by_cat.setdefault(r["category"], []).append(r)

for cat, items in by_cat.items():
    print(f"{cat:<18}{len(items)}")

print("\n多跳样本（检查是否指向两份不同真文档）:")
for r in by_cat.get("multi_hop", [])[:6]:
    docs = r.get("gold_doc_candidates") or []
    print(f"  {r['qid'][:34]:<34} docs={docs} n={len(docs)}")

print("\n应拒答样本:")
for r in by_cat.get("unanswerable", [])[:4]:
    print(f"  {r['qid'][:28]:<28} absent={r.get('verified_absent')}")

print("\n单跳样本（auto_hint 应带精确 span）:")
for r in by_cat.get("single_hop", [])[:3]:
    hint = r.get("auto_hint") or {}
    print(f"  {r['qid'][:30]:<30} {r['question_en'][:44]}")
    print(f"      hint={hint.get('doc_id')}[{hint.get('span_start')}:{hint.get('span_end')}]")
    print(f"      quote={str(hint.get('quote'))[:80]!r}")

# 应拒答总数校验：手写条目是否都被收录
print(f"\n应拒答条目数: {len(by_cat.get('unanswerable', []))}")
