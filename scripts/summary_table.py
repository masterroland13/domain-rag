"""把 reports/ 下的各配置报告汇总成一张对照表（写 README 用）。"""

from __future__ import annotations

import json
from pathlib import Path

REPORT_DIR = Path("data/eval/reports")
ORDER = [
    "e0_baseline",
    "e1_parent_child",
    "e2_hybrid_rrf",
    "e3_rerank",
    "e4_query_rewrite",
    "e5_domain_router",
    "e7_version_metadata",
]

sections = {}
for name in ORDER:
    matches = sorted(REPORT_DIR.glob(f"{name}-*.json"))
    if not matches:
        continue
    report = json.loads(max(matches, key=lambda p: p.stat().st_mtime).read_text(encoding="utf-8"))
    sections[name] = report

print("| 配置 | recall@10 | MRR | nDCG | 文档召回 | 拒答准确 |")
print("|---|---:|---:|---:|---:|---:|")
for name, report in sections.items():
    m = report["overall"]["micro"]
    refusal = report.get("refusal", {})
    acc = (
        f"{refusal['refusal_accuracy']:.3f}"
        if refusal.get("applicable") and "refusal_accuracy" in refusal
        else "—"
    )
    print(
        f"| `{name}` | {m['recall_at_k']:.3f} | {m['mrr_at_k']:.3f} | "
        f"{m['ndcg_at_k']:.3f} | {m.get('doc_recall_at_k', 0):.3f} | {acc} |"
    )

print("\n分类别 recall@10：")
cats = ["single_hop", "homonym", "multi_hop", "version_conflict"]
print("| 类别 | " + " | ".join(sections) + " |")
print("|---|" + "---:|" * len(sections))
for cat in cats:
    cells = []
    for report in sections.values():
        row = next((r for r in report["by_category"] if r["category"] == cat), None)
        cells.append(f"{row['metrics']['recall_at_k']:.3f}" if row else "—")
    print(f"| {cat} | " + " | ".join(cells) + " |")

print("\n分类别文档召回：")
print("| 类别 | " + " | ".join(sections) + " |")
print("|---|" + "---:|" * len(sections))
for cat in cats:
    cells = []
    for report in sections.values():
        row = next((r for r in report["by_category"] if r["category"] == cat), None)
        cells.append(f"{row['metrics'].get('doc_recall_at_k', 0):.3f}" if row else "—")
    print(f"| {cat} | " + " | ".join(cells) + " |")
