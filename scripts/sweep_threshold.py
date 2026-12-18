"""拒答阈值扫描：用评测报告的 `best_rerank_score` 扫 ROC，给 `gate.rerank_threshold` 定稿。

为什么必须用重排分数：余弦相似度 / RRF 分数是相对的，库里没依据时 top-1 照样高分；
Cross-Encoder 对「query 与文档是否相关」做绝对打分，无关时接近 0（实测 0.99 vs 0.00002）。

用法：
    uv run python scripts/sweep_threshold.py --config e3_rerank
    uv run python scripts/sweep_threshold.py --config e3_rerank --threshold 0.35
"""

from __future__ import annotations

import json
from pathlib import Path

import typer

from domain_rag.core.config import DEFAULT_CONFIG_DIR, load_config
from domain_rag.eval.labeling import EVAL_DIR

REPORT_DIR = EVAL_DIR / "reports"


def find_report(config_name: str) -> Path:
    matches = sorted(REPORT_DIR.glob(f"{config_name}-*.json"))
    if not matches:
        raise SystemExit(f"找不到 {config_name} 的报告，先跑 run_eval.py --config {config_name}")
    # 文件名带配置指纹；同配置改过参数会有多份，取最新修改的
    return max(matches, key=lambda p: p.stat().st_mtime)


def sweep(report: dict, thresholds: list[float]) -> list[dict]:
    items = [i for i in report.get("items", []) if i.get("best_rerank_score") is not None]
    answerable = [i for i in items if i.get("answerable")]
    unanswerable = [i for i in items if not i.get("answerable")]

    rows: list[dict] = []
    for threshold in thresholds:
        refused_ans = [i for i in answerable if i["best_rerank_score"] < threshold]
        passed_ans = [i for i in answerable if i["best_rerank_score"] >= threshold]
        refused_un = [i for i in unanswerable if i["best_rerank_score"] < threshold]

        refusal_accuracy = len(refused_un) / len(unanswerable) if unanswerable else 0.0
        over_refusal_rate = len(refused_ans) / len(answerable) if answerable else 0.0
        precision = (
            len(refused_un) / (len(refused_un) + len(refused_ans))
            if (refused_un or refused_ans)
            else 0.0
        )
        # 有效召回：被误拒的可答题记 0 分
        effective_recall = (
            sum(i.get("recall_at_k", 0.0) for i in passed_ans) / len(answerable)
            if answerable
            else 0.0
        )
        balanced = (refusal_accuracy + (1 - over_refusal_rate)) / 2

        rows.append(
            {
                "threshold": round(threshold, 3),
                "refusal_accuracy": round(refusal_accuracy, 4),
                "over_refusal_rate": round(over_refusal_rate, 4),
                "refusal_precision": round(precision, 4),
                "effective_recall": round(effective_recall, 4),
                "balanced_accuracy": round(balanced, 4),
                "n_refused_answerable": len(refused_ans),
                "n_refused_unanswerable": len(refused_un),
            }
        )
    return rows


def main(
    config: str = typer.Option("e3_rerank", help="实验配置名"),
    threshold: float = typer.Option(0.0, help="只展示该阈值附近的结果，0 表示跑完整扫描"),
) -> None:
    cfg = load_config(DEFAULT_CONFIG_DIR / f"{config}.yaml")
    path = find_report(config)
    report = json.loads(path.read_text(encoding="utf-8"))
    print(f"报告：{path.name}（当前 gate 阈值={cfg.gate.rerank_threshold}）")

    thresholds = (
        [threshold]
        if threshold > 0
        else [round(0.0 + i * 0.025, 3) for i in range(0, 40)]
    )
    rows = sweep(report, thresholds)

    print(
        f"\n{'阈值':>6}{'拒答准确':>10}{'过度拒答':>10}{'拒答精度':>10}"
        f"{'有效召回':>10}{'平衡准确':>10}"
    )
    for row in rows:
        print(
            f"{row['threshold']:>6.3f}{row['refusal_accuracy']:>10.3f}"
            f"{row['over_refusal_rate']:>10.3f}{row['refusal_precision']:>10.3f}"
            f"{row['effective_recall']:>10.3f}{row['balanced_accuracy']:>10.3f}"
        )

    best = max(rows, key=lambda r: (r["balanced_accuracy"], r["effective_recall"]))
    print(f"\n按平衡准确率最优阈值：{best['threshold']}（平衡准确率 {best['balanced_accuracy']}）")

    out = path.with_name(f"threshold_sweep_{config}.json")
    out.write_text(
        json.dumps(
            {
                "config": config,
                "report": path.name,
                "current_threshold": cfg.gate.rerank_threshold,
                "recommended_threshold": best["threshold"],
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"已写入 {out}")


if __name__ == "__main__":
    typer.run(main)
