"""按实验配置跑评测集，产出报告并与基线比较。

示例：
    uv run python scripts/run_eval.py --config e0_baseline
    uv run python scripts/run_eval.py --all --k 5
    uv run python scripts/run_eval.py --config e1_parent_child --baseline e0_baseline

报告落在 `data/eval/reports/<config>-<fingerprint>.json`，
文件名带配置指纹，同一配置改一个字就会生成新文件，不会悄悄覆盖历史结果。
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_ROOT, write_json  # noqa: E402

from domain_rag.core.config import DEFAULT_CONFIG_DIR, PipelineConfig, load_config  # noqa: E402
from domain_rag.core.db import create_pool  # noqa: E402
from domain_rag.core.settings import get_settings  # noqa: E402
from domain_rag.eval.labeling import EVAL_SET_PATH  # noqa: E402
from domain_rag.eval.metrics import DEFAULT_MIN_COVERAGE  # noqa: E402
from domain_rag.eval.runner import (  # noqa: E402
    DEFAULT_K,
    build_retriever,
    corpus_snapshot,
    evaluate,
    gate_against_baseline,
    load_items,
)

REPORT_DIR = EVAL_ROOT / "reports"


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def report_path(config: PipelineConfig) -> Path:
    safe = config.name.replace("/", "_")
    return REPORT_DIR / f"{safe}-{config.fingerprint()}.json"


def load_report(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def resolve_baseline(name: str) -> dict | None:
    path = DEFAULT_CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        raise SystemExit(f"找不到基线配置：{path}")
    return load_report(report_path(load_config(path)))


def print_table(report: dict) -> None:
    overall = report["overall"]
    rerank = report.get("rerank") or {}
    extra = ""
    if rerank.get("enabled"):
        extra = f" / rerank {rerank.get('model')} top-{rerank.get('top_n')}"
    rewrite = report.get("rewrite") or {}
    if rewrite.get("enabled"):
        extra += f" / rewrite x{rewrite.get('max_queries')}"
    router = report.get("router") or {}
    if router.get("enabled"):
        extra += f" / router boost={router.get('boost')}"
    print(f"\n{report['config_name']}  (k={report['k']}, 覆盖阈值={report['min_coverage']},"
          f" 投喂 {report['context_depth']} 条 / {report['chunk_strategy']}{extra})")
    print(f"  语料: {report['corpus'].get('docs')} 篇 / {report['corpus'].get('chunks')} 块"
          f"  指纹 {report['config_fingerprint']}")
    print(f"  题目: {overall['n_items']} 条（可答 {overall['n_answerable']} / 应拒答 {overall['n_unanswerable']}）")
    print(f"  micro: recall {overall['micro']['recall_at_k']:.3f}"
          f"  MRR {overall['micro']['mrr_at_k']:.3f}"
          f"  nDCG {overall['micro']['ndcg_at_k']:.3f}"
          f"  文档召回 {overall['micro'].get('doc_recall_at_k', 0):.3f}"
          f"  (top-{report['context_depth']} 召回 {overall['micro'].get('ctx_recall_at_k', 0):.3f})")
    print(f"  macro: recall {overall['macro']['recall_at_k']:.3f}"
          f"  MRR {overall['macro']['mrr_at_k']:.3f}"
          f"  nDCG {overall['macro']['ndcg_at_k']:.3f}")

    print(f"\n  {'类别':<18}{'n':>4}{'recall':>9}{'MRR':>8}{'nDCG':>8}{'文档召回':>10}{'全命中':>8}")
    for row in report["by_category"]:
        n = row["n_answerable"] + row["n_unanswerable"]
        print(
            f"  {row['category']:<18}{n:>4}"
            f"{row['metrics']['recall_at_k']:>9.3f}"
            f"{row['metrics']['mrr_at_k']:>8.3f}"
            f"{row['metrics']['ndcg_at_k']:>8.3f}"
            f"{row['metrics'].get('doc_recall_at_k', 0):>10.3f}"
            f"{row['metrics']['full_recall_at_k']:>8.3f}"
        )

    refusal = report["refusal"]
    if refusal.get("applicable") and "refusal_accuracy" in refusal:
        print(f"\n  拒答: 准确率 {refusal['refusal_accuracy']:.3f}"
              f"  误答 {refusal['false_answer_rate']:.3f}"
              f"  过度拒答 {refusal['over_refusal_rate']}")
    else:
        print(f"\n  拒答: 不适用 — {refusal.get('reason', '')}")


cli = typer.Typer(add_completion=False, help="跑评测并与基线比较")


@cli.command()
def main(
    config: str = typer.Option("e0_baseline", help="实验配置名（不带 .yaml）"),
    all_configs: bool = typer.Option(False, "--all", help="跑全部配置"),
    baseline: str = typer.Option("", help="基线配置名，用于回归判定"),
    k: int = typer.Option(0, help="截断位置，0 表示用 candidate_top_k"),
    min_coverage: float = typer.Option(DEFAULT_MIN_COVERAGE, help="gold 覆盖率阈值"),
    repeats: int = typer.Option(0, help="重复次数，0 表示用配置里的 eval.repeats"),
    limit: int = typer.Option(0, help="只跑前 N 条（冒烟用），0 表示全部"),
    concurrency: int = typer.Option(4, help="同时评测的题目数"),
    dry_run: bool = typer.Option(False, "--dry-run", help="只打印题目数量，不连数据库"),
) -> None:
    if dry_run:
        items = load_items(EVAL_SET_PATH)
        print(f"评测集 {EVAL_SET_PATH.name}: {len(items)} 条")
        for item in items[:10]:
            print(f"  {item.qid:<30} {item.category:<18} gold={len(item.gold)}")
        if not items:
            print("  评测集为空，先去 /label 标注")
        return

    names = sorted(p.stem for p in DEFAULT_CONFIG_DIR.glob("*.yaml")) if all_configs else [config]
    settings = get_settings()

    async def run() -> None:
        from domain_rag.providers.embedding import build_embedder

        items = load_items(EVAL_SET_PATH)
        if not items:
            raise SystemExit("评测集为空：先标注，再冻结 eval_set.jsonl")
        if limit:
            items = items[:limit]
            print(f"⚠️ 只跑前 {len(items)} 条（冒烟模式）")
        if len(items) < 30:
            print(f"⚠️ 评测集只有 {len(items)} 条，指标波动会很大，结论只能当冒烟看")

        embedder = build_embedder(settings)
        pool = await create_pool(
            settings.database_url,
            statement_cache_size=0 if settings.is_neon_like else 100,
        )
        commit = git_commit()
        reranker = None
        regressed: list[str] = []
        try:
            snapshot = await corpus_snapshot(pool)
            for name in names:
                path = DEFAULT_CONFIG_DIR / f"{name}.yaml"
                if not path.exists():
                    print(f"跳过：{path} 不存在")
                    continue
                cfg = load_config(path)
                try:
                    base_retriever = build_retriever(cfg, pool, embedder)
                except NotImplementedError as exc:
                    print(f"跳过 {name}: {exc}")
                    continue
                from domain_rag.eval.runner import apply_retrieval_wrappers

                retriever = apply_retrieval_wrappers(cfg, base_retriever, settings)

                if cfg.rerank.enabled:
                    from domain_rag.providers.rerank import build_reranker

                    if reranker is None:
                        reranker = build_reranker(settings)

                metadata_booster = None
                if cfg.retrieval.metadata_boost:
                    from domain_rag.retrieval.metadata import MetadataBooster

                    metadata_booster = MetadataBooster(pool)

                report = await evaluate(
                    cfg,
                    items,
                    retriever,
                    rerank_fn=reranker if cfg.rerank.enabled else None,
                    metadata_booster=metadata_booster,
                    k=k or DEFAULT_K,
                    min_coverage=min_coverage,
                    repeats=repeats or cfg.eval.repeats,
                    snapshot=snapshot,
                    git_commit=commit,
                    concurrency=concurrency,
                )

                base_report = (
                    resolve_baseline(baseline) if (baseline and not limit) else None
                )
                report["gate"] = gate_against_baseline(report, base_report, cfg)

                if limit:
                    # 冒烟跑只覆盖部分题目，不能覆盖正式报告（否则基线会被悄悄污染）
                    out = REPORT_DIR / "smoke" / f"{name}-{cfg.fingerprint()}-n{limit}.json"
                else:
                    out = report_path(cfg)
                write_json(out, report)
                print_table(report)
                print(f"  报告：{out}")

                gate = report["gate"]
                if gate["status"] == "regressed":
                    print("  ❌ 回归：")
                    for problem in gate["problems"]:
                        print(f"     {problem}")
                    regressed.append(name)
                elif gate["status"] == "incomparable":
                    print("  ⚠️ 无法比较：")
                    for problem in gate["problems"]:
                        print(f"     {problem}")
                elif gate["status"] == "ok":
                    print("  ✅ 无回归")
                else:
                    print("  （无基线，本次结果可作为后续基线）")
        finally:
            await pool.close()

        if regressed and not limit:
            print(f"\n回归闸门触发：{regressed}，退出码 1")
            raise typer.Exit(code=1)

    asyncio.run(run())


if __name__ == "__main__":
    cli()
