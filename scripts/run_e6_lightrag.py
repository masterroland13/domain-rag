"""E6：LightRAG（mix 图增强）与 E5 在同一多跳子集上的隔离对拍。

指标口径说明：
- 两边都看「返回的上下文是否包含 gold 证据引文」（引文覆盖），而不是 span recall——
  LightRAG 有自己的 chunk_id，不能和我们的 (doc_id, span) 直接比；
- 同时记录每题的查询延迟，比较建图成本（只记录建图耗时与文档规模）。

默认只跑核心多跳子集（3–4 题），因为 LightRAG 建图要对每个 chunk 调 LLM 做实体抽取，
全量 706 篇成本不可接受（架构文档坑 #11）。

用法：
    uv run --extra graph python scripts/run_e6_lightrag.py --questions Q-MH-CROSS-MCPSERVER,Q-MH-CROSS-TELEMETRY
"""

from __future__ import annotations

import asyncio
import re
import sys
import time
from pathlib import Path

import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_ROOT, write_json  # noqa: E402

from domain_rag.core.config import DEFAULT_CONFIG_DIR, load_config  # noqa: E402
from domain_rag.core.db import create_pool  # noqa: E402
from domain_rag.core.settings import get_settings  # noqa: E402
from domain_rag.eval.labeling import load_eval_set  # noqa: E402
from domain_rag.eval.metrics import GoldSpan, retrieval_metrics, to_gold_spans  # noqa: E402
from domain_rag.eval.runner import apply_retrieval_wrappers, build_retriever  # noqa: E402
from domain_rag.providers.embedding import build_embedder  # noqa: E402
from domain_rag.providers.rerank import build_reranker  # noqa: E402
from domain_rag.retrieval.context_builder import build_context  # noqa: E402
from domain_rag.retrieval.lightrag_adapter import LightRAGAdapter  # noqa: E402

DEFAULT_QUESTIONS = [
    "Q-MH-CROSS-MCPSERVER",
    "Q-MH-CROSS-TELEMETRY",
]


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def quote_coverage(context: str, golds: list[GoldSpan], evidences: list[dict]) -> dict:
    """gold 引文是否出现在上下文中（先全文，再退回前 100 字，容忍切分/换行差异）。"""
    haystack = normalize_ws(context)
    covered = 0
    hits = []
    for ev in evidences:
        quote = normalize_ws(ev.get("quote", ""))
        if not quote:
            continue
        matched = quote in haystack or (len(quote) > 100 and quote[:100] in haystack)
        if matched:
            covered += 1
        hits.append(matched)
    total = len(golds) or 1
    return {
        "coverage": round(covered / total, 4),
        "hit": 1.0 if covered else 0.0,
        "full": 1.0 if covered == len(golds) else 0.0,
        "hits": hits,
    }


async def main(questions: str, working_dir: str, reset: bool) -> None:
    qids = [q.strip() for q in questions.split(",") if q.strip()] or DEFAULT_QUESTIONS
    rows = {r["qid"]: r for r in load_eval_set()}
    items = [rows[q] for q in qids if q in rows]
    if not items:
        raise SystemExit(f"评测集里没有这些 qid：{qids}")

    settings = get_settings()
    if reset:
        import shutil

        shutil.rmtree(working_dir, ignore_errors=True)
        print(f"已清空 {working_dir}")

    doc_ids = sorted({e["doc_id"] for r in items for e in r.get("gold_evidences", [])})
    pool = await create_pool(
        settings.database_url,
        statement_cache_size=0 if settings.is_neon_like else 100,
    )
    docs: list[tuple[str, str]] = []
    for doc_id in doc_ids:
        rec = await pool.fetchrow(
            "SELECT doc_id, raw_text FROM documents WHERE doc_id = $1", doc_id
        )
        if rec:
            docs.append((rec["doc_id"], rec["raw_text"]))
    await pool.close()

    print(f"对拍 {len(items)} 道多跳题，涉及 {len(docs)} 篇文档，共 "
          f"{sum(len(t) for _, t in docs):,} 字")

    adapter = LightRAGAdapter(settings, working_dir, mode="mix")
    t0 = time.perf_counter()
    inserted = await adapter.insert_documents(docs)
    build_s = round(time.perf_counter() - t0, 1)
    print(f"LightRAG 建图/写入：本次写入 {inserted} 篇，耗时 {build_s}s")

    # 建图期间不握 Neon 连接（可能几分钟），建完再重连
    pool = await create_pool(
        settings.database_url,
        statement_cache_size=0 if settings.is_neon_like else 100,
    )

    # E5 对照：同一批问题跑 E5 的检索 + 重排 + 上下文组装
    cfg = load_config(DEFAULT_CONFIG_DIR / "e5_domain_router.yaml")
    embedder = build_embedder(settings)
    reranker = build_reranker(settings)
    base = build_retriever(cfg, pool, embedder)
    e5_retrieve = apply_retrieval_wrappers(cfg, base, settings)

    report_items: list[dict] = []
    for row in items:
        qid = row["qid"]
        question = row.get("question_en") or row.get("question")
        evidences = row.get("gold_evidences", [])
        golds = to_gold_spans(evidences)

        e6_context, e6_query_s = await adapter.timed_query_context(question)
        e6_cov = quote_coverage(e6_context, golds, evidences)

        e5_start = time.perf_counter()
        chunks = await e5_retrieve(question, top_k=cfg.retrieval.candidate_top_k)
        chunks = await reranker(question, chunks, cfg.rerank.top_n)
        blocks = build_context(
            chunks,
            max_tokens=cfg.context.max_tokens,
            dedup_parent=cfg.context.dedup_parent,
            annotate_version_status=cfg.context.annotate_version_status,
        )
        e5_context = "\n".join(b.text for b in blocks)
        e5_s = round(time.perf_counter() - e5_start, 3)
        e5_cov = quote_coverage(e5_context, golds, evidences)
        e5_metrics = retrieval_metrics(chunks, golds, k=10)

        entry = {
            "qid": qid,
            "question": question,
            "e5": {
                "quote_coverage": e5_cov,
                "latency_s": e5_s,
                "recall_at_10": round(e5_metrics.recall_at_k, 4),
                "full_recall": round(e5_metrics.full_recall_at_k, 4),
            },
            "e6": {
                "quote_coverage": e6_cov,
                "latency_s": e6_query_s,
                "context_chars": len(e6_context),
            },
            "e6_context_head": e6_context[:400],
        }
        report_items.append(entry)
        print(
            f"  {qid:<30} E5 覆盖 {e5_cov['coverage']:.2f} ({e5_s:.2f}s)"
            f"  |  E6 覆盖 {e6_cov['coverage']:.2f} ({e6_query_s:.2f}s)"
        )

    def avg(key: str, side: str) -> float:
        vals: list[float] = []
        for it in report_items:
            value = it[side][key]
            if isinstance(value, dict):
                value = value.get("coverage", 0.0)
            vals.append(float(value))
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    summary = {
        "subset": qids,
        "docs": doc_ids,
        "total_docs_chars": sum(len(t) for _, t in docs),
        "build_inserted": inserted,
        "build_seconds": build_s,
        "e5": {
            "mean_quote_coverage": avg("quote_coverage", "e5"),
            "mean_latency_s": avg("latency_s", "e5"),
        },
        "e6": {
            "mean_quote_coverage": avg("quote_coverage", "e6"),
            "mean_latency_s": avg("latency_s", "e6"),
        },
        "items": report_items,
    }
    out = EVAL_ROOT / "reports" / "e6_lightrag_compare.json"
    write_json(out, summary)
    print(
        f"\n汇总：E5 引文覆盖 {summary['e5']['mean_quote_coverage']:.3f}，"
        f"平均 {summary['e5']['mean_latency_s']:.2f}s | "
        f"E6 引文覆盖 {summary['e6']['mean_quote_coverage']:.3f}，"
        f"平均 {summary['e6']['mean_latency_s']:.2f}s"
    )
    print(f"报告：{out}")
    await pool.close()


def cli(
    questions: str = typer.Option("", help="逗号分隔的 qid；留空用默认核心子集"),
    working_dir: str = typer.Option("data/lightrag", help="LightRAG 工作目录"),
    reset: bool = typer.Option(False, "--reset", help="清空 LightRAG 工作目录重建"),
) -> None:
    asyncio.run(main(questions, working_dir, reset))


if __name__ == "__main__":
    typer.run(cli)
