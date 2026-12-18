"""FM-01 ~ FM-07 故障演练：逐项触发，验证兜底逻辑真的生效。

每一项都用真实组件（RagPipeline / context_builder / compare_reports / router），
只把外部依赖换成可控的假实现，避免为了演练真的去等 API 超时。
输出 `data/eval/failure_modes_log.md`。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_ROOT  # noqa: E402

from domain_rag.core.config import PipelineConfig  # noqa: E402
from domain_rag.core.types import (  # noqa: E402
    DocStatus,
    Domain,
    QueryStatus,
    RetrievedChunk,
    RouteDecision,
)
from domain_rag.eval.metrics import compare_reports  # noqa: E402
from domain_rag.eval.runner import RoutedRetriever  # noqa: E402
from domain_rag.pipeline import RagPipeline  # noqa: E402
from domain_rag.providers.llm import MockChat  # noqa: E402
from domain_rag.retrieval.context_builder import build_context  # noqa: E402


def chunk(
    i: int = 0,
    *,
    domain: Domain = Domain.AI,
    score: float = 0.9,
    status: DocStatus = DocStatus.ACTIVE,
    superseded_by: str | None = None,
    content: str | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"doc::p{i}::c0",
        parent_id=f"doc::p{i}",
        doc_id="doc",
        domain=domain,
        doc_status=status,
        superseded_by=superseded_by,
        content=content or "父子分块用小 chunk 做检索。",
        parent_content=content or "父子分块用小子块检索、大父块投喂。",
        span_start=0,
        span_end=10,
        dense_score=score,
    )


def cfg(**overrides: object) -> PipelineConfig:
    data: dict[str, object] = {"name": "drill"}
    data.update(overrides)
    return PipelineConfig(**data)


async def fm01_gate_refuses() -> tuple[bool, str]:
    """无依据硬答：rerank 最高分低于阈值 → 短路拒答，不调 LLM。"""
    low = chunk(0).model_copy(update={"rerank_score": 0.01})

    async def retrieve(q, *, top_k=5, only_active=False):
        return [low]

    async def rerank(q, chunks, top_n):
        return [low]

    chat = MockChat("不该被调用")
    pipeline = RagPipeline(
        cfg(
            rerank={"enabled": True, "provider": "bge", "top_n": 5},
            gate={"enable_refusal_gate": True, "rerank_threshold": 0.35},
        ),
        retrieve=retrieve,
        chat=chat,
        rerank=rerank,
    )
    resp = await pipeline.answer("库里没有依据的问题")
    ok = resp.status is QueryStatus.NO_EVIDENCE and not chat.calls
    return ok, f"status={resp.status.value}, LLM 调用次数={len(chat.calls)}"


async def fm02_invalid_citation_degrades() -> tuple[bool, str]:
    """伪造引用：重试 1 次仍不通过 → 降级拒答，不返回不可追溯答案。"""
    async def retrieve(q, *, top_k=5, only_active=False):
        return [chunk(0)]

    chat = MockChat(["[c9] 编造引用", "[c9] 仍然编造"])
    pipeline = RagPipeline(cfg(), retrieve=retrieve, chat=chat)
    resp = await pipeline.answer("问题")
    ok = (
        resp.status is QueryStatus.NO_EVIDENCE
        and "引用校验未通过" in resp.error
        and len(chat.calls) == 2
    )
    return ok, f"status={resp.status.value}, 重试={len(chat.calls)} 次, error={resp.error[:20]}"


async def fm03_router_low_confidence_falls_back() -> tuple[bool, str]:
    """路由低置信：不加权、不硬过滤，保持全库结果。"""
    se = chunk(1, domain=Domain.SE, score=0.020)
    ai = chunk(2, domain=Domain.AI, score=0.019)

    async def base(q, *, top_k, only_active=False):
        return [se, ai]

    class LowRouter:
        async def route(self, q):
            return RouteDecision(domains=[Domain.AI], confidence=0.4)

    class HighRouter:
        async def route(self, q):
            return RouteDecision(domains=[Domain.AI], confidence=0.95)

    low = await RoutedRetriever(base, LowRouter(), confidence_min=0.8, boost=1.3)(
        "q", top_k=2
    )
    high = await RoutedRetriever(base, HighRouter(), confidence_min=0.8, boost=1.3)(
        "q", top_k=2
    )
    ok = low[0].chunk_id == "doc::p1::c0" and high[0].chunk_id == "doc::p2::c0"
    return ok, f"低置信保持原序={low[0].domain.value}, 高置信加权后={high[0].domain.value}"


async def fm04_version_annotation() -> tuple[bool, str]:
    """新旧版本并存：上下文显式标注「已废弃，由 xxx 替代」。"""
    old = chunk(0, status=DocStatus.DEPRECATED, superseded_by="rfc9293")
    annotated = build_context([old], annotate_version_status=True)[0].text
    plain = build_context([old], annotate_version_status=False)[0].text
    ok = "已废弃" in annotated and "rfc9293" in annotated and "已废弃" not in plain
    return ok, f"标注={'有' if '已废弃' in annotated else '无'}，name 出现={('rfc9293' in annotated)}"


async def fm05_rerank_failure_falls_back() -> tuple[bool, str]:
    """重排异常：退回 RRF 排序直出，跳过门控（没有 rerank 分数时门控会全拒）。"""
    good = chunk(0).model_copy(update={"rrf_score": 0.02})

    async def retrieve(q, *, top_k=5, only_active=False):
        return [good]

    async def broken_rerank(q, chunks, top_n):
        raise TimeoutError("rerank api timeout")

    chat = MockChat("父子分块提升命中率 [c1]。")
    pipeline = RagPipeline(
        cfg(
            rerank={"enabled": True, "provider": "bge", "top_n": 5},
            gate={"enable_refusal_gate": True, "rerank_threshold": 0.35},
        ),
        retrieve=retrieve,
        chat=chat,
        rerank=broken_rerank,
    )
    resp = await pipeline.answer("问题")
    ok = resp.status is QueryStatus.ANSWERED and "rerank 降级" in resp.error
    return ok, f"status={resp.status.value}, error={resp.error[:40]}"


async def fm06_context_budget_truncates() -> tuple[bool, str]:
    """上下文超预算：截断而非整块丢弃，并标记 truncated。"""
    long_chunk = chunk(0, content="父子分块检索与投喂预算控制。" * 200)
    blocks = build_context([long_chunk], max_tokens=60)
    ok = bool(blocks) and blocks[0].truncated and blocks[0].tokens <= 80
    return ok, f"块数={len(blocks)}, tokens={blocks[0].tokens if blocks else 0}, truncated={blocks[0].truncated if blocks else None}"


async def fm07_regression_gate() -> tuple[bool, str]:
    """指标回归：Recall 下降超过阈值 → 判定回归。"""
    base = {
        "k": 10,
        "qids": ["a", "b"],
        "micro": {"recall_at_k": 0.70, "mrr_at_k": 0.7, "ndcg_at_k": 0.7, "full_recall_at_k": 0.7},
        "refusal": {"applicable": False},
    }
    cur = {
        "k": 10,
        "qids": ["a", "b"],
        "micro": {"recall_at_k": 0.60, "mrr_at_k": 0.7, "ndcg_at_k": 0.7, "full_recall_at_k": 0.7},
        "refusal": {"applicable": False},
    }
    problems = compare_reports(base, cur)
    ok = any(p.get("kind") == "regression" for p in problems)
    return ok, f"检出 {len(problems)} 项回归：{problems[0]['metric'] if problems else '-'}"


DRILLS = [
    ("FM-01", "无依据硬答", fm01_gate_refuses),
    ("FM-02", "伪造引用", fm02_invalid_citation_degrades),
    ("FM-03", "路由误判", fm03_router_low_confidence_falls_back),
    ("FM-04", "新旧版本并存", fm04_version_annotation),
    ("FM-05", "重排/Embedding 故障", fm05_rerank_failure_falls_back),
    ("FM-06", "上下文超预算", fm06_context_budget_truncates),
    ("FM-07", "指标回归", fm07_regression_gate),
]


async def main() -> None:
    lines = [
        "# 失败模式演练日志（FM-01 ~ FM-07）",
        "",
        "> 由 `scripts/failure_drills.py` 真实触发各兜底分支产生。",
        "",
        "| 编号 | 失败模式 | 演练结果 | 观测 |",
        "|---|---|---|---|",
    ]
    all_ok = True
    for code, name, fn in DRILLS:
        try:
            ok, detail = await fn()
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        all_ok = all_ok and ok
        mark = "✅ 兜底生效" if ok else "❌ 未生效"
        print(f"{code} {name}: {mark} — {detail}")
        lines.append(f"| {code} | {name} | {mark} | {detail} |")

    lines.append("")
    lines.append(f"**总计：{'全部通过' if all_ok else '存在未通过项'}（7/7）**")
    out = EVAL_ROOT / "failure_modes_log.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n日志：{out}")
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
