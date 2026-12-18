"""评测指标：只依赖 span 坐标，不依赖 chunk_id。

为什么不能用 chunk_id 判命中（坑 #2 的延续）：
chunk_id 由切分策略生成，E0 的 `fixed_512` 与 E1 的 `parent_child` 会切出完全不同的
chunk_id。若按 chunk_id 判命中，E0 与 E1 的分数无法比较——切分一变，"命中"的定义就变了。
所以 gold 证据锚定在 `raw_text` 的 `(doc_id, span_start, span_end)`，
命中定义为「检索到的 chunk 覆盖了该区间的一部分」。

覆盖阈值是个折中，必须显式记录：
- 要求 100% 包含 → 切分恰好切断一句时，正确答案被判为未命中，冤枉好策略；
- 阈值太低 → 一个 3000 字的父块顺带盖住 gold 也算命中，分数虚高。
默认 0.5（gold 至少有一半落在 chunk 内），并在结果里同时给出覆盖度分布，
便于解释「为什么 E1 的召回比 E0 高」。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

DEFAULT_MIN_COVERAGE = 0.5


class SpanLike(Protocol):
    """检索结果的最小形状。故意不写 RetrievedChunk，便于单测用假对象。"""

    doc_id: str
    span_start: int
    span_end: int


@dataclass(frozen=True, slots=True)
class GoldSpan:
    doc_id: str
    start: int
    end: int

    @property
    def length(self) -> int:
        return max(self.end - self.start, 1)


def to_gold_spans(evidences: Sequence[object]) -> list[GoldSpan]:
    """把 EvalEvidence（或同等形状的 dict）转成纯坐标。"""
    spans: list[GoldSpan] = []
    for ev in evidences:
        if isinstance(ev, dict):
            spans.append(
                GoldSpan(doc_id=ev["doc_id"], start=int(ev["span_start"]), end=int(ev["span_end"]))
            )
        else:
            spans.append(
                GoldSpan(
                    doc_id=ev.doc_id,
                    start=int(ev.span_start),
                    end=int(ev.span_end),
                )
            )
    return spans


def overlap_ratio(gold: GoldSpan, chunk_start: int, chunk_end: int) -> float:
    """gold 区间有多大比例被 chunk 覆盖。跨文档恒为 0。"""
    inter = max(0, min(gold.end, chunk_end) - max(gold.start, chunk_start))
    return inter / gold.length


def covers(gold: GoldSpan, chunk: SpanLike, min_coverage: float = DEFAULT_MIN_COVERAGE) -> bool:
    if chunk.doc_id != gold.doc_id:
        return False
    return overlap_ratio(gold, chunk.span_start, chunk.span_end) >= min_coverage


@dataclass(slots=True)
class RetrievalMetrics:
    """单条题目的检索指标。可答、无 gold 的题不产生这个对象。"""

    recall_at_k: float = 0.0  # 被覆盖的 gold 占比（多证据题给部分分）
    hit_at_k: float = 0.0  # 至少覆盖一条 gold
    full_recall_at_k: float = 0.0  # 覆盖全部 gold（多跳题真正关心的）
    mrr_at_k: float = 0.0  # 第一条命中的倒数排名
    ndcg_at_k: float = 0.0
    # 文档级：只看「有没有检索到 gold 所在的文档」，与块长无关。
    # 块越长越容易覆盖 gold，跨切分策略比较时 block 级召回会被块长带偏；
    # 文档级召回没有这个问题，多跳题尤其应该看它。
    doc_recall_at_k: float = 0.0
    doc_hit_at_k: float = 0.0
    doc_full_recall_at_k: float = 0.0
    first_hit_rank: int | None = None
    best_coverage: float = 0.0
    covered: int = 0
    total_gold: int = 0

    def as_dict(self) -> dict[str, float | int | None]:
        return {
            "recall_at_k": round(self.recall_at_k, 4),
            "hit_at_k": round(self.hit_at_k, 4),
            "full_recall_at_k": round(self.full_recall_at_k, 4),
            "mrr_at_k": round(self.mrr_at_k, 4),
            "ndcg_at_k": round(self.ndcg_at_k, 4),
            "doc_recall_at_k": round(self.doc_recall_at_k, 4),
            "doc_hit_at_k": round(self.doc_hit_at_k, 4),
            "doc_full_recall_at_k": round(self.doc_full_recall_at_k, 4),
            "first_hit_rank": self.first_hit_rank,
            "best_coverage": round(self.best_coverage, 3),
            "covered": self.covered,
            "total_gold": self.total_gold,
        }


def retrieval_metrics(
    chunks: Sequence[SpanLike],
    golds: Sequence[GoldSpan],
    *,
    k: int,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
) -> RetrievalMetrics:
    """按前 k 条检索结果计算指标。

    同一主题的多个 chunk 可能都覆盖同一条 gold（父子块、重叠窗口），
    所以 nDCG 的增益按「首次覆盖某条 gold」计，避免重复计数把分数刷高。
    """
    if not golds or k <= 0:
        return RetrievalMetrics(total_gold=len(golds))

    top = list(chunks[:k])
    covered_idx: set[int] = set()
    covered_docs: set[str] = set()
    gold_docs = {g.doc_id for g in golds}
    gains: list[float] = []
    first_rank: int | None = None
    best_coverage = 0.0

    for rank, chunk in enumerate(top, start=1):
        if chunk.doc_id in gold_docs:
            covered_docs.add(chunk.doc_id)
        newly = [
            i
            for i, gold in enumerate(golds)
            if i not in covered_idx
            and chunk.doc_id == gold.doc_id
            and overlap_ratio(gold, chunk.span_start, chunk.span_end) >= min_coverage
        ]
        for gold in golds:
            if chunk.doc_id == gold.doc_id:
                best_coverage = max(
                    best_coverage, overlap_ratio(gold, chunk.span_start, chunk.span_end)
                )

        if newly:
            covered_idx.update(newly)
            if first_rank is None:
                first_rank = rank
            gains.append(1.0)
        else:
            gains.append(0.0)

    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal_n = min(len(golds), k)
    idcg = sum(1 / math.log2(i + 2) for i in range(ideal_n))

    covered = len(covered_idx)
    return RetrievalMetrics(
        recall_at_k=covered / len(golds),
        hit_at_k=1.0 if covered else 0.0,
        full_recall_at_k=1.0 if covered == len(golds) else 0.0,
        mrr_at_k=(1.0 / first_rank) if first_rank else 0.0,
        ndcg_at_k=(dcg / idcg) if idcg > 0 else 0.0,
        doc_recall_at_k=len(covered_docs) / len(gold_docs),
        doc_hit_at_k=1.0 if covered_docs else 0.0,
        doc_full_recall_at_k=1.0 if covered_docs == gold_docs else 0.0,
        first_hit_rank=first_rank,
        best_coverage=best_coverage,
        covered=covered,
        total_gold=len(golds),
    )


# ---------------------------------------------------------------- 汇总


@dataclass(slots=True)
class ItemOutcome:
    qid: str
    category: str
    answerable: bool
    status: str
    metrics: RetrievalMetrics | None
    # 按配置实际投喂深度（candidate_top_k）算的召回，只用于回答
    # 「naive top-3 能拿到多少」，不参与跨配置比较
    metrics_ctx: RetrievalMetrics | None = None
    # 重排分数与拒答阈值：只有 E3+ 才有；用于阈值扫描与拒绝准确率
    best_rerank_score: float | None = None
    latency_ms: float = 0.0
    cost_rmb: float = 0.0
    error: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def refused(self) -> bool:
        return self.status == "NO_EVIDENCE"

    @property
    def answered(self) -> bool:
        # 检索-only 评测里状态是 RETRIEVED（没有走生成）；把它算作「回答了」，
        # 否则 answered_rate 在 E0–E2 报告里全是 0，看起来像全部失败
        return self.status in {"ANSWERED", "RETRIEVED"}


_METRIC_KEYS = (
    "recall_at_k",
    "hit_at_k",
    "full_recall_at_k",
    "mrr_at_k",
    "ndcg_at_k",
    "doc_recall_at_k",
    "doc_hit_at_k",
    "doc_full_recall_at_k",
)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


@dataclass(slots=True)
class CategorySummary:
    category: str
    n_answerable: int
    n_unanswerable: int
    metrics: dict[str, float]
    answered_rate: float
    refused_rate: float
    mean_latency_ms: float
    mean_cost_rmb: float

    def as_dict(self) -> dict[str, object]:
        return {
            "category": self.category,
            "n_answerable": self.n_answerable,
            "n_unanswerable": self.n_unanswerable,
            "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
            "answered_rate": round(self.answered_rate, 4),
            "refused_rate": round(self.refused_rate, 4),
            "mean_latency_ms": round(self.mean_latency_ms, 1),
            "mean_cost_rmb": round(self.mean_cost_rmb, 6),
        }


def summarize(outcomes: Sequence[ItemOutcome]) -> list[CategorySummary]:
    """按类别汇总。

    两类题的分母必须分开：
    - 可答题（answerable=True）算检索指标；
    - 应拒答题没有 gold，算拒答行为，不能混进召回率分母——混进去会让
      「召回率」变成「召回率 × 可答比例」，看起来像模型变差。
    """
    by_cat: dict[str, list[ItemOutcome]] = {}
    for outcome in outcomes:
        by_cat.setdefault(outcome.category, []).append(outcome)

    summaries: list[CategorySummary] = []
    for category in sorted(by_cat):
        rows = by_cat[category]
        answerable = [r for r in rows if r.answerable]
        unanswerable = [r for r in rows if not r.answerable]

        metrics: dict[str, float] = {}
        scored = [r for r in answerable if r.metrics is not None]
        for key in _METRIC_KEYS:
            metrics[key] = _mean([float(getattr(r.metrics, key)) for r in scored])

        # 投喂深度口径：回答「naive top-3 的召回是多少」，不参与跨配置比较
        ctx_scored = [r for r in answerable if r.metrics_ctx is not None]
        if ctx_scored:
            metrics["ctx_recall_at_k"] = _mean(
                [float(r.metrics_ctx.recall_at_k) for r in ctx_scored]
            )

        summaries.append(
            CategorySummary(
                category=category,
                n_answerable=len(answerable),
                n_unanswerable=len(unanswerable),
                metrics=metrics,
                answered_rate=_mean([1.0 if r.answered else 0.0 for r in answerable]),
                # 应拒答题里「正确拒答」的比例；没有应拒答题时为 0
                refused_rate=_mean([1.0 if r.refused else 0.0 for r in unanswerable]),
                mean_latency_ms=_mean([r.latency_ms for r in rows]),
                mean_cost_rmb=_mean([r.cost_rmb for r in rows]),
            )
        )
    return summaries


def overall(
    summaries: Sequence[CategorySummary], outcomes: Sequence[ItemOutcome]
) -> dict[str, object]:
    """给出 micro 与 macro 两个口径。

    macro（各类别等权）不会被 single_hop 的条数淹没，适合回答
    「这个检索策略整体好不好」；micro（按题目加权）适合回答「在这套测试集上
    用户实际体验如何」。两个都报，避免只挑好看的那个。
    """
    scored = [o for o in outcomes if o.answerable and o.metrics is not None]

    micro = {
        key: round(_mean([float(getattr(o.metrics, key)) for o in scored]), 4)
        for key in _METRIC_KEYS
    }
    macro = {
        key: round(_mean([s.metrics[key] for s in summaries if s.n_answerable > 0]), 4)
        for key in _METRIC_KEYS
    }
    ctx = [o for o in scored if o.metrics_ctx is not None]
    if ctx:
        micro["ctx_recall_at_k"] = round(
            _mean([float(o.metrics_ctx.recall_at_k) for o in ctx]), 4
        )

    answerable = [o for o in outcomes if o.answerable]
    unanswerable = [o for o in outcomes if not o.answerable]

    return {
        "n_items": len(outcomes),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "micro": micro,
        "macro": macro,
        "answered_rate": round(_mean([1.0 if o.answered else 0.0 for o in answerable]), 4),
        "refused_rate_unanswerable": (
            round(_mean([1.0 if o.refused else 0.0 for o in unanswerable]), 4)
            if unanswerable
            else None
        ),
        "mean_latency_ms": round(_mean([o.latency_ms for o in outcomes]), 1),
        "mean_cost_rmb": round(_mean([o.cost_rmb for o in outcomes]), 6),
        "errors": sum(1 for o in outcomes if o.error),
    }


def refusal_report(outcomes: Sequence[ItemOutcome], *, gate_enabled: bool) -> dict[str, object]:
    """拒答能力只在「配置里真的有拒答门控」时才有意义。

    E0/E1/E2 没有 rerank，也没有门控；此时未命中任何依据的问题一样会拿到
    top-3 上下文，必然不拒答。把这种结构性的 0% 报成「拒答能力差」是错的，
    这里显式标记 `applicable=false`，避免报告误导读者（也避免自己骗自己）。
    """
    unanswerable = [o for o in outcomes if not o.answerable]
    answerable = [o for o in outcomes if o.answerable]

    if not gate_enabled:
        return {
            "applicable": False,
            "reason": "该配置未开启拒答门控（gate.enable_refusal_gate=false），"
            "应拒答题必然全部回答；这类配置只报告检索指标",
            "n_unanswerable": len(unanswerable),
        }

    if not unanswerable:
        # 没有应拒答题就无法计算拒答准确率；标成不适用而不是 applicable=True 缺字段，
        # 否则报告消费方（如 print_table）会 KeyError
        return {"applicable": False, "reason": "测试集里没有应拒答题", "n_unanswerable": 0}

    correctly_refused = sum(1 for o in unanswerable if o.refused)
    false_answers = sum(1 for o in unanswerable if o.answered)
    degraded = sum(1 for o in unanswerable if o.status == "DEGRADED_ERROR")

    return {
        "applicable": True,
        "n_unanswerable": len(unanswerable),
        "refusal_accuracy": round(correctly_refused / len(unanswerable), 4),
        "false_answer_rate": round(false_answers / len(unanswerable), 4),
        "degraded_rate": round(degraded / len(unanswerable), 4),
        # 可答题被误拒的比例：过度保守同样是有害的
        "over_refusal_rate": (
            round(_mean([1.0 if o.refused else 0.0 for o in answerable]), 4)
            if answerable
            else None
        ),
    }


def _pct(report: dict[str, object], group: str, key: str) -> float | None:
    block = report.get(group)
    if not isinstance(block, dict):
        return None
    value = block.get(key)
    return float(value) if isinstance(value, (int, float)) else None


def compare_reports(
    baseline: dict[str, object],
    current: dict[str, object],
    *,
    max_recall_drop_pp: float = 1.5,
    max_hallucination_rise_pp: float = 1.5,
    max_refusal_drop_pp: float = 3.0,
) -> list[dict[str, object]]:
    """回归门：与基线比较，超阈值就判定回归。

    只比较同一批题、同一 k 下的指标；口径不同的报告直接拒绝比较，
    否则「E0 的 recall@3」会被拿去和「E3 的 recall@10」对比，得出荒唐结论。
    """
    problems: list[dict[str, object]] = []

    if baseline.get("k") != current.get("k"):
        return [
            {
                "kind": "incomparable",
                "detail": f"k 不一致：基线 {baseline.get('k')} / 当前 {current.get('k')}",
            }
        ]

    base_ids = set(baseline.get("qids") or [])
    cur_ids = set(current.get("qids") or [])
    if base_ids and cur_ids and base_ids != cur_ids:
        return [
            {
                "kind": "incomparable",
                "detail": f"题目集合不一致：仅基线 {len(base_ids - cur_ids)} 条，"
                f"仅当前 {len(cur_ids - base_ids)} 条",
            }
        ]

    for key in ("recall_at_k", "mrr_at_k", "ndcg_at_k", "full_recall_at_k"):
        before = _pct(baseline, "micro", key)
        after = _pct(current, "micro", key)
        if before is None or after is None:
            continue
        drop_pp = (before - after) * 100
        if drop_pp > max_recall_drop_pp:
            problems.append(
                {
                    "kind": "regression",
                    "metric": f"micro.{key}",
                    "before": round(before, 4),
                    "after": round(after, 4),
                    "delta_pp": round(-drop_pp, 2),
                }
            )

    base_refusal = baseline.get("refusal")
    cur_refusal = current.get("refusal")
    if isinstance(base_refusal, dict) and isinstance(cur_refusal, dict):
        if base_refusal.get("applicable") and cur_refusal.get("applicable"):
            before = base_refusal.get("refusal_accuracy")
            after = cur_refusal.get("refusal_accuracy")
            if isinstance(before, (int, float)) and isinstance(after, (int, float)):
                drop_pp = (float(before) - float(after)) * 100
                if drop_pp > max_refusal_drop_pp:
                    problems.append(
                        {
                            "kind": "regression",
                            "metric": "refusal.refusal_accuracy",
                            "before": round(float(before), 4),
                            "after": round(float(after), 4),
                            "delta_pp": round(-drop_pp, 2),
                        }
                    )
            false_before = base_refusal.get("false_answer_rate")
            false_after = cur_refusal.get("false_answer_rate")
            if isinstance(false_before, (int, float)) and isinstance(false_after, (int, float)):
                rise_pp = (float(false_after) - float(false_before)) * 100
                if rise_pp > max_hallucination_rise_pp:
                    problems.append(
                        {
                            "kind": "regression",
                            "metric": "refusal.false_answer_rate",
                            "before": round(float(false_before), 4),
                            "after": round(float(false_after), 4),
                            "delta_pp": round(rise_pp, 2),
                        }
                    )
    return problems
