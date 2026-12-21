"""评测执行器：按配置跑评测集，产出可比较、可回滚的报告。

三条设计约束来自前几轮踩过的坑：

1. **只跑检索，不跑生成（默认）。** E0–E5 的消融变量是检索策略，生成模型一致时
   检索指标已经能回答问题；跑生成既慢又贵，还会把「检索变好」和「模型抖了」混在一起。
   需要端到端数字时再开 `--answer`。
2. **报告必须自带口径。** k、覆盖阈值、配置指纹、语料快照、题目 qid 集合都写进报告。
   没有这些字段的两份报告不能比较——这是 `compare_reports` 拒绝比较的依据。
3. **重复跑取中位数。** 检索本身是确定性的，但 embedding 服务偶发抖动，
   单次结果可能偏低；取中位数避免一次网络抖动被当成策略变差。

语料快照 = `documents` 表里 (doc 数, chunk 数, 内容哈希聚合)。
如果两次实验之间重灌过语料，chunk 边界变了，召回率自然变，那不是策略的功劳。
"""

from __future__ import annotations

import asyncio
import statistics
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from domain_rag.core.config import PipelineConfig
from domain_rag.core.types import DocStatus, Domain, RetrievedChunk
from domain_rag.eval.metrics import (
    DEFAULT_MIN_COVERAGE,
    GoldSpan,
    ItemOutcome,
    RetrievalMetrics,
    compare_reports,
    overall,
    refusal_report,
    retrieval_metrics,
    summarize,
    to_gold_spans,
)

DEFAULT_K = 10


class Retriever(Protocol):
    async def __call__(self, question: str, *, top_k: int) -> list[RetrievedChunk]: ...


# 与 pipeline.RerankFn 同形状：返回按重排分数降序排好的 chunks（带 rerank_score）
RerankFn = Callable[[str, list[RetrievedChunk], int], Awaitable[list[RetrievedChunk]]]
MetadataBoosterFn = Callable[[str, list[RetrievedChunk]], Awaitable[list[RetrievedChunk]]]


# ---------------------------------------------------------------- 语料快照


async def corpus_snapshot(conn) -> dict[str, object]:
    """记录评测所依赖的语料状态，便于判断「数字变化是否来自语料」。"""
    row = await conn.fetchrow(
        """
        SELECT
          (SELECT count(*) FROM documents) AS docs,
          (SELECT count(*) FROM child_chunks) AS chunks,
          (SELECT count(*) FROM documents WHERE status = 'deprecated') AS deprecated,
          (SELECT sum(char_count) FROM documents) AS chars,
          (SELECT md5(string_agg(content_hash, '' ORDER BY doc_id)) FROM documents) AS digest
        """
    )
    return {
        "docs": int(row["docs"] or 0),
        "chunks": int(row["chunks"] or 0),
        "deprecated": int(row["deprecated"] or 0),
        "chars": int(row["chars"] or 0),
        "digest": (row["digest"] or "")[:16],
    }


# ---------------------------------------------------------------- 单条评测


@dataclass(slots=True)
class EvalItemView:
    """只保留评测需要的字段，避免把整个 EvalItem 传进指标层。"""

    qid: str
    category: str
    question: str
    answerable: bool
    gold: list[GoldSpan]


def load_items(path) -> list[EvalItemView]:
    from domain_rag.eval.labeling import load_eval_set

    items: list[EvalItemView] = []
    for raw in load_eval_set(path):
        evidence = raw.get("gold_evidences") or []
        items.append(
            EvalItemView(
                qid=raw["qid"],
                category=raw["category"],
                question=raw.get("question_en") or raw.get("question") or "",
                answerable=bool(raw.get("answerable", True)),
                gold=to_gold_spans(evidence),
            )
        )
    return items


async def eval_one(
    item: EvalItemView,
    retriever: Retriever,
    *,
    k: int,
    min_coverage: float,
    k_ctx: int | None = None,
    rerank_fn: RerankFn | None = None,
    pool_k: int | None = None,
    gate_enabled: bool = False,
    gate_threshold: float = 0.0,
    metadata_booster: MetadataBoosterFn | None = None,
) -> ItemOutcome:
    if not item.question.strip():
        return ItemOutcome(
            qid=item.qid,
            category=item.category,
            answerable=item.answerable,
            status="SKIPPED",
            metrics=None,
            error="题面为空",
        )

    # 检索深度：开了重排时先取 candidate_top_k 个候选交给重排，
    # 否则直接取 k 个。这样 E2（无重排）与 E3（有重排）用的是同一个候选池。
    fetch_k = pool_k if (rerank_fn is not None and pool_k) else k
    try:
        chunks = await retriever(item.question, top_k=fetch_k)
    except Exception as exc:  # noqa: BLE001 - 单条失败不应中断整批评测
        return ItemOutcome(
            qid=item.qid,
            category=item.category,
            answerable=item.answerable,
            status="ERROR",
            metrics=None,
            error=f"{type(exc).__name__}: {exc}",
        )

    best_rerank: float | None = None
    if rerank_fn is not None and chunks:
        try:
            # 传入 len(chunks) 让重排给所有候选打分并排序，评测才能截取 top k；
            # 实际投喂深度（top_n）由 k_ctx 控制，二者不是一回事
            chunks = await rerank_fn(item.question, chunks, len(chunks))
        except Exception as exc:  # noqa: BLE001
            return ItemOutcome(
                qid=item.qid,
                category=item.category,
                answerable=item.answerable,
                status="ERROR",
                metrics=None,
                error=f"rerank {type(exc).__name__}: {exc}",
            )
        scores = [c.rerank_score for c in chunks if c.rerank_score is not None]
        best_rerank = max(scores) if scores else None

    # E7：元数据重排（仅版本/替代类问题）。只调整顺序与补入证据 chunk，
    # 不改 rerank_score，门控仍只看上面的 best_rerank。
    if metadata_booster is not None and chunks:
        try:
            chunks = await metadata_booster(item.question, chunks)
        except Exception as exc:  # noqa: BLE001
            return ItemOutcome(
                qid=item.qid,
                category=item.category,
                answerable=item.answerable,
                status="ERROR",
                metrics=None,
                error=f"metadata_boost {type(exc).__name__}: {exc}",
            )

    # 门控判定：阈值只打在重排分数上（坑 #3）；无重排时门控不成立
    if gate_enabled and rerank_fn is not None:
        passed = best_rerank is not None and best_rerank >= gate_threshold
        status = "ANSWERED" if passed else "NO_EVIDENCE"
    else:
        status = "RETRIEVED"

    if not item.answerable:
        # 应拒答题没有 gold：这里只记录「检索到了什么」与重排最高分，拒答判定在拒答报告里
        return ItemOutcome(
            qid=item.qid,
            category=item.category,
            answerable=False,
            status=status,
            metrics=None,
            best_rerank_score=best_rerank,
        )

    if not item.gold:
        return ItemOutcome(
            qid=item.qid,
            category=item.category,
            answerable=True,
            status="NO_GOLD",
            metrics=None,
            error="可答题缺少 gold 证据",
            best_rerank_score=best_rerank,
        )

    metrics = retrieval_metrics(chunks, item.gold, k=k, min_coverage=min_coverage)
    ctx_metrics = None
    if k_ctx is not None and k_ctx != k:
        ctx_metrics = retrieval_metrics(chunks, item.gold, k=k_ctx, min_coverage=min_coverage)
    return ItemOutcome(
        qid=item.qid,
        category=item.category,
        answerable=True,
        status=status,
        metrics=metrics,
        metrics_ctx=ctx_metrics,
        best_rerank_score=best_rerank,
    )


# ---------------------------------------------------------------- 批量评测


async def evaluate(
    config: PipelineConfig,
    items: Sequence[EvalItemView],
    retriever: Retriever,
    *,
    rerank_fn: RerankFn | None = None,
    metadata_booster: MetadataBoosterFn | None = None,
    k: int = DEFAULT_K,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
    repeats: int = 1,
    snapshot: dict[str, object] | None = None,
    git_commit: str = "",
    concurrency: int = 4,
    item_timeout_s: float = 180.0,
) -> dict[str, object]:
    """跑一遍评测并返回报告字典。

    `repeats` 是给「接了 LLM / 远程 embedding」的场景用的：逐题取指标中位数。
    检索是确定性的，repeats=1 即可，报告里会注明实际用了多少次。
    """
    if config.rerank.enabled and rerank_fn is None:
        raise RuntimeError(
            f"{config.name} 开启了 rerank，但未注入 rerank_fn；"
            "不要静默退化成无重排，那会让 E3 的数字与 E2 完全相同却看不出来"
        )

    # 开了重排时，检索候选池用 candidate_top_k；否则评测深度就是 k
    pool_k = max(k, config.retrieval.candidate_top_k) if config.rerank.enabled else k
    ctx_k = config.rerank.top_n if config.rerank.enabled else config.retrieval.candidate_top_k
    gate_enabled = config.gate.enable_refusal_gate
    gate_threshold = config.gate.rerank_threshold

    runs: list[list[ItemOutcome]] = []
    sem = asyncio.Semaphore(max(1, concurrency))
    done = 0

    async def run_one(item: EvalItemView) -> ItemOutcome:
        nonlocal done
        async with sem:
            try:
                outcome = await asyncio.wait_for(
                    eval_one(
                        item,
                        retriever,
                        k=k,
                        min_coverage=min_coverage,
                        k_ctx=ctx_k,
                        rerank_fn=rerank_fn,
                        pool_k=pool_k,
                        gate_enabled=gate_enabled,
                        gate_threshold=gate_threshold,
                        metadata_booster=metadata_booster,
                    ),
                    timeout=item_timeout_s,
                )
            except TimeoutError:
                outcome = ItemOutcome(
                    qid=item.qid,
                    category=item.category,
                    answerable=item.answerable,
                    status="ERROR",
                    metrics=None,
                    error=f"单条评测超时（>{item_timeout_s:.0f}s）",
                )
            done += 1
            if done % 10 == 0 or done == len(items):
                print(f"  … 已评测 {done}/{len(items)}", flush=True)
            return outcome

    for _ in range(max(repeats, 1)):
        done = 0
        outcomes = list(await asyncio.gather(*(run_one(item) for item in items)))
        runs.append(outcomes)

    outcomes = _median_outcomes(runs)
    summaries = summarize(outcomes)
    report: dict[str, object] = {
        "config_name": config.name,
        "config_fingerprint": config.fingerprint(),
        "k": k,
        "min_coverage": min_coverage,
        "context_depth": ctx_k,
        "chunk_strategy": config.corpus.chunk_strategy,
        "retrieval_mode": config.retrieval.mode,
        "metadata_boost": bool(config.retrieval.metadata_boost),
        "rewrite": {
            "enabled": config.rewrite.enabled,
            "max_queries": config.rewrite.max_queries,
            "model": config.rewrite.model,
        },
        "router": {
            "enabled": config.router.enabled,
            "mode": config.router.mode,
            "model": config.router.model,
            "confidence_min": config.router.confidence_min,
            "boost": config.router.boost,
        },
        "version_annotation": config.context.annotate_version_status,
        "rerank": {
            "enabled": config.rerank.enabled,
            "provider": config.rerank.provider,
            "model": config.rerank.model,
            "top_n": config.rerank.top_n,
        },
        "gate": {
            "enabled": gate_enabled,
            "threshold": gate_threshold if gate_enabled else None,
        },
        "repeats": max(repeats, 1),
        "corpus": snapshot or {},
        "git_commit": git_commit,
        "qids": [o.qid for o in outcomes],
        "overall": overall(summaries, outcomes),
        "by_category": [s.as_dict() for s in summaries],
        "refusal": refusal_report(outcomes, gate_enabled=gate_enabled),
        "items": [_item_row(o, items) for o in outcomes],
    }
    return report


def _median_outcomes(runs: list[list[ItemOutcome]]) -> list[ItemOutcome]:
    """多轮时逐题取中位数，避免一次网络抖动被当成策略退化。"""
    if len(runs) == 1:
        return runs[0]

    merged: list[ItemOutcome] = []
    for index, first in enumerate(runs[0]):
        same = [run[index] for run in runs if index < len(run)]
        metrics_list = [o.metrics for o in same if o.metrics is not None]
        rerank_vals = [o.best_rerank_score for o in same if o.best_rerank_score is not None]
        median_rerank = statistics.median(rerank_vals) if rerank_vals else None
        if not metrics_list:
            if len(same) == 1:
                merged.append(first)
            else:
                merged.append(
                    ItemOutcome(
                        qid=first.qid,
                        category=first.category,
                        answerable=first.answerable,
                        status=first.status,
                        metrics=None,
                        best_rerank_score=median_rerank,
                        error=first.error,
                    )
                )
            continue

        def mid(key: str, rows: list = metrics_list) -> float:
            return statistics.median(float(getattr(m, key)) for m in rows)

        base = metrics_list[0]
        merged.append(
            ItemOutcome(
                qid=first.qid,
                category=first.category,
                answerable=first.answerable,
                status=first.status,
                metrics=RetrievalMetrics(
                    recall_at_k=mid("recall_at_k"),
                    hit_at_k=mid("hit_at_k"),
                    full_recall_at_k=mid("full_recall_at_k"),
                    mrr_at_k=mid("mrr_at_k"),
                    ndcg_at_k=mid("ndcg_at_k"),
                    doc_recall_at_k=mid("doc_recall_at_k"),
                    doc_hit_at_k=mid("doc_hit_at_k"),
                    doc_full_recall_at_k=mid("doc_full_recall_at_k"),
                    first_hit_rank=base.first_hit_rank,
                    best_coverage=mid("best_coverage"),
                    covered=base.covered,
                    total_gold=base.total_gold,
                ),
                latency_ms=statistics.median(o.latency_ms for o in same),
                cost_rmb=statistics.median(o.cost_rmb for o in same),
                error=first.error,
                metrics_ctx=first.metrics_ctx,
                best_rerank_score=median_rerank,
            )
        )
    return merged


def _item_row(outcome: ItemOutcome, items: Sequence[EvalItemView]) -> dict[str, object]:
    golds = next((i.gold for i in items if i.qid == outcome.qid), [])
    row: dict[str, object] = {
        "qid": outcome.qid,
        "category": outcome.category,
        "answerable": outcome.answerable,
        "status": outcome.status,
        "gold_docs": [g.doc_id for g in golds],
        "gold_count": len(golds),
    }
    if outcome.metrics is not None:
        row.update(outcome.metrics.as_dict())
    if outcome.best_rerank_score is not None:
        row["best_rerank_score"] = round(outcome.best_rerank_score, 6)
    if outcome.error:
        row["error"] = outcome.error
    return row


# ---------------------------------------------------------------- 报告落盘与对比


def gate_against_baseline(
    current: dict[str, object],
    baseline: dict[str, object] | None,
    config: PipelineConfig,
) -> dict[str, object]:
    """按配置里的阈值判断是否回归。

    没有基线时明确返回 `no_baseline`，而不是假装通过——
    「第一次跑当然没有回归」和「验证过没有回归」是两件事。
    """
    if baseline is None:
        return {"status": "no_baseline", "problems": []}

    problems = compare_reports(
        baseline,
        current,
        max_recall_drop_pp=config.eval.max_recall_drop_pp,
        max_hallucination_rise_pp=config.eval.max_hallucination_rise_pp,
        max_refusal_drop_pp=config.eval.max_refusal_drop_pp,
    )
    if any(p["kind"] == "incomparable" for p in problems):
        return {"status": "incomparable", "problems": problems}
    if problems:
        return {"status": "regressed", "problems": problems}
    return {"status": "ok", "problems": []}


async def run_config(
    config: PipelineConfig,
    *,
    eval_set_path,
    retriever: Retriever,
    conn=None,
    k: int | None = None,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
    repeats: int | None = None,
    git_commit: str = "",
) -> dict[str, object]:
    items = load_items(eval_set_path)
    snapshot = await corpus_snapshot(conn) if conn is not None else None
    return await evaluate(
        config,
        items,
        retriever,
        k=k or _default_k(config),
        min_coverage=min_coverage,
        repeats=repeats or config.eval.repeats,
        snapshot=snapshot,
        git_commit=git_commit,
    )


def _default_k(config: PipelineConfig) -> int:
    """跨配置比较必须用同一个 K。

    E0 的 `dense_top_k=3` 是「喂给 LLM 几条」，不是「检索多深」。若各配置按自己的
    top_k 算 recall，`recall@3` 与 `recall@5` 的含义不同，E1 变好可能只是因为多拿了
    两条——这正是单变量消融最容易犯的错。所以统一在 DEFAULT_K 上测检索质量，
    投喂深度另存 `ctx_recall_at_k`。
    """
    return DEFAULT_K


# ---------------------------------------------------------------- 组装检索器


class DenseRetriever:
    def __init__(self, pool, embedder, *, chunk_strategy: str) -> None:
        self._pool = pool
        self._embedder = embedder
        self._strategy = chunk_strategy

    async def __call__(
        self, question: str, *, top_k: int, only_active: bool = False
    ) -> list[RetrievedChunk]:
        from domain_rag.retrieval.pg_retriever import dense_search

        async with self._pool.acquire() as conn:
            return await dense_search(
                conn,
                self._embedder,
                question,
                top_k=top_k,
                chunk_strategy=self._strategy,
                only_active=only_active,
            )


class HybridRetriever:
    """dense + BM25 的 RRF 融合。

    RRF 只用名次不用分数，所以不需要把余弦相似度和 ts_rank 归一化到同一量纲——
    这正是不用加权求和的理由（两者量纲不可比，加权系数只能靠拍脑袋）。
    """

    def __init__(
        self,
        pool,
        embedder,
        *,
        chunk_strategy: str,
        dense_top_k: int,
        bm25_top_k: int,
        rrf_k: int = 60,
    ) -> None:
        self._pool = pool
        self._embedder = embedder
        self._strategy = chunk_strategy
        self._dense_top_k = dense_top_k
        self._bm25_top_k = bm25_top_k
        self._rrf_k = rrf_k

    async def __call__(
        self, question: str, *, top_k: int, only_active: bool = False
    ) -> list[RetrievedChunk]:
        from domain_rag.retrieval.lexical import lexical_search
        from domain_rag.retrieval.pg_retriever import dense_search

        async with self._pool.acquire() as conn:
            dense = await dense_search(
                conn,
                self._embedder,
                question,
                top_k=self._dense_top_k,
                chunk_strategy=self._strategy,
                only_active=only_active,
            )
            lexical = await lexical_search(
                conn,
                question,
                top_k=self._bm25_top_k,
                chunk_strategy=self._strategy,
                only_active=only_active,
            )

        scores: dict[str, float] = {}
        by_id: dict[str, RetrievedChunk] = {}

        for rank, chunk in enumerate(dense, start=1):
            by_id.setdefault(chunk.chunk_id, chunk)
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (self._rrf_k + rank)

        included: set[str] = set(by_id)
        for rank, hit in enumerate(lexical, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (self._rrf_k + rank)
            if hit.chunk_id in included:
                continue
            # BM25 独有的结果也要能进最终列表，否则混合检索退化成"给 dense 重排"
            by_id[hit.chunk_id] = RetrievedChunk(
                chunk_id=hit.chunk_id,
                parent_id=hit.parent_id,
                doc_id=hit.doc_id,
                domain=Domain(hit.domain),
                doc_status=DocStatus(hit.doc_status),
                doc_version=hit.doc_version,
                superseded_by=hit.superseded_by,
                heading_path=hit.heading_path,
                content=hit.content,
                span_start=hit.span_start,
                span_end=hit.span_end,
                bm25_score=hit.score,
            )
            included.add(hit.chunk_id)

        merged = [
            by_id[cid].model_copy(update={"rrf_score": score}) for cid, score in scores.items()
        ]
        merged.sort(key=lambda c: c.rrf_score or 0.0, reverse=True)
        return merged[:top_k]


def build_retriever(config: PipelineConfig, pool, embedder) -> Retriever:
    """按配置装配检索器；不支持的模式直接报错，不静默退化成 dense。"""
    strategy = config.corpus.chunk_strategy
    mode = config.retrieval.mode

    if mode == "dense":
        return DenseRetriever(pool, embedder, chunk_strategy=strategy)
    if mode == "hybrid_rrf":
        return HybridRetriever(
            pool,
            embedder,
            chunk_strategy=strategy,
            dense_top_k=config.retrieval.dense_top_k,
            bm25_top_k=config.retrieval.bm25_top_k,
            rrf_k=config.retrieval.rrf_k,
        )
    raise NotImplementedError(
        f"{config.name}: retrieval.mode={mode!r} 尚未实现；"
        "E6 的 lightrag 由独立适配器提供，不能在这里静默降级成 dense"
    )


class RewriteRetriever:
    """多查询扩展：原问题 + 改写问题各检一轮，按 RRF 名次融合。

    融合只用名次不用分数——不同查询的余弦/BM25 分数量纲不可比。
    """

    def __init__(self, base: Retriever, rewriter, *, rrf_k: int = 60) -> None:
        self._base = base
        self._rewriter = rewriter
        self._rrf_k = rrf_k

    async def __call__(
        self, question: str, *, top_k: int, only_active: bool = False
    ) -> list[RetrievedChunk]:
        queries = await self._rewriter.rewrite(question)
        if len(queries) <= 1:
            return await self._base(question, top_k=top_k)

        scores: dict[str, float] = {}
        by_id: dict[str, RetrievedChunk] = {}
        for query in queries:
            results = await self._base(query, top_k=top_k)
            for rank, chunk in enumerate(results, start=1):
                by_id.setdefault(chunk.chunk_id, chunk)
                scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (
                    self._rrf_k + rank
                )

        merged = [
            by_id[cid].model_copy(update={"rrf_score": score}) for cid, score in scores.items()
        ]
        merged.sort(key=lambda c: c.rrf_score or 0.0, reverse=True)
        return merged[:top_k]


class RoutedRetriever:
    """领域路由软加权：只在「单一领域 + 高置信」时给该领域结果加权。

    多取一倍的候选再截断，否则本来排在第 21 名的正确领域结果没机会被加权顶上来。
    """

    def __init__(
        self,
        base: Retriever,
        router,
        *,
        confidence_min: float = 0.80,
        boost: float = 1.3,
    ) -> None:
        self._base = base
        self._router = router
        self._confidence_min = confidence_min
        self._boost = boost

    async def __call__(
        self, question: str, *, top_k: int, only_active: bool = False
    ) -> list[RetrievedChunk]:
        fetch_k = max(top_k * 2, 20)
        chunks = await self._base(question, top_k=fetch_k)
        decision = await self._router.route(question)

        if (
            decision.is_confident
            and decision.confidence >= self._confidence_min
            and decision.domains
        ):
            targets = set(decision.domains)
            rescored: list[RetrievedChunk] = []
            for chunk in chunks:
                if chunk.domain in targets:
                    base_score = (
                        chunk.rrf_score if chunk.rrf_score is not None else chunk.best_score()
                    )
                    rescored.append(
                        chunk.model_copy(update={"rrf_score": (base_score or 0.0) * self._boost})
                    )
                else:
                    rescored.append(chunk)
            rescored.sort(
                key=lambda c: c.rrf_score if c.rrf_score is not None else c.best_score(),
                reverse=True,
            )
            chunks = rescored

        return chunks[:top_k]


def apply_retrieval_wrappers(config: PipelineConfig, base: Retriever, settings) -> Retriever:
    """按配置给检索器套上 E4（改写）与 E5（路由）包装。

    没读 `settings.siliconflow_api_key` 时直接报错：静默跳过会让 E4/E5 的数字
    与 E3 完全一样，看起来像「改写/路由没用」，实际是根本没跑。
    """
    retriever = base
    if config.rewrite.enabled or config.router.enabled:
        if not settings.siliconflow_api_key:
            raise RuntimeError(
                "配置开启了 rewrite/router，但没有 SILICONFLOW_API_KEY；"
                "不要静默跳过，否则 E4/E5 会退化成 E3"
            )
        from domain_rag.providers.llm import OpenAIChat

        if config.rewrite.enabled:
            from domain_rag.retrieval.rewrite import QueryRewriter

            chat = OpenAIChat(
                base_url=settings.siliconflow_base_url,
                api_key=settings.siliconflow_api_key,
                model=config.rewrite.model,
            )
            retriever = RewriteRetriever(
                retriever,
                QueryRewriter(
                    chat,
                    max_queries=config.rewrite.max_queries,
                    temperature=config.rewrite.temperature,
                ),
            )
        if config.router.enabled:
            from domain_rag.retrieval.router import DomainRouter

            chat = OpenAIChat(
                base_url=settings.siliconflow_base_url,
                api_key=settings.siliconflow_api_key,
                model=config.router.model,
            )
            retriever = RoutedRetriever(
                retriever,
                DomainRouter(chat),
                confidence_min=config.router.confidence_min,
                boost=config.router.boost,
            )
    return retriever


async def _noop() -> None:  # pragma: no cover - 保留给将来的并发评测
    await asyncio.sleep(0)
