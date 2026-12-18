"""指标口径：span 覆盖判定、多证据部分分、拒答适用性、回归门。"""

from __future__ import annotations

import pytest

from domain_rag.eval.metrics import (
    CategorySummary,
    GoldSpan,
    ItemOutcome,
    RetrievalMetrics,
    compare_reports,
    covers,
    overall,
    overlap_ratio,
    refusal_report,
    retrieval_metrics,
    summarize,
    to_gold_spans,
)


class FakeChunk:
    def __init__(self, doc_id: str, start: int, end: int) -> None:
        self.doc_id = doc_id
        self.span_start = start
        self.span_end = end


GOLD = GoldSpan("rfc793", 100, 200)


def test_overlap_ratio_basic() -> None:
    assert overlap_ratio(GOLD, 100, 200) == 1.0
    assert overlap_ratio(GOLD, 0, 100) == 0.0
    assert overlap_ratio(GOLD, 150, 250) == 0.5


def test_cover_requires_same_doc() -> None:
    # 同一段文字出现在另一篇文档里不算命中：多跳题考的就是"哪篇文档"
    assert not covers(GOLD, FakeChunk("rfc9293", 100, 200))


def test_cover_respects_threshold() -> None:
    assert covers(GOLD, FakeChunk("rfc793", 150, 250), min_coverage=0.5)
    assert not covers(GOLD, FakeChunk("rfc793", 160, 260), min_coverage=0.5)


def test_retrieval_metrics_perfect_hit() -> None:
    metrics = retrieval_metrics([FakeChunk("rfc793", 90, 210)], [GOLD], k=5)
    assert metrics.hit_at_k == 1.0
    assert metrics.recall_at_k == 1.0
    assert metrics.mrr_at_k == 1.0
    assert metrics.ndcg_at_k == pytest.approx(1.0)
    assert metrics.first_hit_rank == 1


def test_retrieval_metrics_counts_partial_score_for_multi_evidence() -> None:
    golds = [GoldSpan("a", 0, 100), GoldSpan("b", 500, 600)]
    metrics = retrieval_metrics([FakeChunk("a", 0, 100)], golds, k=5)
    assert metrics.recall_at_k == 0.5
    assert metrics.hit_at_k == 1.0
    # 多跳题必须区分"命中一半"和"全部命中"
    assert metrics.full_recall_at_k == 0.0


def test_retrieval_metrics_full_recall_for_two_docs() -> None:
    golds = [GoldSpan("a", 0, 100), GoldSpan("b", 500, 600)]
    metrics = retrieval_metrics(
        [FakeChunk("a", 0, 100), FakeChunk("b", 500, 600)], golds, k=5
    )
    assert metrics.recall_at_k == 1.0
    assert metrics.full_recall_at_k == 1.0


def test_retrieval_metrics_outside_k_not_counted() -> None:
    chunks = [FakeChunk("x", 0, 10) for _ in range(5)] + [FakeChunk("rfc793", 100, 200)]
    metrics = retrieval_metrics(chunks, [GOLD], k=5)
    assert metrics.hit_at_k == 0.0
    assert metrics.mrr_at_k == 0.0


def test_duplicate_overlapping_chunks_do_not_inflate_ndcg() -> None:
    # 父子块 / 重叠窗口会让同一条 gold 被覆盖两次，不能算两次命中
    chunks = [FakeChunk("rfc793", 95, 205), FakeChunk("rfc793", 100, 200)]
    metrics = retrieval_metrics(chunks, [GOLD], k=5)
    assert metrics.ndcg_at_k == pytest.approx(1.0)
    assert metrics.recall_at_k == 1.0


def test_no_gold_returns_empty_metrics() -> None:
    metrics = retrieval_metrics([FakeChunk("a", 0, 10)], [], k=5)
    assert metrics.total_gold == 0
    assert metrics.recall_at_k == 0.0


def test_to_gold_spans_accepts_dict_and_object() -> None:
    spans = to_gold_spans(
        [
            {"doc_id": "a", "span_start": 1, "span_end": 5},
            FakeChunk("b", 7, 9),
        ]
    )
    assert [s.doc_id for s in spans] == ["a", "b"]
    assert spans[1].length == 2


def _outcome(qid: str, category: str, answerable: bool, status: str, recall: float) -> ItemOutcome:
    metrics = RetrievalMetrics(recall_at_k=recall, hit_at_k=1.0 if recall else 0.0,
                               total_gold=1, covered=1 if recall else 0)
    return ItemOutcome(
        qid=qid, category=category, answerable=answerable, status=status, metrics=metrics
    )


def test_unanswerable_items_excluded_from_recall_denominator() -> None:
    outcomes = [
        _outcome("q1", "single_hop", True, "RETRIEVED", 1.0),
        _outcome("q2", "single_hop", True, "RETRIEVED", 0.0),
        _outcome("q3", "unanswerable", False, "RETRIEVED", 0.0),
    ]
    summary = {s.category: s for s in summarize(outcomes)}
    assert summary["single_hop"].metrics["recall_at_k"] == pytest.approx(0.5)
    assert summary["unanswerable"].n_unanswerable == 1

    agg = overall(list(summary.values()), outcomes)
    assert agg["n_answerable"] == 2
    # 若把应拒答题算进分母，召回率会掉到 0.33，属于口径错误
    assert agg["micro"]["recall_at_k"] == pytest.approx(0.5)


def test_refusal_not_applicable_without_gate() -> None:
    outcomes = [_outcome("u1", "unanswerable", False, "RETRIEVED", 0.0)]
    report = refusal_report(outcomes, gate_enabled=False)
    assert report["applicable"] is False
    assert "reason" in report


def test_refusal_accuracy_with_gate() -> None:
    outcomes = [
        _outcome("u1", "unanswerable", False, "NO_EVIDENCE", 0.0),
        _outcome("u2", "unanswerable", False, "ANSWERED", 0.0),
        _outcome("a1", "single_hop", True, "ANSWERED", 1.0),
    ]
    report = refusal_report(outcomes, gate_enabled=True)
    assert report["refusal_accuracy"] == pytest.approx(0.5)
    assert report["false_answer_rate"] == pytest.approx(0.5)
    assert report["over_refusal_rate"] == pytest.approx(0.0)


def _report(k: int, recall: float, qids: list[str]) -> dict:
    return {
        "k": k,
        "qids": qids,
        "micro": {"recall_at_k": recall, "mrr_at_k": recall, "ndcg_at_k": recall,
                  "full_recall_at_k": recall},
        "refusal": {"applicable": False},
    }


def test_compare_reports_flags_regression() -> None:
    base = _report(5, 0.70, ["a", "b"])
    cur = _report(5, 0.60, ["a", "b"])
    problems = compare_reports(base, cur)
    assert problems
    assert problems[0]["kind"] == "regression"
    assert problems[0]["delta_pp"] == pytest.approx(-10.0)


def test_compare_reports_within_tolerance_passes() -> None:
    base = _report(5, 0.700, ["a", "b"])
    cur = _report(5, 0.695, ["a", "b"])
    assert compare_reports(base, cur, max_recall_drop_pp=1.5) == []


def test_compare_reports_rejects_different_k() -> None:
    problems = compare_reports(_report(3, 0.7, ["a"]), _report(5, 0.7, ["a"]))
    assert problems[0]["kind"] == "incomparable"


def test_compare_reports_rejects_different_item_sets() -> None:
    problems = compare_reports(_report(5, 0.7, ["a", "b"]), _report(5, 0.7, ["a"]))
    assert problems[0]["kind"] == "incomparable"


def test_summary_shape_serializable() -> None:
    summary = CategorySummary(
        category="single_hop",
        n_answerable=2,
        n_unanswerable=0,
        metrics={"recall_at_k": 0.5},
        answered_rate=1.0,
        refused_rate=0.0,
        mean_latency_ms=12.3,
        mean_cost_rmb=0.0001,
    )
    data = summary.as_dict()
    assert data["category"] == "single_hop"
    assert data["metrics"]["recall_at_k"] == 0.5
