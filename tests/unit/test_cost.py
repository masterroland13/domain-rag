"""成本账：口径必须可复算，未知模型必须显式报错而不是静默算成 0。"""

from __future__ import annotations

import pytest

from domain_rag.core.cost import CostAccumulator, load_pricing


def test_llm_cost_math() -> None:
    pricing = load_pricing()
    # deepseek-chat: 输入 2 元/1M，输出 8 元/1M
    assert pricing.llm_cost("deepseek-chat", 1_000_000, 1_000_000) == 10.0
    assert pricing.llm_cost("deepseek-chat", 3_500, 900) == round(
        (3_500 * 2.0 + 900 * 8.0) / 1_000_000, 6
    )


def test_embedding_and_rerank_cost() -> None:
    pricing = load_pricing()
    assert pricing.embedding_cost("BAAI/bge-m3", 1_000_000) == 0.5
    assert pricing.rerank_cost("BAAI/bge-reranker-v2-m3", 1_000_000) == 0.2


def test_unknown_model_raises() -> None:
    pricing = load_pricing()
    with pytest.raises(KeyError, match="未在 llm 价格表中登记"):
        pricing.llm_cost("no-such-model", 10, 10)


def test_accumulator_totals_by_stage() -> None:
    acc = CostAccumulator()
    acc.add("router", 0.0001)
    acc.add("rerank", 0.0002)
    acc.add("router", 0.0001)
    assert acc.total == pytest.approx(0.0004)
    assert acc.to_dict()["total"] == pytest.approx(0.0004)
