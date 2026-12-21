"""S0 验收闸门：配置装配、指纹、单变量纪律与铁律校验。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from domain_rag.core.config import (
    DEFAULT_CONFIG_DIR,
    PipelineConfig,
    load_all_configs,
    load_config,
)

# 每对相邻实验「允许变动」的语义块。
# 这是把 04-pitfalls 坑 #9 变成可执行断言：不允许出现计划外的块被偷偷改动。
ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    "e0_baseline->e1_parent_child": {"corpus", "retrieval", "rerank"},
    "e1_parent_child->e2_hybrid_rrf": {"retrieval", "rerank"},
    "e2_hybrid_rrf->e3_rerank": {"rerank", "gate"},
    "e3_rerank->e4_query_rewrite": {"rewrite"},
    "e4_query_rewrite->e5_domain_router": {"router", "context"},
    # E6 是对拍组，本就整体换实现，不受单变量约束
    "e5_domain_router->e6_graph_lightrag": {
        "retrieval",
        "rerank",
        "router",
        "rewrite",
        "context",
    },
    # E7 相对 E3 只加 retrieval.metadata_boost（E6 是对拍支线，不参与单变量链）
    "e3_rerank->e7_version_metadata": {"retrieval"},
}

EXPECTED_NAMES = [
    "e0_baseline",
    "e1_parent_child",
    "e2_hybrid_rrf",
    "e3_rerank",
    "e4_query_rewrite",
    "e5_domain_router",
    "e6_graph_lightrag",
    "e7_version_metadata",
]


def test_loads_all_seven_configs() -> None:
    configs = load_all_configs()
    assert list(configs) == EXPECTED_NAMES


def test_fingerprints_are_unique() -> None:
    fingerprints = {cfg.fingerprint() for cfg in load_all_configs().values()}
    assert len(fingerprints) == len(EXPECTED_NAMES)


@pytest.mark.parametrize("pair", list(ALLOWED_TRANSITIONS))
def test_single_variable_discipline(pair: str) -> None:
    configs = load_all_configs()
    left_name, right_name = pair.split("->")
    changed = set(configs[right_name].changed_blocks(configs[left_name]))
    assert changed, f"{pair} 没有任何变化，说明配置写重了"
    unexpected = changed - ALLOWED_TRANSITIONS[pair]
    assert not unexpected, f"{pair} 出现计划外变更：{sorted(unexpected)}"


def test_e3_to_e4_only_rewrite_changes() -> None:
    configs = load_all_configs()
    # 这一对必须严格只差一个块，是全套实验里最干净的对照组
    assert configs["e4_query_rewrite"].changed_blocks(configs["e3_rerank"]) == ["rewrite"]


def test_fingerprint_ignores_name_description_and_eval() -> None:
    cfg = load_config(DEFAULT_CONFIG_DIR / "e0_baseline.yaml")
    clone = cfg.model_copy(
        update={
            "name": "renamed",
            "description": "改个描述不应影响指纹",
        }
    )
    clone.eval.repeats = 99
    assert cfg.fingerprint() == clone.fingerprint()


def test_gate_without_rerank_is_rejected() -> None:
    """坑 #3：RRF / 余弦分数当拒答阈值必须被配置层直接拦下。"""
    with pytest.raises(ValidationError, match="rerank.enabled=true"):
        PipelineConfig(
            name="bad_gate",
            gate={"enable_refusal_gate": True, "rerank_threshold": 0.35},
            rerank={"enabled": False, "provider": "identity"},
        )


def test_hybrid_without_bm25_is_rejected() -> None:
    with pytest.raises(ValidationError, match="bm25_top_k"):
        PipelineConfig(
            name="bad_hybrid",
            retrieval={"mode": "hybrid_rrf", "dense_top_k": 20, "bm25_top_k": 0},
        )


def test_rerank_enabled_requires_real_provider() -> None:
    with pytest.raises(ValidationError, match="provider 不能是 identity"):
        PipelineConfig(
            name="bad_rerank",
            rerank={"enabled": True, "provider": "identity"},
        )


def test_router_boost_must_be_soft() -> None:
    with pytest.raises(ValidationError, match="1.0, 2.0"):
        PipelineConfig(name="bad_router", router={"enabled": True, "boost": 3.5})


def test_lightrag_requires_parent_child() -> None:
    with pytest.raises(ValidationError, match="chunk_strategy"):
        PipelineConfig(
            name="bad_lightrag",
            retrieval={"mode": "lightrag"},
            corpus={"chunk_strategy": "fixed_512"},
        )
