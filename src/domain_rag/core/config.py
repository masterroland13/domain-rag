"""实验配置装配、指纹与单变量校验（坑 #9 的代码级防线）。

设计要点：
1. E0–E6 共用同一份 PipelineConfig 结构，差异只在 YAML。
2. `fingerprint()` 排除 name / description / eval 三个「不影响检索行为」的块，
   使 config_hash 只反映真实行为差异。
3. `changed_blocks()` 让评测 runner 能断言相邻实验组「只有一个块发生变化」。
4. 校验器把评审铁律写进代码：拒答门控必须建立在 Rerank 分数之上（坑 #3）。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs" / "experiments"

# 影响检索/生成行为的语义块：单变量消融只在其中一个块上变动
SEMANTIC_BLOCKS = (
    "corpus",
    "parsing",
    "retrieval",
    "rerank",
    "router",
    "rewrite",
    "context",
    "generation",
    "verification",
    "gate",
)


class FixedChunkCfg(BaseModel):
    size: int = 512
    overlap: int = 64

    @model_validator(mode="after")
    def _check(self) -> FixedChunkCfg:
        if self.overlap >= self.size:
            raise ValueError(f"fixed.overlap({self.overlap}) 必须小于 size({self.size})")
        return self


class ParentChildCfg(BaseModel):
    parent_size: int = 1024
    child_size: int = 256
    child_overlap: int = 32

    @model_validator(mode="after")
    def _check(self) -> ParentChildCfg:
        if self.child_size >= self.parent_size:
            raise ValueError("parent_child.child_size 必须小于 parent_size")
        if self.child_overlap >= self.child_size:
            raise ValueError("parent_child.child_overlap 必须小于 child_size")
        return self


class CorpusCfg(BaseModel):
    chunk_strategy: Literal["fixed_512", "parent_child"] = "fixed_512"
    fixed: FixedChunkCfg = Field(default_factory=FixedChunkCfg)
    parent_child: ParentChildCfg = Field(default_factory=ParentChildCfg)
    max_tokens_per_chunk: int = 1024


class ParsingCfg(BaseModel):
    pdf_parser: Literal["mineru", "pypdf"] = "mineru"
    drop_empty: bool = True


class RetrievalCfg(BaseModel):
    mode: Literal["dense", "hybrid_rrf", "lightrag"] = "dense"
    dense_top_k: int = 3
    bm25_top_k: int = 0
    rrf_k: int = 60
    candidate_top_k: int = 5
    # E7：版本/替代类问题的元数据感知加权（仅对含 replace/obsoletes 的问题生效）
    metadata_boost: bool = False

    @model_validator(mode="after")
    def _check(self) -> RetrievalCfg:
        if self.mode == "hybrid_rrf" and self.bm25_top_k <= 0:
            # 混合检索却不开 BM25 = 静默退化成纯向量，实验结论会失真
            raise ValueError("mode=hybrid_rrf 时 bm25_top_k 必须 > 0")
        if self.candidate_top_k < self.dense_top_k:
            raise ValueError("candidate_top_k 不应小于 dense_top_k")
        return self


class RerankCfg(BaseModel):
    enabled: bool = False
    provider: Literal["identity", "bge"] = "identity"
    model: str = "BAAI/bge-reranker-v2-m3"
    top_n: int = 5

    @model_validator(mode="after")
    def _check(self) -> RerankCfg:
        if self.enabled and self.provider == "identity":
            raise ValueError("rerank.enabled=true 时 provider 不能是 identity")
        return self


class RouterCfg(BaseModel):
    enabled: bool = False
    # soft_boost: 高置信加权不硬过滤；fallback_all: 低置信回退全库
    mode: Literal["soft_boost", "fallback_all"] = "soft_boost"
    model: str = "Qwen/Qwen2.5-7B-Instruct"
    confidence_min: float = 0.80
    boost: float = 1.3

    @model_validator(mode="after")
    def _check(self) -> RouterCfg:
        if not 1.0 <= self.boost <= 2.0:
            raise ValueError("router.boost 应在 [1.0, 2.0]，硬过滤会让跨域题 Recall 崩掉")
        return self


class RewriteCfg(BaseModel):
    enabled: bool = False
    max_queries: int = 3
    model: str = "Qwen/Qwen2.5-7B-Instruct"
    temperature: float = 0.0

    @model_validator(mode="after")
    def _check(self) -> RewriteCfg:
        if self.max_queries < 1:
            raise ValueError("rewrite.max_queries 至少为 1")
        return self


class ContextCfg(BaseModel):
    max_tokens: int = 3500
    dedup_parent: bool = True
    annotate_version_status: bool = False


class GenerationCfg(BaseModel):
    model: str = "deepseek-chat"
    temperature: float = 0.0
    max_tokens: int = 900


class VerificationCfg(BaseModel):
    strict_citation_check: bool = True
    retry_on_invalid_citation: int = 1


class GateCfg(BaseModel):
    enable_refusal_gate: bool = False
    rerank_threshold: float = 0.35


class EvalCfg(BaseModel):
    repeats: int = 3
    fail_on_regression: bool = True
    max_recall_drop_pp: float = 1.5
    max_hallucination_rise_pp: float = 1.5
    max_refusal_drop_pp: float = 3.0


class PipelineConfig(BaseModel):
    name: str
    description: str = ""
    corpus: CorpusCfg = Field(default_factory=CorpusCfg)
    parsing: ParsingCfg = Field(default_factory=ParsingCfg)
    retrieval: RetrievalCfg = Field(default_factory=RetrievalCfg)
    rerank: RerankCfg = Field(default_factory=RerankCfg)
    router: RouterCfg = Field(default_factory=RouterCfg)
    rewrite: RewriteCfg = Field(default_factory=RewriteCfg)
    context: ContextCfg = Field(default_factory=ContextCfg)
    generation: GenerationCfg = Field(default_factory=GenerationCfg)
    verification: VerificationCfg = Field(default_factory=VerificationCfg)
    gate: GateCfg = Field(default_factory=GateCfg)
    eval: EvalCfg = Field(default_factory=EvalCfg)

    @model_validator(mode="after")
    def _check_cross_block(self) -> PipelineConfig:
        if self.gate.enable_refusal_gate and not self.rerank.enabled:
            # 坑 #3：RRF / 余弦分数不能当拒答阈值，必须有 Cross-Encoder 分数
            raise ValueError(
                "gate.enable_refusal_gate=true 要求 rerank.enabled=true："
                "RRF 与余弦分数只反映相对排序，不能作为拒答阈值"
            )
        if self.gate.enable_refusal_gate and self.rerank.top_n > self.retrieval.candidate_top_k:
            raise ValueError("rerank.top_n 不能大于 retrieval.candidate_top_k")
        if self.retrieval.mode == "lightrag" and self.corpus.chunk_strategy != "parent_child":
            # E6 走 LightRAG 自己的切分，明确要求声明，避免配置语义混淆
            raise ValueError("mode=lightrag 时 corpus.chunk_strategy 应为 parent_child")
        return self

    # ---------------------------------------------------------- 指纹

    def fingerprint_payload(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        for key in ("name", "description", "eval"):
            data.pop(key, None)
        # 新加的开关默认关闭时从指纹剔除，保证既有配置指纹不变（历史报告仍可对比）
        retrieval = data.get("retrieval")
        if isinstance(retrieval, dict) and retrieval.get("metadata_boost") is False:
            retrieval.pop("metadata_boost", None)
        return data

    def fingerprint(self) -> str:
        canonical = json.dumps(
            self.fingerprint_payload(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def changed_blocks(self, other: PipelineConfig) -> list[str]:
        mine = self.fingerprint_payload()
        theirs = other.fingerprint_payload()
        return [block for block in SEMANTIC_BLOCKS if mine.get(block) != theirs.get(block)]


def load_config(path: str | Path) -> PipelineConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: 配置文件必须是 YAML 映射")
    return PipelineConfig(**raw)


def load_all_configs(directory: str | Path = DEFAULT_CONFIG_DIR) -> dict[str, PipelineConfig]:
    configs: dict[str, PipelineConfig] = {}
    for path in sorted(Path(directory).glob("*.yaml")):
        cfg = load_config(path)
        configs[cfg.name] = cfg
    if not configs:
        raise FileNotFoundError(f"{directory} 下没有找到任何 *.yaml 实验配置")
    return configs
