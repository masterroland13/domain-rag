"""核心数据契约（对应 01-architecture.md 第 4 节）。

所有模块只依赖这里的类型，不依赖具体实现，保证 Provider 可替换。
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class Domain(StrEnum):
    """三个语料领域。检索与路由都以此为准。"""

    AI = "ai"
    NETWORK = "network"
    SE = "se"


class DocStatus(StrEnum):
    ACTIVE = "active"
    DEPRECATED = "deprecated"
    DRAFT = "draft"


class QueryStatus(StrEnum):
    ANSWERED = "ANSWERED"
    NO_EVIDENCE = "NO_EVIDENCE"
    DEGRADED_ERROR = "DEGRADED_ERROR"


# ---------------------------------------------------------------- 离线侧


class ParsedDocument(BaseModel):
    """解析层产物。raw_text 是不可变原文锚点，所有 span 相对它计算。"""

    doc_id: str
    title: str
    domain: Domain
    source_type: str
    source_url: str | None = None
    version: str = "1.0"
    status: DocStatus = DocStatus.ACTIVE
    superseded_by: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    content_hash: str = ""
    raw_text: str

    @property
    def char_count(self) -> int:
        return len(self.raw_text)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    parent_id: str
    domain: Domain
    doc_status: DocStatus = DocStatus.ACTIVE
    doc_version: str = "1.0"
    chunk_strategy: str
    heading_path: str = ""
    content: str
    span_start: int
    span_end: int
    token_count: int

    def validate_span(self, raw: str) -> None:
        """验收闸门用：chunk 正文必须能对上原文切片。"""
        if raw[self.span_start : self.span_end] != self.content:
            raise ValueError(f"{self.chunk_id}: span 与 content 不一致")


class EvalEvidence(BaseModel):
    """黄金证据锚定原文区间，而非易变的 chunk_id（坑 #2 的解法）。"""

    doc_id: str
    span_start: int
    span_end: int
    key_phrases: list[str] = Field(default_factory=list)
    quote: str = ""  # 人工标注时截取的原文，用于审计与复核


class EvalItem(BaseModel):
    qid: str
    category: Literal[
        "single_hop",
        "multi_hop",
        "homonym",
        "version_conflict",
        "unanswerable",
    ]
    expected_domain: Domain | None = None
    question: str
    # 语料以英文为主：检索与生成都用英文题面（BM25 才有意义）。
    # 中文题面保留给人看，也便于面试时用中文提问演示。
    question_en: str = ""
    answerable: bool = True
    gold_answer: str = ""
    gold_evidences: list[EvalEvidence] = Field(default_factory=list)
    notes: str = ""

    @property
    def eval_question(self) -> str:
        """实际用于检索的问题：优先英文，缺失时退回中文。"""
        return self.question_en or self.question

    def model_post_init(self, __context: object) -> None:
        if self.answerable and not self.gold_evidences:
            raise ValueError(f"{self.qid}: 可答题必须至少有一条 gold_evidence")
        if not self.answerable and self.gold_evidences:
            raise ValueError(f"{self.qid}: 应拒答题不应有 gold_evidence")


# ---------------------------------------------------------------- 在线侧


class RouteDecision(BaseModel):
    domains: list[Domain] = Field(default_factory=list)
    confidence: float = 0.0
    reason: str = ""

    @property
    def is_confident(self) -> bool:
        return len(self.domains) == 1 and self.confidence > 0.0


class RetrievedChunk(BaseModel):
    chunk_id: str
    parent_id: str
    doc_id: str
    domain: Domain
    doc_status: DocStatus = DocStatus.ACTIVE
    doc_version: str = "1.0"
    superseded_by: str | None = None
    heading_path: str = ""
    content: str
    parent_content: str | None = None
    span_start: int
    span_end: int
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None

    def best_score(self) -> float:
        for score in (self.rerank_score, self.rrf_score, self.dense_score):
            if score is not None:
                return score
        return 0.0


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    heading_path: str
    quote: str
    verified: bool = False


class VerifyResult(BaseModel):
    ok: bool
    invalid_ids: list[str] = Field(default_factory=list)
    has_any_citation: bool = False
    reason: str = ""


class QueryResponse(BaseModel):
    trace_id: str
    status: QueryStatus
    answer: str = ""
    citations: list[Citation] = Field(default_factory=list)
    routed_domains: list[Domain] = Field(default_factory=list)
    rewritten_queries: list[str] = Field(default_factory=list)
    latency_ms: dict[str, float] = Field(default_factory=dict)
    token_usage: dict[str, int] = Field(default_factory=dict)
    cost_rmb: float = 0.0
    config_name: str = ""
    error: str = ""
