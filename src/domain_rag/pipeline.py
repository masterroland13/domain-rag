"""薄主装配器：严格按 PipelineConfig 串起 检索 → 门控 → 组装 → 生成 → 校验。

设计约束（对应 01-architecture 的失败模式清单）：
- 空召回 / 上下文为空 / 重排分数低于阈值 → **不调用 LLM**，直接 NO_EVIDENCE（FM-01）；
- 引用校验失败 → 严格模式重试 1 次，仍失败则降级为 NO_EVIDENCE（FM-02）；
- 生成调用异常 → DEGRADED_ERROR，绝不返回半成品答案（FM-05 的上层兜底）；
- 每个阶段独立计时与计费，便于回答"钱花在哪一层"。
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Awaitable, Callable

from domain_rag.core.config import PipelineConfig
from domain_rag.core.cost import CostAccumulator, PricingTable, load_pricing
from domain_rag.core.types import (
    Citation,
    QueryResponse,
    QueryStatus,
    RetrievedChunk,
)
from domain_rag.generation.prompts import NO_EVIDENCE_TOKEN, build_messages
from domain_rag.generation.verifier import verify_answer
from domain_rag.providers.llm import ChatError, ChatProvider
from domain_rag.retrieval.context_builder import ContextBlock, build_context

RetrieveFn = Callable[..., Awaitable[list[RetrievedChunk]]]
RerankFn = Callable[[str, list[RetrievedChunk], int], Awaitable[list[RetrievedChunk]]]

NO_EVIDENCE_ANSWER = "库内没有找到足够依据回答这个问题。"


class RagPipeline:
    def __init__(
        self,
        config: PipelineConfig,
        *,
        retrieve: RetrieveFn,
        chat: ChatProvider,
        rerank: RerankFn | None = None,
        pricing: PricingTable | None = None,
    ) -> None:
        self.config = config
        self._retrieve = retrieve
        self._chat = chat
        self._rerank = rerank
        self._pricing = pricing

    # ------------------------------------------------------------------ helpers

    def _cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        table = self._pricing or load_pricing()
        try:
            return table.llm_cost(self._chat.model, prompt_tokens, completion_tokens)
        except KeyError:
            return 0.0

    @staticmethod
    def _to_citations(answer: str, blocks: list[ContextBlock]) -> list[Citation]:
        by_handle = {block.handle: block for block in blocks}
        citations: list[Citation] = []
        seen: set[str] = set()
        # 按回答中出现的顺序输出引用，前端展示更自然
        for handle in _handles_in_order(answer):
            if handle in seen or handle not in by_handle:
                continue
            block = by_handle[handle]
            body = block.text.split("\n", 1)[-1].strip()
            citations.append(
                Citation(
                    chunk_id=block.chunk_id,
                    doc_id=block.doc_id,
                    heading_path=block.heading_path,
                    quote=body[:120],
                    verified=True,
                )
            )
            seen.add(handle)
        return citations

    def _refuse(self, latency: dict[str, float], started: float) -> QueryResponse:
        latency["total"] = round((time.perf_counter() - started) * 1000, 1)
        return QueryResponse(
            trace_id=uuid.uuid4().hex[:16],
            status=QueryStatus.NO_EVIDENCE,
            answer=NO_EVIDENCE_ANSWER,
            latency_ms=latency,
            config_name=self.config.name,
        )

    # ------------------------------------------------------------------ main

    async def answer(self, question: str) -> QueryResponse:
        if not question.strip():
            raise ValueError("问题不能为空")

        started = time.perf_counter()
        latency: dict[str, float] = {}
        trace_id = uuid.uuid4().hex[:16]
        cost = CostAccumulator()

        # 1) 检索
        t = time.perf_counter()
        chunks = await self._retrieve(
            question,
            top_k=self.config.retrieval.candidate_top_k,
            only_active=False,
        )
        latency["retrieve"] = round((time.perf_counter() - t) * 1000, 1)

        # 2) 重排（E0–E2 关闭；E3+ 必须注入 rerank，否则宁可报错也不静默跑偏）
        rerank_failed: str = ""
        if self.config.rerank.enabled:
            if self._rerank is None:
                raise RuntimeError(
                    f"{self.config.name} 开启了 rerank，但未注入 RerankFn；"
                    "请在装配处传入 bge-reranker Provider（S6 实现）"
                )
            t = time.perf_counter()
            try:
                chunks = await self._rerank(question, chunks, self.config.rerank.top_n)
            except Exception as exc:  # noqa: BLE001 - FM-05：重排故障必须降级而不是 500
                # 熔断：退回 RRF/稠密排序直出，并跳过拒答门控
                # （没有重排分数时用阈值门控会把所有问题都拒答）
                rerank_failed = f"{type(exc).__name__}: {exc}"
                chunks = sorted(
                    chunks,
                    key=lambda c: c.rrf_score if c.rrf_score is not None else c.best_score(),
                    reverse=True,
                )[: self.config.rerank.top_n]
            latency["rerank"] = round((time.perf_counter() - t) * 1000, 1)

        # 3) 拒答门控：阈值只打在重排分数上（坑 #3）；重排降级时跳过
        if self.config.gate.enable_refusal_gate and not rerank_failed:
            best = max((c.rerank_score or 0.0) for c in chunks) if chunks else 0.0
            if not chunks or best < self.config.gate.rerank_threshold:
                return self._refuse(latency, started)

        if not chunks:
            return self._refuse(latency, started)

        # 4) 上下文组装
        t = time.perf_counter()
        blocks = build_context(
            chunks,
            max_tokens=self.config.context.max_tokens,
            dedup_parent=self.config.context.dedup_parent,
            annotate_version_status=self.config.context.annotate_version_status,
        )
        latency["context"] = round((time.perf_counter() - t) * 1000, 1)
        if not blocks:
            return self._refuse(latency, started)

        # 5) 生成 + 引用校验（失败重试一次）
        messages = build_messages(question, blocks)
        prompt_tokens = 0
        completion_tokens = 0
        answer_text = ""
        verdict = verify_answer("", blocks, strict=self.config.verification.strict_citation_check)

        t = time.perf_counter()
        try:
            for attempt in range(self.config.verification.retry_on_invalid_citation + 1):
                if attempt > 0:
                    messages = build_messages(question, blocks, strict=True)
                result = await self._chat.chat(
                    messages,
                    temperature=self.config.generation.temperature,
                    max_tokens=self.config.generation.max_tokens,
                )
                prompt_tokens += result.prompt_tokens
                completion_tokens += result.completion_tokens
                answer_text = result.text
                verdict = verify_answer(
                    answer_text, blocks, strict=self.config.verification.strict_citation_check
                )
                if verdict.ok:
                    break
        except ChatError as exc:
            latency["generate"] = round((time.perf_counter() - t) * 1000, 1)
            latency["total"] = round((time.perf_counter() - started) * 1000, 1)
            return QueryResponse(
                trace_id=trace_id,
                status=QueryStatus.DEGRADED_ERROR,
                answer="",
                error=str(exc),
                latency_ms=latency,
                config_name=self.config.name,
            )
        latency["generate"] = round((time.perf_counter() - t) * 1000, 1)

        cost.add("generate", self._cost(prompt_tokens, completion_tokens))

        # 6) 校验失败 → 降级拒答，绝不返回无法追溯的答案
        if not verdict.ok:
            refused = self._refuse(latency, started)
            refused.trace_id = trace_id
            refused.token_usage = {"prompt": prompt_tokens, "completion": completion_tokens}
            refused.cost_rmb = cost.total
            refused.error = f"引用校验未通过：{verdict.reason}"
            return refused

        if NO_EVIDENCE_TOKEN in answer_text.upper():
            refused = self._refuse(latency, started)
            refused.trace_id = trace_id
            refused.token_usage = {"prompt": prompt_tokens, "completion": completion_tokens}
            refused.cost_rmb = cost.total
            return refused

        latency["total"] = round((time.perf_counter() - started) * 1000, 1)
        return QueryResponse(
            trace_id=trace_id,
            status=QueryStatus.ANSWERED,
            answer=answer_text,
            citations=self._to_citations(answer_text, blocks),
            latency_ms=latency,
            token_usage={"prompt": prompt_tokens, "completion": completion_tokens},
            cost_rmb=cost.total,
            config_name=self.config.name,
            error=f"rerank 降级（RRF 直出）：{rerank_failed}" if rerank_failed else "",
        )


def _handles_in_order(answer: str) -> list[str]:
    import re

    return re.findall(r"\[(c\d+)\]", answer)
