"""Cross-Encoder 重排 Provider（SiliconFlow `/rerank`）。

为什么拒答阈值只能打在重排分数上（坑 #3）：
- 余弦相似度、RRF 分数都是**相对**的：哪怕库里完全没有依据，top-1 也会有高分；
- Cross-Encoder 对「query 与文档是否真的相关」做绝对打分，无关时接近 0。
实测查询「What does RFC 9293 replace?」时相关文档 0.99、无关文档 0.00002，
这个量级差才支撑得起拒答门控。
"""

from __future__ import annotations

import asyncio
from typing import Protocol

import httpx

from domain_rag.core.types import RetrievedChunk


class RerankError(RuntimeError):
    pass


class RerankProvider(Protocol):
    model: str

    async def rerank(
        self, query: str, documents: list[str], top_n: int
    ) -> list[tuple[int, float]]:
        ...


class SiliconFlowRerank:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 60.0,
        max_attempts: int = 3,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.max_attempts = max_attempts
        self._client = client

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    async def rerank(
        self, query: str, documents: list[str], top_n: int
    ) -> list[tuple[int, float]]:
        if not documents:
            return []
        body = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": min(top_n, len(documents)),
            "return_documents": False,
        }
        last_error: str = ""
        for attempt in range(self.max_attempts):
            try:
                if self._client is not None:
                    resp = await self._client.post(
                        f"{self.base_url}/rerank", headers=self._headers(), json=body
                    )
                else:
                    async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                        resp = await client.post(
                            f"{self.base_url}/rerank", headers=self._headers(), json=body
                        )
            except httpx.HTTPError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                await asyncio.sleep(1.5 * (attempt + 1))
                continue

            if resp.status_code == 429:
                last_error = "429 限流"
                await asyncio.sleep(2.0 * (attempt + 1))
                continue
            if resp.status_code != 200:
                raise RerankError(f"HTTP {resp.status_code}: {resp.text[:300]}")

            data = resp.json()
            results = data.get("results") or []
            return [
                (int(item["index"]), float(item["relevance_score"])) for item in results
            ]

        raise RerankError(f"重排重试 {self.max_attempts} 次仍失败：{last_error}")


def build_reranker(settings, *, use_mock: bool = False):
    """返回可用于 runner.pipeline 的 rerank 调用：`(query, chunks, top_n) -> chunks`。"""
    if use_mock:
        async def _identity(query: str, chunks: list[RetrievedChunk], top_n: int):
            return chunks[:top_n]

        return _identity

    if not settings.siliconflow_api_key:
        raise RerankError("缺少 SILICONFLOW_API_KEY，无法调用重排接口")

    provider = SiliconFlowRerank(
        base_url=settings.siliconflow_base_url,
        api_key=settings.siliconflow_api_key,
        model=settings.rerank_model,
    )

    async def _rerank(
        query: str, chunks: list[RetrievedChunk], top_n: int
    ) -> list[RetrievedChunk]:
        documents = [chunk.content for chunk in chunks]
        ranked = await provider.rerank(query, documents, top_n=max(top_n, len(documents)))
        by_index = {index: score for index, score in ranked}

        scored: list[RetrievedChunk] = []
        for i, chunk in enumerate(chunks):
            if i not in by_index:
                continue
            scored.append(chunk.model_copy(update={"rerank_score": by_index[i]}))
        scored.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        return scored[:top_n]

    return _rerank
