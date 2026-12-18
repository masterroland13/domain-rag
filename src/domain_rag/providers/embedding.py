"""模型 Provider 层：Embedding / 后续的 Rerank、LLM 都走同一套抽象。

为什么要抽象：本机没有 NVIDIA 独显，默认走云端 OpenAI 兼容端点；
但保留本地 TEI / Ollama 的可能，换实现只改一行配置，不动业务代码。

限流是硬需求（实测踩过）：SiliconFlow 免费/低档位有 TPM 限制，
25k chunk 一次性打过去必然 429。所以 Provider 内置**滑动窗口令牌桶**，
按 token 数而非请求数等待，并尊重服务端 Retry-After。
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import time
from collections import deque
from typing import Protocol

import httpx
from pydantic import BaseModel

from domain_rag.core.settings import Settings


class EmbeddingResult(BaseModel):
    vectors: list[list[float]]
    total_tokens: int = 0


class EmbeddingProvider(Protocol):
    model: str
    dim: int

    async def embed(self, texts: list[str]) -> EmbeddingResult: ...


class _TokenBucket:
    """60 秒滑动窗口：保证任意 60s 内提交的 token 数不超过上限。"""

    def __init__(self, max_tokens_per_min: int) -> None:
        self.max = max(1, max_tokens_per_min)
        self._events: deque[tuple[float, int]] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self, tokens: int) -> None:
        tokens = max(1, min(tokens, self.max))
        async with self._lock:
            while True:
                now = time.monotonic()
                while self._events and now - self._events[0][0] >= 60.0:
                    self._events.popleft()
                used = sum(t for _, t in self._events)
                if used + tokens <= self.max:
                    self._events.append((now, tokens))
                    return
                if not self._events:
                    self._events.append((now, tokens))
                    return
                wait = 60.0 - (now - self._events[0][0]) + 0.05
                await asyncio.sleep(min(max(wait, 0.05), 10.0))

    def reset(self) -> None:
        """限速下调后清空窗口，避免旧的占用继续压制新速率。"""
        self._events.clear()


def _approx_tokens(texts: list[str]) -> int:
    """与 ingestion.chunkers.estimate_tokens 同口径的轻量估算（避免循环依赖）。"""
    total = 0
    for text in texts:
        cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        total += max(1, cjk + (len(text) - cjk) // 4)
    return total


class MockEmbedding:
    """确定性假向量：不联网，用于单测与入库逻辑验证。"""

    def __init__(self, model: str = "mock/bge-m3", dim: int = 1024) -> None:
        self.model = model
        self.dim = dim

    def _one(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        values = [(digest[i % len(digest)] / 127.5 - 1.0) for i in range(self.dim)]
        norm = math.sqrt(sum(v * v for v in values)) or 1.0
        return [v / norm for v in values]

    async def embed(self, texts: list[str]) -> EmbeddingResult:
        return EmbeddingResult(
            vectors=[self._one(t) for t in texts],
            total_tokens=sum(max(1, len(t)) for t in texts),
        )


class EmbeddingError(RuntimeError):
    pass


class SiliconFlowEmbedding:
    """OpenAI 兼容 /embeddings 端点（硅基流动、TEI、Ollama、vLLM 都适用）。

    关键实现点：
    - 按 token 的滑动窗口限流（默认 100k TPM，可用 EMBEDDING_MAX_TPM 覆盖）；
    - 并发受 Semaphore 限制（默认 4）；
    - 429 优先读 Retry-After，其次指数退避；4xx（除 429）立即失败并带上响应体；
    - 返回维度与数量必须校验，避免"静默换了模型"导致整库向量不可比。
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str = "BAAI/bge-m3",
        dim: int = 1024,
        batch_size: int = 16,
        concurrency: int = 4,
        max_tokens_per_min: int = 200_000,
        timeout_s: float = 90.0,
        max_attempts: int = 6,
        retry_base_s: float = 1.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.dim = dim
        self.batch_size = batch_size
        self.concurrency = concurrency
        self.timeout_s = timeout_s
        self.max_attempts = max_attempts
        self.retry_base_s = retry_base_s
        self.client = client
        self._client = client
        self._bucket = _TokenBucket(max_tokens_per_min)
        self._floor_tpm = 20_000

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _shrink_rate(self, detail: str) -> None:
        """遇到 TPM 429 就自适应下调速率，而不是死等同一个限流点。"""
        if "TPM" not in detail and "rate limit" not in detail.lower():
            return
        new_max = max(self._floor_tpm, self._bucket.max // 2)
        if new_max < self._bucket.max:
            self._bucket.max = new_max
            self._bucket.reset()

    async def _post_batch(self, http: httpx.AsyncClient, batch: list[str]) -> EmbeddingResult:
        payload = {"model": self.model, "input": batch, "encoding_format": "float"}
        last_error: Exception | None = None
        await self._bucket.acquire(_approx_tokens(batch))

        for attempt in range(self.max_attempts):
            try:
                response = await http.post(
                    f"{self.base_url}/embeddings", json=payload, headers=self._headers()
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
            else:
                if response.status_code == 200:
                    body = response.json()
                    rows = sorted(body["data"], key=lambda r: r.get("index", 0))
                    vectors = [row["embedding"] for row in rows]
                    if len(vectors) != len(batch):
                        raise EmbeddingError(
                            f"返回条数不符：请求 {len(batch)} 条，返回 {len(vectors)} 条"
                        )
                    bad = [i for i, v in enumerate(vectors) if len(v) != self.dim]
                    if bad:
                        raise EmbeddingError(
                            f"向量维度不符：模型 {self.model} 期望 {self.dim} 维，"
                            f"实际 {len(vectors[bad[0]])} 维（第 {bad[0]} 条）。"
                            f"换模型必须改 schema 并重灌全库。"
                        )
                    usage = body.get("usage") or {}
                    tokens = usage.get("prompt_tokens") or usage.get("total_tokens") or 0
                    return EmbeddingResult(vectors=vectors, total_tokens=int(tokens))

                detail = response.text[:300]
                if response.status_code in (429, 500, 502, 503, 504):
                    last_error = EmbeddingError(f"HTTP {response.status_code}: {detail}")
                    if response.status_code == 429:
                        self._shrink_rate(detail)
                    retry_after = response.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit():
                        await asyncio.sleep(min(int(retry_after), 60))
                        continue
                else:
                    hint = ""
                    if response.status_code in (401, 403):
                        hint = (
                            "（鉴权失败：确认 Key 与 BASE_URL 是否同一站点，"
                            ".cn 与 .com 的 Key 不通用）"
                        )
                    raise EmbeddingError(f"HTTP {response.status_code}: {detail}{hint}")

            # 429 的等待要更长：TPM 窗口是 60 秒，1s/2s 的重试毫无意义
            delay = self.retry_base_s * (2**attempt)
            if last_error is not None and "429" in str(last_error):
                # 429 是 TPM 窗口问题：默认至少等 5s，且随重试次数递增
                delay = max(delay, 5.0 * (attempt + 1) * min(1.0, self.retry_base_s))
            await asyncio.sleep(min(delay, 30.0))

        raise EmbeddingError(f"重试 {self.max_attempts} 次仍失败：{last_error}")

    async def embed(self, texts: list[str]) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult(vectors=[], total_tokens=0)
        batches = [texts[i : i + self.batch_size] for i in range(0, len(texts), self.batch_size)]
        semaphore = asyncio.Semaphore(self.concurrency)
        owned = self._client is None
        http = self._client or httpx.AsyncClient(timeout=self.timeout_s)

        async def run(batch: list[str]) -> EmbeddingResult:
            async with semaphore:
                return await self._post_batch(http, batch)

        try:
            results = await asyncio.gather(*(run(b) for b in batches))
        finally:
            if owned:
                await http.aclose()

        vectors: list[list[float]] = []
        tokens = 0
        for result in results:
            vectors.extend(result.vectors)
            tokens += result.total_tokens
        return EmbeddingResult(vectors=vectors, total_tokens=tokens)


def build_embedder(settings: Settings, *, use_mock: bool = False) -> EmbeddingProvider:
    """按 .env 装配真实或 Mock Embedding。"""
    if use_mock:
        return MockEmbedding()
    if not settings.siliconflow_api_key:
        raise EmbeddingError(
            "SILICONFLOW_API_KEY 为空：请在 .env 填入 Key，或用 --mock 先用假向量跑通链路"
        )
    return SiliconFlowEmbedding(
        base_url=settings.siliconflow_base_url,
        api_key=settings.siliconflow_api_key,
        model=settings.embedding_model,
        concurrency=settings.embedding_concurrency,
        batch_size=settings.embedding_batch_size,
        max_tokens_per_min=settings.embedding_max_tpm,
    )


__all__ = [
    "EmbeddingError",
    "EmbeddingProvider",
    "EmbeddingResult",
    "MockEmbedding",
    "SiliconFlowEmbedding",
    "build_embedder",
]
