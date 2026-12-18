"""Embedding Provider：批处理、维度校验、鉴权提示与 429 重试。"""

from __future__ import annotations

import httpx
import pytest
import respx

from domain_rag.providers.embedding import (
    EmbeddingError,
    MockEmbedding,
    SiliconFlowEmbedding,
    build_embedder,
)

BASE = "https://api.siliconflow.cn/v1"


def _payload(n: int, dim: int = 4) -> dict:
    return {
        "data": [{"index": i, "embedding": [0.1] * dim} for i in range(n)],
        "usage": {"prompt_tokens": 10 * n},
    }


@pytest.mark.asyncio
async def test_mock_is_deterministic_and_normalized() -> None:
    embedder = MockEmbedding(dim=8)
    a = await embedder.embed(["同一段文本"])
    b = await embedder.embed(["同一段文本"])
    assert a.vectors == b.vectors
    assert len(a.vectors[0]) == 8
    norm = sum(v * v for v in a.vectors[0]) ** 0.5
    assert abs(norm - 1.0) < 1e-6


@respx.mock
@pytest.mark.asyncio
async def test_batches_are_split_and_merged_in_order() -> None:
    route = respx.post(f"{BASE}/embeddings").mock(
        side_effect=[
            httpx.Response(200, json=_payload(2)),
            httpx.Response(200, json=_payload(2)),
            httpx.Response(200, json=_payload(1)),
        ]
    )
    embedder = SiliconFlowEmbedding(
        base_url=BASE, api_key="k", model="BAAI/bge-m3", dim=4, batch_size=2, concurrency=1
    )
    result = await embedder.embed(["a", "b", "c", "d", "e"])

    assert len(result.vectors) == 5
    assert result.total_tokens == 50
    assert route.call_count == 3


@respx.mock
@pytest.mark.asyncio
async def test_dim_mismatch_fails_loudly() -> None:
    respx.post(f"{BASE}/embeddings").mock(
        return_value=httpx.Response(200, json=_payload(1, dim=3))
    )
    embedder = SiliconFlowEmbedding(
        base_url=BASE, api_key="k", model="BAAI/bge-m3", dim=1024, batch_size=8
    )
    with pytest.raises(EmbeddingError, match="向量维度不符"):
        await embedder.embed(["x"])


@respx.mock
@pytest.mark.asyncio
async def test_auth_failure_mentions_site_mismatch() -> None:
    respx.post(f"{BASE}/embeddings").mock(
        return_value=httpx.Response(401, text="invalid api key")
    )
    embedder = SiliconFlowEmbedding(base_url=BASE, api_key="k", model="m", dim=4)
    with pytest.raises(EmbeddingError, match="cn 与 .com 的 Key 不通用"):
        await embedder.embed(["x"])


@respx.mock
@pytest.mark.asyncio
async def test_retries_on_429_then_succeeds() -> None:
    respx.post(f"{BASE}/embeddings").mock(
        side_effect=[
            httpx.Response(429, text="rate limited"),
            httpx.Response(200, json=_payload(1)),
        ]
    )
    embedder = SiliconFlowEmbedding(
        base_url=BASE, api_key="k", model="m", dim=4, max_attempts=3, retry_base_s=0.001
    )
    result = await embedder.embed(["x"])
    assert len(result.vectors) == 1


def test_rate_limiter_shrinks_on_tpm_429() -> None:
    embedder = SiliconFlowEmbedding(
        base_url=BASE, api_key="k", model="m", dim=4, max_tokens_per_min=200_000
    )
    embedder._shrink_rate("rate limiting. Details: TPM limit reached.")
    assert embedder._bucket.max == 100_000
    embedder._shrink_rate("HTTP 500 internal error")
    assert embedder._bucket.max == 100_000, "非限流错误不应下调速率"


def test_build_embedder_requires_key() -> None:
    class S:
        siliconflow_base_url = BASE
        siliconflow_api_key = ""
        embedding_model = "BAAI/bge-m3"

    with pytest.raises(EmbeddingError, match="SILICONFLOW_API_KEY"):
        build_embedder(S())

    mock = build_embedder(S(), use_mock=True)
    assert isinstance(mock, MockEmbedding)
