"""FastAPI 服务入口。

S2 起 /api/v1/query 是真实链路：检索 → 重排（可选）→ 门控 → 组装 → 生成 → 引用校验。
未配置生成 Key 时返回 503 并给出可执行提示，而不是返回一个假的答案。

连接池按事件循环绑定：asyncpg 的连接不能跨 loop 复用，
否则会出现 `another operation is in progress`（TestClient 每个请求一个新 loop 时必现）。
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

import asyncpg
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from domain_rag import __version__
from domain_rag.api.deps import close_pool, get_pool, with_pool
from domain_rag.api.label import router as label_router
from domain_rag.core.config import DEFAULT_CONFIG_DIR, PipelineConfig, load_config
from domain_rag.core.db import healthcheck
from domain_rag.core.settings import get_settings
from domain_rag.core.types import QueryResponse
from domain_rag.pipeline import RagPipeline
from domain_rag.providers.embedding import EmbeddingError, build_embedder
from domain_rag.providers.llm import ChatError, EchoChat, build_chat

STARTED_AT = time.time()


@asynccontextmanager
async def lifespan(_: FastAPI):
    """启动时尝试建池；数据库不可用也不阻止服务起来（探活会报 degraded）。"""
    try:
        await get_pool()
    except Exception:
        pass
    yield
    await close_pool()


app = FastAPI(
    title="domain-rag",
    version=__version__,
    description="AI / 网络工程 / 软件工程三领域 RAG 检索与评测服务",
    lifespan=lifespan,
)
app.include_router(label_router)


def _load_named_config(name: str) -> PipelineConfig:
    path = DEFAULT_CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        available = sorted(p.stem for p in DEFAULT_CONFIG_DIR.glob("*.yaml"))
        raise HTTPException(404, f"未知实验配置 {name!r}，可用：{available}")
    return load_config(path)


@app.get("/healthz")
async def healthz() -> dict[str, object]:
    settings = get_settings()
    db_state: dict[str, object]
    try:

        async def _probe(pool: asyncpg.Pool) -> dict[str, object]:
            return await healthcheck(pool)

        db_state = {"reachable": True, **await with_pool(_probe)}
    except Exception as exc:  # 探活接口不应因数据库不可用而 500
        db_state = {"reachable": False, "error": f"{type(exc).__name__}: {exc}"}

    cfg = load_config(DEFAULT_CONFIG_DIR / "e0_baseline.yaml")
    return {
        "status": "ok" if db_state["reachable"] else "degraded",
        "version": __version__,
        "uptime_s": round(time.time() - STARTED_AT, 1),
        "database_target": settings.database_url.split("@")[-1],
        "db": db_state,
        "default_config": {"name": cfg.name, "fingerprint": cfg.fingerprint()},
        "providers": {
            "embedding_key": bool(settings.siliconflow_api_key),
            "generation_key": bool(settings.generation_api_key),
        },
    }


@app.get("/metrics")
async def metrics() -> dict[str, object]:
    cfg = load_config(DEFAULT_CONFIG_DIR / "e0_baseline.yaml")
    return {
        "config": cfg.model_dump(mode="json"),
        "config_fingerprint": cfg.fingerprint(),
        "uptime_s": round(time.time() - STARTED_AT, 1),
    }


class QueryRequest(BaseModel):
    question: str
    config_name: str = "e0_baseline"
    offline: bool = False  # 无生成 Key 时用离线复述器演示链路


@app.post("/api/v1/query", response_model=QueryResponse)
async def query(req: QueryRequest) -> QueryResponse:
    cfg = _load_named_config(req.config_name)
    settings = get_settings()

    try:
        embedder = build_embedder(settings)
    except EmbeddingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if req.offline:
        chat = EchoChat()
    else:
        try:
            chat = build_chat(settings)
        except ChatError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    async def _run(pool: asyncpg.Pool) -> QueryResponse:
        from domain_rag.eval.runner import apply_retrieval_wrappers, build_retriever
        from domain_rag.providers.rerank import build_reranker

        base = build_retriever(cfg, pool, embedder)
        retrieve = apply_retrieval_wrappers(cfg, base, settings)
        rerank_fn = build_reranker(settings) if cfg.rerank.enabled else None
        if cfg.retrieval.metadata_boost and rerank_fn is not None:
            from domain_rag.retrieval.metadata import MetadataBooster

            booster = MetadataBooster(pool)
            base_rerank = rerank_fn

            async def rerank_fn(question, chunks, top_n):  # type: ignore[misc]
                ranked = await base_rerank(question, chunks, top_n)
                return await booster(question, ranked)

        pipeline = RagPipeline(cfg, retrieve=retrieve, chat=chat, rerank=rerank_fn)
        return await pipeline.answer(req.question)

    return await with_pool(_run)
