"""E6：LightRAG（图增强）隔离对拍适配器。

只用于对照组，不并入主链路：
- lightrag-hku 是可选依赖，本模块延迟导入，没装也不影响主流程；
- 建图需要对每个 chunk 调 LLM 做实体/关系抽取，成本远高于向量索引，
  所以只在一个「核心多跳子集」上建图（配置注释里的坑 #11）；
- 评测不拿它的 chunk_id 和我们的 span 比（口径不同），而是比较
  「返回上下文里是否包含 gold 证据引文」+ 查询延迟。
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from domain_rag.core.settings import Settings
from domain_rag.providers.embedding import build_embedder


class LightRAGUnavailable(RuntimeError):
    pass


class LightRAGAdapter:
    def __init__(
        self,
        settings: Settings,
        working_dir: str | Path,
        *,
        mode: str = "mix",
        llm_model: str | None = None,
    ) -> None:
        self._settings = settings
        self._working_dir = Path(working_dir)
        self._mode = mode
        self._llm_model = llm_model or settings.router_model
        self._rag = None
        self._embedder = build_embedder(settings)
        self._inserted_path = self._working_dir / "inserted_docs.json"
        self._inserted: dict[str, str] = self._load_inserted()

    @property
    def working_dir(self) -> Path:
        return self._working_dir

    def _load_inserted(self) -> dict[str, str]:
        if self._inserted_path.exists():
            try:
                return json.loads(self._inserted_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def _save_inserted(self) -> None:
        self._working_dir.mkdir(parents=True, exist_ok=True)
        tmp = self._inserted_path.with_suffix(".part")
        tmp.write_text(json.dumps(self._inserted, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self._inserted_path)

    async def initialize(self) -> None:
        """按需创建 LightRAG 实例并初始化存储。"""
        if self._rag is not None:
            return
        try:
            from lightrag import LightRAG
            from lightrag.llm.openai import openai_complete_if_cache
            from lightrag.utils import EmbeddingFunc
        except ImportError as exc:  # pragma: no cover - 取决于可选依赖
            raise LightRAGUnavailable(
                "未安装 lightrag-hku。运行 `uv sync --extra graph` 后重试"
            ) from exc

        settings = self._settings
        if not settings.siliconflow_api_key:
            raise LightRAGUnavailable("缺少 SILICONFLOW_API_KEY，LightRAG 无法调用 LLM/Embedding")

        base_url = settings.siliconflow_base_url.rstrip("/")
        api_key = settings.siliconflow_api_key
        model = self._llm_model

        async def llm_model_func(
            prompt: str,
            system_prompt: str | None = None,
            history_messages: list[dict] | None = None,
            **kwargs: object,
        ) -> str:
            return await openai_complete_if_cache(
                model,
                prompt,
                system_prompt=system_prompt,
                history_messages=history_messages or [],
                base_url=base_url,
                api_key=api_key,
                timeout=60,
                **kwargs,
            )

        async def embed_func(texts: list[str], **kwargs: object) -> np.ndarray:
            result = await self._embedder.embed(texts)
            return np.array(result.vectors, dtype=np.float32)

        self._working_dir.mkdir(parents=True, exist_ok=True)
        self._rag = LightRAG(
            working_dir=str(self._working_dir),
            llm_model_func=llm_model_func,
            embedding_func=EmbeddingFunc(
                embedding_dim=self._embedder.dim,
                max_token_size=8192,
                func=embed_func,
            ),
            llm_model_name=model,
            llm_model_max_async=2,
            embedding_func_max_async=2,
            max_parallel_insert=1,
            enable_llm_cache=True,
        )
        await self._rag.initialize_storages()

    async def insert_documents(self, docs: list[tuple[str, str]]) -> int:
        """写入尚未建图的文档；返回本次实际写入的篇数。"""
        await self.initialize()
        pending = [
            (doc_id, text)
            for doc_id, text in docs
            if self._inserted.get(doc_id) != _hash(text)
        ]
        if not pending:
            return 0

        await self._rag.ainsert(
            input=[text for _, text in pending],
            ids=[doc_id for doc_id, _ in pending],
        )
        for doc_id, text in pending:
            self._inserted[doc_id] = _hash(text)
        self._save_inserted()
        return len(pending)

    async def query_context(self, question: str, *, only_need_context: bool = True) -> str:
        await self.initialize()
        from lightrag import QueryParam

        result = await self._rag.aquery(
            question,
            param=QueryParam(
                mode=self._mode,
                only_need_context=only_need_context,
                include_references=False,
            ),
        )
        return str(result or "")

    async def timed_query_context(self, question: str) -> tuple[str, float]:
        started = time.perf_counter()
        context = await self.query_context(question)
        return context, round(time.perf_counter() - started, 3)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
