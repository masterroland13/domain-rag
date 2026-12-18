"""环境变量与运行期设置。"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = Field(
        default="postgresql://domain_rag:domain_rag@localhost:5433/domain_rag",
        description="PostgreSQL 连接串；Neon/Supabase 请带 ?sslmode=require",
    )

    siliconflow_base_url: str = "https://api.siliconflow.cn/v1"
    siliconflow_api_key: str = ""

    generation_base_url: str = "https://api.deepseek.com/v1"
    generation_api_key: str = ""

    embedding_model: str = "BAAI/bge-m3"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    router_model: str = "Qwen/Qwen2.5-7B-Instruct"
    generation_model: str = "deepseek-chat"

    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    # 向量化限流：免费/低档位账号有 TPM 上限，超了就是 429
    embedding_max_tpm: int = 100_000
    embedding_concurrency: int = 4
    embedding_batch_size: int = 16

    @property
    def is_neon_like(self) -> bool:
        """托管连接池需要关闭 asyncpg 语句缓存。"""
        host_part = self.database_url.split("@")[-1]
        return any(token in host_part for token in ("neon.tech", "pooler", "supabase.com"))


def get_settings() -> Settings:
    return Settings()
