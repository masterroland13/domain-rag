"""成本归集：把每次请求的钱按环节算清楚（面试必答题：省在哪一层）。

单价单位：人民币 / 每 100 万 token。数值需按服务商最新价目表核对后修改。
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

DEFAULT_PRICING_PATH = Path(__file__).resolve().parents[3] / "configs" / "pricing.yaml"


class LlmPrice(BaseModel):
    input_per_1m: float
    output_per_1m: float


class TokenPrice(BaseModel):
    """Embedding / Rerank 这类只按输入 token 计费的模型。"""

    input_per_1m: float


class PricingTable(BaseModel):
    currency: str = "CNY"
    llm: dict[str, LlmPrice] = Field(default_factory=dict)
    embedding: dict[str, TokenPrice] = Field(default_factory=dict)
    rerank: dict[str, TokenPrice] = Field(default_factory=dict)

    def _lookup(self, bucket: str, model: str) -> BaseModel:
        table = getattr(self, bucket)
        if model not in table:
            raise KeyError(
                f"模型 {model!r} 未在 {bucket} 价格表中登记；"
                f"请补充 configs/pricing.yaml，现有键：{sorted(table)}"
            )
        return table[model]

    def llm_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        price: LlmPrice = self._lookup("llm", model)  # type: ignore[assignment]
        cost = (
            input_tokens * price.input_per_1m + output_tokens * price.output_per_1m
        ) / 1_000_000
        return round(cost, 6)

    def embedding_cost(self, model: str, tokens: int) -> float:
        price: TokenPrice = self._lookup("embedding", model)  # type: ignore[assignment]
        return round(tokens * price.input_per_1m / 1_000_000, 6)

    def rerank_cost(self, model: str, tokens: int) -> float:
        price: TokenPrice = self._lookup("rerank", model)  # type: ignore[assignment]
        return round(tokens * price.input_per_1m / 1_000_000, 6)


class CostAccumulator(BaseModel):
    """按阶段累加，输出结构化成本账，便于落库与出报表。"""

    stages: dict[str, float] = Field(default_factory=dict)

    def add(self, stage: str, amount: float) -> None:
        self.stages[stage] = round(self.stages.get(stage, 0.0) + amount, 6)

    @property
    def total(self) -> float:
        return round(sum(self.stages.values()), 6)

    def to_dict(self) -> dict[str, float]:
        return {**self.stages, "total": self.total}


def load_pricing(path: str | Path = DEFAULT_PRICING_PATH) -> PricingTable:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: 价格表必须是 YAML 映射")
    return PricingTable(**raw)
