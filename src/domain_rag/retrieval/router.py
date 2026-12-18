"""领域路由（E5）：判断问题属于哪个领域，用于软加权。

为什么是软加权而不是硬过滤：
硬过滤会杀死跨域问题（多跳题本来就需要多篇文档甚至多个领域），
而且路由本身也会错——置信度低时必须回退全库。所以这里只在
「单一领域且置信度 ≥ confidence_min」时给该领域 chunk 加权，不做剔除。
"""

from __future__ import annotations

import json
import re

from domain_rag.core.types import Domain, RouteDecision
from domain_rag.providers.llm import ChatProvider

SYSTEM = (
    "You classify a technical question into domains. "
    "Valid domains: ai, network, se. "
    "Return ONLY a JSON object, no prose, no markdown fences."
)

PROMPT = """Classify this question into one or more domains.

Domains:
- ai: LLM applications, RAG, agents, prompt/context engineering, embeddings, vector search
- network: protocols and standards (TCP, HTTP, TLS, DNS, BGP, OSPF, SNMP, QUIC), RFCs,
  routing, network security mechanisms such as OAuth/JWT tokens and TLS handshakes
- se: general software engineering, programming languages, frameworks, testing, CI/CD,
  deployment, code architecture

Important distinctions:
- OAuth, JWT, bearer tokens, HTTP headers, TLS, DNS → network
- CI/CD pipelines, Python/JS code, SQL, containers → se
- Dify/FastAPI/LightRAG usage questions → ai

Question: {question}

Return JSON: {{"domains": ["ai"], "confidence": 0.0-1.0, "reason": "short"}}
Use more than one domain only when the question genuinely spans them."""

_VALID = {d.value for d in Domain}


def parse_route(text: str) -> RouteDecision:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-z]*\n?", "", cleaned).rstrip("`").strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            return RouteDecision(reason="路由输出无法解析")
        try:
            data = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return RouteDecision(reason="路由输出无法解析")

    if not isinstance(data, dict):
        return RouteDecision(reason="路由输出不是对象")

    raw_domains = data.get("domains") or []
    if isinstance(raw_domains, str):
        raw_domains = [raw_domains]
    domains = [Domain(d) for d in raw_domains if str(d).lower() in _VALID]

    try:
        confidence = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(confidence, 1.0))

    return RouteDecision(
        domains=domains,
        confidence=confidence,
        reason=str(data.get("reason", ""))[:200],
    )


class DomainRouter:
    def __init__(self, chat: ChatProvider) -> None:
        self._chat = chat
        self._cache: dict[str, RouteDecision] = {}

    async def route(self, question: str) -> RouteDecision:
        key = question.strip()
        if key in self._cache:
            return self._cache[key]
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": PROMPT.format(question=question)},
        ]
        try:
            reply = await self._chat.chat(messages, temperature=0.0, max_tokens=150)
            decision = parse_route(reply.text)
        except Exception:  # noqa: BLE001 - 路由失败等价于「低置信」→ 不加权
            decision = RouteDecision(reason="路由调用失败")
        self._cache[key] = decision
        return decision
