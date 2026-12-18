"""LLM Provider：OpenAI 兼容 /chat/completions。

与 Embedding 同样的原则：并发控流、可重试错误才重试、鉴权错误给出可执行提示、
绝不吞掉供应商的错误正文（否则排查 401/模型名写错会非常痛苦）。
"""

from __future__ import annotations

import asyncio
from typing import Protocol

import httpx
from pydantic import BaseModel

from domain_rag.core.settings import Settings


class ChatResult(BaseModel):
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ChatProvider(Protocol):
    model: str

    async def chat(self, messages: list[dict[str, str]], **kwargs: object) -> ChatResult: ...


class ChatError(RuntimeError):
    pass


class OpenAIChat:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 90.0,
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

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 900,
    ) -> ChatResult:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        owned = self._client is None
        http = self._client or httpx.AsyncClient(timeout=self.timeout_s)
        last_error: Exception | None = None
        try:
            for attempt in range(self.max_attempts):
                try:
                    response = await http.post(
                        f"{self.base_url}/chat/completions", json=payload, headers=self._headers()
                    )
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_error = exc
                else:
                    if response.status_code == 200:
                        body = response.json()
                        choices = body.get("choices") or []
                        if not choices:
                            raise ChatError(f"返回无 choices：{body}")
                        text = (choices[0]["message"].get("content") or "").strip()
                        usage = body.get("usage") or {}
                        return ChatResult(
                            text=text,
                            prompt_tokens=int(usage.get("prompt_tokens") or 0),
                            completion_tokens=int(usage.get("completion_tokens") or 0),
                        )
                    detail = response.text[:400]
                    if response.status_code in (429, 500, 502, 503, 504):
                        last_error = ChatError(f"HTTP {response.status_code}: {detail}")
                    else:
                        hint = ""
                        if response.status_code in (401, 403):
                            hint = "（鉴权失败：检查 GENERATION_API_KEY 与 BASE_URL 是否匹配）"
                        elif response.status_code == 404:
                            hint = f"（404 常见于模型名写错：当前 model={self.model}）"
                        raise ChatError(f"HTTP {response.status_code}: {detail}{hint}")
                await asyncio.sleep(min(2**attempt, 8))
        finally:
            if owned:
                await http.aclose()

        raise ChatError(f"重试 {self.max_attempts} 次仍失败：{last_error}")


class MockChat:
    """测试用：按顺序返回固定文本，并记录收到的 messages。"""

    def __init__(self, replies: list[str] | str, model: str = "mock-chat") -> None:
        self.model = model
        self.replies = [replies] if isinstance(replies, str) else list(replies)
        self.calls: list[list[dict[str, str]]] = []
        self.prompt_tokens = 0

    async def chat(self, messages: list[dict[str, str]], **kwargs: object) -> ChatResult:
        self.calls.append(messages)
        self.prompt_tokens = sum(len(m["content"]) for m in messages)
        text = self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
        return ChatResult(text=text, prompt_tokens=self.prompt_tokens, completion_tokens=len(text))


class EchoChat:
    """离线演示用：把上下文里第一条资料正文复述并带上引用，不联网。"""

    model = "echo/offline"

    async def chat(self, messages: list[dict[str, str]], **kwargs: object) -> ChatResult:
        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        start = user.find("[c1]")
        body = ""
        if start >= 0:
            section = user[start + len("[c1]") :].split("</资料>")[0].strip()
            # 第一行是块头（文档/章节/状态），正文从第二行开始
            body = "\n".join(section.splitlines()[1:]).strip()
        text = f"{body[:200]} [c1]" if body else "NO_EVIDENCE"
        return ChatResult(text=text, prompt_tokens=len(user), completion_tokens=len(text))


def build_chat(settings: Settings, *, use_mock: bool = False) -> ChatProvider:
    if use_mock:
        return MockChat("NO_EVIDENCE")
    if not settings.generation_api_key:
        raise ChatError(
            "GENERATION_API_KEY 为空。两条路：\n"
            "  1) 去 platform.deepseek.com 申请 Key 填进 .env；\n"
            "  2) 复用已有 SILICONFLOW_API_KEY：把 GENERATION_BASE_URL 改成 "
            "https://api.siliconflow.cn/v1，GENERATION_API_KEY 填同一个 Key，"
            "GENERATION_MODEL 改成 deepseek-ai/DeepSeek-V3。"
        )
    return OpenAIChat(
        base_url=settings.generation_base_url,
        api_key=settings.generation_api_key,
        model=settings.generation_model,
    )


__all__ = [
    "ChatError",
    "ChatProvider",
    "ChatResult",
    "EchoChat",
    "MockChat",
    "OpenAIChat",
    "build_chat",
]
