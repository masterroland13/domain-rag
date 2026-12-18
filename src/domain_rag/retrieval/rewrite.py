"""查询改写 + 多查询扩展（E4/E5）。

设计要点：
- **必须保留精确标识符**：RFC 编号、API 名、参数名改写丢了就检索不到——
  这是 E4 的主要风险，prompt 里显式禁止改这些 token；
- 返回结果总是以原问题开头，改写只是**补充**，不是替换（防止改写失败把正确查询丢掉）；
- 解析失败 / 模型异常一律退回 `[question]`，不让改写把整条评测链路拖垮。
"""

from __future__ import annotations

import json
import re

from domain_rag.providers.llm import ChatProvider

SYSTEM = (
    "You rewrite search queries for a technical documentation retrieval system. "
    "Return ONLY a JSON array of strings, no prose, no markdown fences."
)

PROMPT = """Generate up to {extra} alternative search queries for the question below.

Rules:
- Keep every exact identifier unchanged: RFC numbers (RFC 793), version numbers,
  API names, parameter names, command names, quoted terms.
- Each variant should expand an abbreviation or add domain vocabulary that would
  appear in technical documentation.
- Do NOT answer the question. Do NOT add facts that are not in the question.

Question: {question}

Return a JSON array with at most {extra} strings."""

# 丢弃明显不可用的改写：太长、太短、没有实质内容
_MIN_LEN = 8
_MAX_LEN = 240


def parse_queries(text: str, original: str, max_queries: int) -> list[str]:
    """把模型输出解析成查询列表；永远包含原问题，最多 max_queries 条。"""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-z]*\n?", "", cleaned).rstrip("`").strip()

    candidates: list[str] = []
    data = None
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        # 模型偶尔在数组前后加说明，尝试抠出第一个 JSON 数组
        start, end = cleaned.find("["), cleaned.rfind("]")
        if start >= 0 and end > start:
            try:
                data = json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                data = None

    if isinstance(data, list):
        candidates = [str(item).strip() for item in data if isinstance(item, str)]
    elif isinstance(data, dict):
        raw = data.get("queries") or data.get("questions") or []
        if isinstance(raw, list):
            candidates = [str(item).strip() for item in raw]

    result = [original]
    seen = {original.strip().lower()}
    for cand in candidates:
        if len(result) >= max_queries:
            break
        if not (_MIN_LEN <= len(cand) <= _MAX_LEN):
            continue
        key = cand.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(cand)
    return result


def _protected_tokens(question: str) -> set[str]:
    """问题里的精确标识符（编号 / 引号词 / 反引号词），用于检查改写有没有把它们弄丢。"""
    tokens: set[str] = set()
    pattern = re.compile(r'[A-Za-z]+\s?\d{2,5}|"([^"]{2,60})"|`([^`]{2,60})`')
    for match in pattern.finditer(question):
        quoted = match.group(1) or match.group(2)
        token = quoted if quoted else match.group(0)
        if token.strip():
            tokens.add(token.strip().lower())
    return tokens


def preserves_identifiers(candidate: str, question: str) -> bool:
    """改写结果必须保留原问题里的编号/引号标识符。

    例如 `What does RFC 9293 replace?` 改写成 `What replaced RFC 793?` 或者
    丢掉 `9293`，都会让 BM25 查错文档。宁可不采用这条改写。
    """
    protected = _protected_tokens(question)
    if not protected:
        return True
    low = candidate.lower()
    return all(token in low for token in protected)


class QueryRewriter:
    def __init__(
        self,
        chat: ChatProvider,
        *,
        max_queries: int = 3,
        temperature: float = 0.0,
    ) -> None:
        self._chat = chat
        self._max_queries = max(1, max_queries)
        self._temperature = temperature
        self._cache: dict[str, list[str]] = {}

    async def rewrite(self, question: str) -> list[str]:
        key = question.strip()
        if key in self._cache:
            return self._cache[key]

        if self._max_queries <= 1:
            result = [question]
            self._cache[key] = result
            return result

        extra = self._max_queries - 1
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": PROMPT.format(extra=extra, question=question)},
        ]
        try:
            reply = await self._chat.chat(
                messages, temperature=self._temperature, max_tokens=300
            )
            parsed = parse_queries(reply.text, question, self._max_queries)
        except Exception:  # noqa: BLE001 - 改写失败不能让整条评测崩
            parsed = [question]

        # 丢掉破坏精确标识符的改写（保留原问题）
        filtered = [question] + [
            q for q in parsed[1:] if preserves_identifiers(q, question)
        ]
        result = filtered[: self._max_queries]
        self._cache[key] = result
        return result
