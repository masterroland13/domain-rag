"""引用校验：回答里的编号必须真实存在于本次上下文。

两级校验对应 FM-02：
1. 硬校验（本模块）：正则抽取 [cN]，验证是否属于合法集合，且"有事实陈述必须有引用"；
2. 软校验（S4 的 RAGAS / 人工抽检）：核对引用内容是否真的支持该句陈述。
"""

from __future__ import annotations

import re

from domain_rag.core.types import VerifyResult
from domain_rag.generation.prompts import NO_EVIDENCE_TOKEN
from domain_rag.retrieval.context_builder import ContextBlock

_CITATION_RE = re.compile(r"\[(c\d+)\]")


def extract_citations(answer: str) -> list[str]:
    return _CITATION_RE.findall(answer)


def verify_answer(
    answer: str,
    blocks: list[ContextBlock],
    *,
    strict: bool = True,
) -> VerifyResult:
    valid = {block.handle for block in blocks}
    found = extract_citations(answer)
    invalid = sorted({handle for handle in found if handle not in valid})

    if invalid:
        return VerifyResult(
            ok=False,
            invalid_ids=invalid,
            has_any_citation=bool(found),
            reason=f"出现不存在的引用编号：{invalid}",
        )

    if NO_EVIDENCE_TOKEN in answer.upper():
        return VerifyResult(ok=True, has_any_citation=False, reason="模型主动拒答")

    if strict and not found:
        return VerifyResult(
            ok=False,
            invalid_ids=[],
            has_any_citation=False,
            reason="回答没有引用编号，无法验证依据",
        )

    return VerifyResult(ok=True, has_any_citation=bool(found), reason="")


def strip_invalid_citations(answer: str, blocks: list[ContextBlock]) -> str:
    valid = {block.handle for block in blocks}
    return _CITATION_RE.sub(lambda m: m.group(0) if m.group(1) in valid else "", answer)
