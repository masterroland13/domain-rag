"""严格引用 Prompt 的构造。

每条规则都对应一个失败模式：
- 只允许使用给定资料 —— 抑制幻觉（FM-01）；
- 每个事实句必须带 [cN] —— 让"无依据断言"可被机器检出（FM-02）；
- 资料不足必须输出 NO_EVIDENCE —— 给模型一个明确的"拒答出口"，
  否则模型倾向于硬凑一个看起来合理的答案；
- 显式给出可用编号范围 —— 显著降低编造编号的概率。
"""

from __future__ import annotations

from domain_rag.retrieval.context_builder import ContextBlock

NO_EVIDENCE_TOKEN = "NO_EVIDENCE"

SYSTEM_PROMPT = """你是严谨的技术问答助手，只能依据<资料>回答。

硬性规则：
1. 每一句陈述事实的话后面必须紧跟引用编号，格式为 [c1]、[c2]；编号必须来自资料中实际给出的编号。
2. 禁止使用资料之外的知识补充，禁止猜测，禁止编造引用编号。
3. 如果资料不足以回答，直接输出 NO_EVIDENCE，不要解释、不要道歉、不要编造。
4. 如果资料中有"已废弃"标注，以"现行"版本为准，并可说明变更点。
5. 用中文回答，简洁准确，不要复述问题。"""

STRICT_SUFFIX = (
    "\n\n上一次回答未通过引用校验（存在编造编号或缺少引用）。"
    "请重新作答：每个事实句都必须带资料中真实存在的编号，否则只输出 NO_EVIDENCE。"
)


def build_messages(
    question: str, blocks: list[ContextBlock], *, strict: bool = False
) -> list[dict[str, str]]:
    material = "\n\n".join(block.text for block in blocks) or "（无资料）"
    handles = ", ".join(block.handle for block in blocks) or "无"
    user = (
        f"<资料>\n{material}\n</资料>\n\n"
        f"<问题>\n{question}\n</问题>\n\n"
        f"可用引用编号仅限：{handles}"
        f"{STRICT_SUFFIX if strict else ''}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
