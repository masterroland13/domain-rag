"""评测集标注的核心逻辑：引文定位、JSONL 读写、进度配额。

为什么放在包里而不是脚本里：
命令行工具和标注网页必须用**同一个**定位实现，
否则网页标出来的坐标和 CLI 校验出来的结果会不一致——这种不一致最难排查。
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from domain_rag.core.types import EvalEvidence, EvalItem

EVAL_DIR = Path(__file__).resolve().parents[3] / "data" / "eval"
CANDIDATES_PATH = EVAL_DIR / "eval_candidates.jsonl"
EVAL_SET_PATH = EVAL_DIR / "eval_set.jsonl"

CATEGORY_QUOTA: dict[str, int] = {
    "single_hop": 70,
    "multi_hop": 50,
    "homonym": 40,
    # 语料里真实存在 Obsoletes 关系的 RFC 只有 9 对，20 是够不到的指标；
    # 强行凑数会造假，所以按真实上限定 9。
    "version_conflict": 9,
    "unanswerable": 30,
}

CATEGORY_LABELS: dict[str, str] = {
    "single_hop": "单跳事实",
    "multi_hop": "跨文档多跳",
    "homonym": "同名异义",
    "version_conflict": "版本冲突",
    "unanswerable": "应拒答",
}

_IGNORABLE = {"\ufeff", "\u200b", "\u200c", "\u200d"}  # BOM / 零宽字符
_WHITESPACE = set(" \t\n\r\f\v\u00a0\u2007\u202f")  # 含 NBSP 等不换行空格


class SpanNotFound(ValueError):
    pass


class SaveResult(BaseModel):
    ok: bool
    qid: str
    span_start: int = 0
    span_end: int = 0
    quote: str = ""
    message: str = ""
    total: int = 0


def normalize_with_map(raw: str) -> tuple[str, list[int]]:
    """折叠空白与不可见字符，并保留「归一化位置 → 原位置」的映射。

    人工复制的引文一定和原文有差异：RFC 正文有换行与对齐空格、
    PowerShell 写文件带 BOM、网页复制会混入 NBSP 或零宽字符。
    折叠后匹配，仍能把边界精确映射回原文坐标。
    """
    out: list[str] = []
    mapping: list[int] = []
    prev_space = False
    for i, ch in enumerate(raw):
        if ch in _IGNORABLE:
            continue
        if ch in _WHITESPACE:
            if prev_space:
                continue
            out.append(" ")
            mapping.append(i)
            prev_space = True
        else:
            out.append(ch)
            mapping.append(i)
            prev_space = False
    return "".join(out), mapping


def normalize(text: str) -> str:
    return normalize_with_map(text)[0].strip()


def find_span(raw: str, quote: str, *, hint_start: int | None = None) -> tuple[int, int]:
    """在原文里定位引文，返回 (span_start, span_end)。

    `hint_start`：当同一句话在原文中出现多次时（如 RFC 里的重复示例），
    优先选离提示位置最近的那一处——网页标注会把鼠标选中的起点传进来。
    """
    target = quote.strip()
    if not target:
        raise SpanNotFound("引文不能为空")

    norm_raw, mapping = normalize_with_map(raw)
    norm_target = normalize(target)
    if not norm_target:
        raise SpanNotFound("引文去掉空白后为空")

    occurrences: list[int] = []
    cursor = 0
    while True:
        pos = norm_raw.find(norm_target, cursor)
        if pos < 0:
            break
        occurrences.append(pos)
        cursor = pos + 1

    if not occurrences:
        raise SpanNotFound(
            "没找到这段引文。常见原因：\n"
            "  1) 引文跨了两个页码，中间有页脚被清洗掉了；\n"
            "  2) 复制时混入了不同的引号/破折号/连字符字符；\n"
            "  3) 引文属于另一篇文档（先确认文档是否正确）；\n"
            "  4) 引文里手动改过词（标注必须逐字对应原文）。\n"
            "建议：缩短到 1–2 句，去掉开头的编号与缩进。"
        )

    pos = occurrences[0]
    if hint_start is not None and len(occurrences) > 1:
        pos = min(occurrences, key=lambda p: abs(mapping[p] - hint_start))

    start = mapping[pos]
    end = mapping[pos + len(norm_target) - 1] + 1
    # 归一化把引文两端的空白折成了一个空格，映射回来会多带一个空白字符；
    # 这里把边界收回到真实文本，保证 raw[start:end] 就是用户选中那句话。
    while start < end and raw[start] in _WHITESPACE:
        start += 1
    while end > start and raw[end - 1] in _WHITESPACE:
        end -= 1
    return start, end


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def load_candidates() -> list[dict]:
    return read_jsonl(CANDIDATES_PATH)


def load_eval_set(path: Path | None = None) -> list[dict]:
    """读取评测集；`path` 只给测试与离线实验用，默认走标准位置。"""
    return read_jsonl(path or EVAL_SET_PATH)


def upsert_item(item: EvalItem) -> int:
    rows = [row for row in load_eval_set() if row["qid"] != item.qid]
    rows.append(item.model_dump(mode="json"))
    write_jsonl(EVAL_SET_PATH, rows)
    return len(rows)


def build_item(
    *,
    qid: str,
    evidences: list[dict] | None = None,
    doc_id: str = "",
    raw_text: str = "",
    quote: str = "",
    start: int | None = None,
    end: int | None = None,
    answer: str = "",
    domain: str = "",
    phrases: list[str] | None = None,
    category: str = "",
    question: str = "",
    question_en: str = "",
    answerable: bool = True,
    notes: str = "",
    raw_lookup: dict[str, str] | None = None,
) -> EvalItem:
    """构造一条评测项。

    两种调用方式：
    - 单证据：传 doc_id/raw_text/quote(+start/end)，内部定位并构造一条证据；
    - 多证据：传 evidences=[{doc_id, quote, start?, end?}] 与 raw_lookup={doc_id: raw_text}，
      逐条定位。多跳题需要 2 条以上证据。
    """
    built: list[EvalEvidence] = []

    if evidences:
        lookup = raw_lookup or {}
        for ev in evidences:
            ev_doc = ev["doc_id"]
            ev_raw = lookup.get(ev_doc)
            if ev_raw is None:
                raise SpanNotFound(f"缺少文档原文：{ev_doc}")
            ev_quote = ev.get("quote", "")
            span_start, span_end = _resolve_span(
                ev_raw, ev_quote, ev.get("start"), ev.get("end")
            )
            built.append(
                EvalEvidence(
                    doc_id=ev_doc,
                    span_start=span_start,
                    span_end=span_end,
                    key_phrases=ev.get("key_phrases") or [],
                    quote=ev_raw[span_start:span_end],
                )
            )
    elif doc_id:
        span_start, span_end = _resolve_span(raw_text, quote, start, end)
        built.append(
            EvalEvidence(
                doc_id=doc_id,
                span_start=span_start,
                span_end=span_end,
                key_phrases=phrases or [],
                quote=raw_text[span_start:span_end],
            )
        )

    return EvalItem(
        qid=qid,
        category=category or "single_hop",
        expected_domain=domain or None,
        question=question or "（缺少问题文本）",
        question_en=question_en,
        answerable=answerable,
        gold_answer=answer,
        gold_evidences=built,
        notes=notes,
    )


def _resolve_span(raw_text: str, quote: str, start: int | None, end: int | None) -> tuple[int, int]:
    """前端选区可信就用它，否则按引文重新定位。"""
    if start is not None and end is not None and 0 <= start < end <= len(raw_text):
        selected = raw_text[start:end]
        if normalize(selected) and normalize(selected) == normalize(quote):
            return int(start), int(end)
    return find_span(raw_text, quote, hint_start=start)


def quota_progress(rows: list[dict]) -> dict[str, dict[str, int]]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    return {
        name: {"current": counts.get(name, 0), "target": target}
        for name, target in CATEGORY_QUOTA.items()
    }


def pending_candidates() -> list[dict]:
    labelled = {row["qid"] for row in load_eval_set()}
    return [row for row in load_candidates() if row["qid"] not in labelled]


def labelled_candidates() -> list[dict]:
    """已标注的条目 + 对应的候选元数据，供「已完成 / 重标」使用。"""
    candidates = {row["qid"]: row for row in load_candidates()}
    out: list[dict] = []
    for item in load_eval_set():
        base = candidates.get(item["qid"], {})
        out.append(
            {
                "qid": item["qid"],
                "category": item["category"],
                "category_label": CATEGORY_LABELS.get(item["category"], item["category"]),
                "question": item.get("question", ""),
                "answerable": item.get("answerable", True),
                "evidence_count": len(item.get("gold_evidences") or []),
                "sense": base.get("sense", ""),
                "expected_evidence_count": base.get("expected_evidence_count", 1),
            }
        )
    return out


def merge_evidence(item: EvalItem, evidence: EvalEvidence) -> EvalItem:
    """把一条证据并入已有条目：同一文档则替换，不同文档则追加。

    这是多跳题的关键——不能整条覆盖，否则第一条会丢。
    """
    evidences = [e for e in item.gold_evidences if e.doc_id != evidence.doc_id]
    evidences.append(evidence)
    evidences.sort(key=lambda e: e.doc_id)
    return item.model_copy(update={"gold_evidences": evidences})


def get_item(qid: str) -> dict | None:
    for row in load_eval_set():
        if row["qid"] == qid:
            return row
    return None


def delete_item(qid: str) -> int:
    rows = [row for row in load_eval_set() if row["qid"] != qid]
    write_jsonl(EVAL_SET_PATH, rows)
    return len(rows)
