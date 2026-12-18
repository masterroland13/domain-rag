"""自动挑出「最可能是证据的那句话」。

为什么需要它：语料里 RFC 动辄十几万字，让人自己滚全文找一句话，
是整条标注链路里最慢的一环。索引已经建好（tsvector + 子块 span），
所以可以先用全文检索把范围缩到两三个段落，再在段落里挑最像答案的句子。
标注者从「读全文」变成「确认这 3 句对不对」。

关键约束：返回的坐标必须能直接当 Gold 证据。因此所有位置都从
`child_chunks.span_start` 起算——入库时已校验过 `content == raw_text[span_start:span_end]`，
所以 `span_start + 段内偏移` 一定落在 `raw_text` 的真实字符上，无需再抓全文。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# 「a」「the」「compare」这类词对检索没有区分度，纯噪声
STOPWORDS = frozenset(
    """
a an the is are was were be been being of to in on at for by with from and or but if
then than that this these those it its as into over under about after before between
during while not no all any each every some such only also more most other others
what which who whom whose how does do did can could should would may might must will
shall explain describe compare meaning mean means role work works using use used given
provide provided question answer document documents please cite citing source sources
domain list example examples differ difference differences relate related following
rfc ietf request comments comment section sections page pages
""".split()
)

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9+#._-]{2,}")
_NUMBER = re.compile(r"(?<![A-Za-z0-9])(\d{3,5})(?![0-9])")
# 题面里常写 `rfc793`，但文档里写的是 `RFC 793`，直接检索匹配不到。
# 这里把连写编号拆出来，保证两种写法都能命中。
_DOCID = re.compile(r"\b[a-z]{2,10}(\d{2,5})\b", re.IGNORECASE)
_QUOTED = re.compile(r'"([^"]{3,60})"|“([^”]{3,60})”|「([^」]{2,40})」')
_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n\s*\n")

# 单句最长展示长度：再长就不适合当「一眼能确认」的证据
MAX_SENTENCE = 620
MIN_SENTENCE = 24


@dataclass(slots=True)
class Suggestion:
    doc_id: str
    span_start: int
    span_end: int
    quote: str
    score: float
    terms: list[str]
    source: str  # bm25 / ilike / definition

    def as_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "span_start": self.span_start,
            "span_end": self.span_end,
            "quote": self.quote,
            "score": round(self.score, 2),
            "terms": self.terms,
            "source": self.source,
        }


def question_terms(question_en: str, sense: str = "", extra: list[str] | None = None) -> list[str]:
    """从英文题面抽出用于定位的判别性词。

    顺序即优先级：引号里的专名 > 编号（RFC 793）> 普通术语。
    打分时按长度加权，长词天然更具体。
    """
    terms: list[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        key = term.lower()
        if len(key) < 3 or key in seen or key in STOPWORDS:
            return
        seen.add(key)
        terms.append(key)

    for match in _QUOTED.finditer(question_en):
        quoted = next((g for g in match.groups() if g), "")
        if quoted:
            add(quoted.strip())

    for number in _NUMBER.findall(question_en):
        add(number)
    for number in _DOCID.findall(question_en):
        add(number)

    for word in _WORD.findall(question_en):
        if word.lower() in STOPWORDS:
            continue
        add(word)

    for word in (sense or "").split():
        if _WORD.fullmatch(word):
            add(word)

    for term in extra or []:
        add(term)

    # 长词优先：`handshake` 比 `tcp` 更能定位到那一句
    return sorted(terms, key=len, reverse=True)[:10]


def _sentences(text: str) -> list[tuple[int, int]]:
    """按句末标点与空行切句，返回段内 (start, end)。"""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _BOUNDARY.finditer(text):
        if match.start() > start:
            spans.append((start, match.start()))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))

    # RFC 正文是一行一句、偶尔没有句号，超长段再按换行切
    out: list[tuple[int, int]] = []
    for seg_start, seg_end in spans:
        while seg_end - seg_start > MAX_SENTENCE:
            cut = text.rfind("\n", seg_start + 160, seg_start + MAX_SENTENCE)
            if cut <= seg_start:
                cut = seg_start + MAX_SENTENCE
            out.append((seg_start, cut))
            seg_start = cut
        out.append((seg_start, seg_end))
    return out


_ARTICLES = ("a ", "an ", "the ", "defined ", "called ", "known ", "responsible ", "composed ")


def _is_definitional(sentence: str, terms: list[str]) -> bool:
    """判断这句是不是「X 是 一个 ……」式的定义句。

    不能只看句子里的 `is`：`Publish as a Knowledge Pipeline is available on
    Professional` 也含 is，但它是功能说明而不是定义。真正的定义句在
    `is/are` 后面紧跟冠词或 "defined/called/known"，这个模式区分度很高。
    """
    low = sentence.lower()
    for term in terms:
        for verb in (" is ", " are "):
            idx = low.find(verb)
            while idx >= 0:
                window = low[max(0, idx - 80) : idx]
                tail = low[idx + len(verb) : idx + len(verb) + 14]
                if term in window and tail.startswith(_ARTICLES):
                    return True
                idx = low.find(verb, idx + 1)
    return False


def _score(sentence: str, terms: list[str], hits: list[str], offset: int = 0) -> float:
    if not hits:
        return 0.0
    # 命中词的字符总长 ≈ 具体程度；命中越多个不同词越可信
    base = sum(len(t) for t in hits) * (1 + 0.45 * (len(hits) - 1))
    if _is_definitional(sentence, terms):
        base *= 1.6
    # 文档开头的定义/概述更像「X 是什么」的答案；这是弱先验，不压倒命中质量
    base *= 1 + 0.25 * (1 / (1 + max(offset, 0) / 30000))
    # 过长句子读起来费劲，轻微降权
    base /= 1 + len(sentence) / 900
    return base


def _is_prose(snippet: str) -> bool:
    """排除表格行与图例。

    RFC 正文里有大量 ASCII 表格（`| 14 | Synchronize | RFC 9293 |`）和
    `+-----------+` 分隔线，它们会被当句子切出来，挑中后完全没法当证据。
    """
    stripped = snippet.strip()
    if not stripped:
        return False
    if stripped[0] in "|+" or stripped.startswith("--"):
        return False
    if stripped.count("|") >= 2:
        return False
    # 表格/图例的字母占比很低；正常英文句子在 0.6 以上
    letters = sum(ch.isalpha() for ch in stripped)
    if letters / max(len(stripped), 1) < 0.55:
        return False
    return True


def best_from_text(
    text: str,
    terms: list[str],
    *,
    doc_id: str = "",
    base_offset: int = 0,
    source: str = "bm25",
    limit: int = 3,
) -> list[Suggestion]:
    """在一段文本里挑最像答案的句子。

    `base_offset` 是该段在 `raw_text` 里的起点；返回值已经是绝对坐标。
    """
    scored: list[Suggestion] = []
    for start, end in _sentences(text):
        raw = text[start:end]
        snippet = raw.strip()
        if len(snippet) < MIN_SENTENCE or not _is_prose(snippet):
            continue
        low = snippet.lower()
        hits = [t for t in terms if t in low]
        score = _score(snippet, terms, hits, base_offset + start)
        if score <= 0:
            continue
        offset = start + (len(raw) - len(raw.lstrip()))
        scored.append(
            Suggestion(
                doc_id=doc_id,
                span_start=base_offset + offset,
                span_end=base_offset + offset + len(snippet),
                quote=snippet,
                score=score,
                terms=hits,
                source=source,
            )
        )

    scored.sort(key=lambda s: s.score, reverse=True)
    picked: list[Suggestion] = []
    for cand in scored:
        # 同一段文字里的相邻句会高度重叠，只留最靠前的一条
        if any(_overlaps(cand, kept) for kept in picked):
            continue
        picked.append(cand)
        if len(picked) >= limit:
            break
    return picked


def _overlaps(a: Suggestion, b: Suggestion) -> bool:
    if a.doc_id != b.doc_id:
        return False
    return not (a.span_end <= b.span_start or b.span_end <= a.span_start)


async def supersede_evidence(conn, doc_id: str, limit: int = 2) -> list[dict]:
    """版本冲突题的直接证据：新版文档页眉里的 `Obsoletes: <旧编号>` 那一行。

    这行是规范层面的权威声明（「本文档取代 X」），比在正文里找含
    change/difference 的句子可靠得多——后者经常命中无关段落。
    """
    row = await conn.fetchrow(
        """
        SELECT content, span_start
        FROM child_chunks
        WHERE doc_id = $1 AND span_start < 8000 AND content ILIKE '%obsolet%'
        ORDER BY span_start
        LIMIT 1
        """,
        doc_id,
    )
    if row is None:
        return []

    content: str = row["content"]
    base: int = row["span_start"]
    out: list[dict] = []
    cursor = 0
    for line in content.splitlines(keepends=True):
        low = line.lower()
        if ("obsolet" in low or "supersed" in low) and len(line.strip()) >= 15:
            offset = cursor + (len(line) - len(line.lstrip()))
            quote = line.strip()
            if len(quote) <= 320:
                out.append(
                    {
                        "doc_id": doc_id,
                        "span_start": base + offset,
                        "span_end": base + offset + len(quote),
                        "quote": quote,
                        "score": 999.0,
                        "terms": ["obsoletes"],
                        "source": "metadata",
                    }
                )
        cursor += len(line)
        if len(out) >= limit:
            break
    return out


async def suggest_for_docs(
    conn,
    doc_ids: list[str],
    question_en: str,
    *,
    sense: str = "",
    extra_terms: list[str] | None = None,
    prefer_headings: tuple[str, ...] = (),
    per_doc: int = 2,
    limit: int = 6,
) -> list[dict]:
    """对一个问题的候选文档，自动挑出最可能作为证据的句子。

    先走 tsvector 把范围缩到两三个子块，再在子块里挑句；
    若全文检索没命中（题面用词与文档差异大），退回 ILIKE 命中段落。

    `prefer_headings`：命中这些标题词的段落加权。版本冲突题的答案是
    「Changes from RFC 793」这类小节，而不是正文里的定义句。
    """
    from domain_rag.retrieval.lexical import lexical_search

    if not doc_ids:
        return []

    terms = question_terms(question_en, sense, extra_terms)
    if not terms:
        return []

    query_text = question_en
    if extra_terms:
        query_text = f"{question_en} {' '.join(extra_terms)}"

    hits = await lexical_search(
        conn,
        query_text,
        top_k=max(per_doc * len(doc_ids) * 4, 12),
        doc_ids=doc_ids,
    )
    rows: list = [
        {
            "doc_id": h.doc_id,
            "content": h.content,
            "span_start": h.span_start,
            "heading_path": h.heading_path,
            "rank": h.score,
        }
        for h in hits
    ]

    if not rows:
        # 兜底：用最长的两个词做子串匹配，仍按段落挑句
        probes = sorted(terms, key=len, reverse=True)[:2]
        for probe in probes:
            rows = await conn.fetch(
                """
                SELECT chunk_id, doc_id, content, span_start, heading_path, 1.0 AS rank
                FROM child_chunks
                WHERE doc_id = ANY($1::text[]) AND content ILIKE '%' || $2 || '%'
                LIMIT $3
                """,
                doc_ids,
                probe,
                max(per_doc * len(doc_ids), 6),
            )
            if rows:
                break

    per_doc_count: dict[str, int] = {}
    merged: list[Suggestion] = []
    for row in rows:
        doc_id = row["doc_id"]
        if per_doc_count.get(doc_id, 0) >= per_doc:
            continue
        picks = best_from_text(
            row["content"],
            terms,
            doc_id=doc_id,
            base_offset=row["span_start"],
            limit=1,
        )
        if not picks:
            continue
        best = picks[0]
        # 词面检索的名次也计入分数，排名靠前的段落更可能是答案
        best.score = best.score + float(row["rank"] or 0) * 20
        heading = (row["heading_path"] or "").lower()
        if prefer_headings and any(h in heading for h in prefer_headings):
            best.score *= 3
        merged.append(best)
        per_doc_count[doc_id] = per_doc_count.get(doc_id, 0) + 1

    merged.sort(key=lambda s: s.score, reverse=True)

    out: list[Suggestion] = []
    for cand in merged:
        if any(_overlaps(cand, kept) for kept in out):
            continue
        out.append(cand)
        if len(out) >= limit:
            break
    return [s.as_dict() for s in out]
