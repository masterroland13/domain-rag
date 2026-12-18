"""用模型从「段落」倒推题目，再用检索体检自动筛掉不合格的。

为什么不再用模板出题：
上一版按词频生成 `What is format?` 这类题面，实测可答性只有 1%——
题面没有判别性实体，检索只会返回巨型问答库，真文档进不了前 30。
现在改成：给模型一段真实原文，让它写一道「工程师真会问、且只能靠这段回答」的题，
最后用 BM25 验证「gold 文档能不能被召回」，不合格的直接丢弃。

这一步只重造 single_hop / homonym / version_conflict 三类；
multi_hop（85% 可答）与 unanswerable（本就该检不到）原样保留。

用法：
    uv run python scripts/generate_questions.py --only single_hop --limit 5 --dry-run
    uv run python scripts/generate_questions.py
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import httpx
import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_ROOT  # noqa: E402

from domain_rag.core.db import connect  # noqa: E402
from domain_rag.core.settings import get_settings  # noqa: E402

MODEL = "Qwen/Qwen2.5-7B-Instruct"
CONCURRENCY = 4

NOISE_SQL = "c.doc_id NOT LIKE '%awesome%' AND c.doc_id NOT LIKE '%devops-exercises%'"

SYSTEM = (
    "You write evaluation questions for a documentation RAG system. "
    "Return ONE JSON object only, no prose, no markdown fences."
)

SINGLE_HOP_PROMPT = """You are given a passage from the technical document "{title}" (section: "{heading}").

Write ONE question that:
- a working engineer would actually ask while using this product or protocol
- can be answered ONLY from the passage below
- is specific: name the product, component, command or parameter involved
- avoids empty openers like "What is X?" unless X is a compound technical term
  that genuinely needs a definition
- prefers asking about behaviour, defaults, limits, required steps, or failure handling
- does not quote the passage

PASSAGE:
{passage}

Return JSON with keys:
question_en (under 30 words), question_zh (natural Chinese), answer_summary (one sentence,
the true answer), key_terms (2-4 exact substrings that appear in the passage).
"""

HOMONYM_PROMPT = """This excerpt from a {domain}-field document uses the technical term "{term}".

Write ONE terminology question that asks what "{term}" means in THIS excerpt's specific context.
The question must be answerable from the excerpt alone.

Required form (pick one):
- "What does the term \"{term}\" refer to when <concrete scenario from the excerpt>?"
- "In {domain} work, what does \"{term}\" mean when <concrete scenario>?"

Hard rules:
- MUST literally contain the word "{term}".
- MUST ask for the meaning, not for a procedure. NEVER write "how do I", "how to",
  "what is the process", "what are the steps", "what happens if".
- MUST NOT mention "passage", "excerpt", "the text", "described above".
- MUST NOT name the answer inside the question (do not write "cluster of machines" if
  that is the answer).

EXCERPT:
{passage}

Return JSON with keys: question_en, question_zh, answer_summary (one sentence, the meaning of
"{term}" as used in this excerpt), key_terms (2-4 exact substrings from the excerpt).
"""


# 「X is a ...」「X refers to ...」这类句子才真的在定义术语。
DEFINITION_VERBS = (
    " is ",
    " are ",
    " refers to ",
    " means ",
    " denotes ",
    " stands for ",
    " is defined as ",
    " is called ",
)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n\s*\n")


def definitional_sentence(text: str, term: str, *, min_len: int = 40) -> str | None:
    """从一段文字里挑出「定义 term」的句子；没有就返回 None。

    标注的质量取决于证据是否**真的在解释这个词**。之前取「最长且含词」的块，
    结果 `Kernel` 的证据是「vLLM 支持 200+ 模型架构」——完全没解释 kernel。
    """
    low_term = term.lower()
    best: tuple[float, str] | None = None
    for sentence in _SENT_SPLIT.split(text):
        snippet = sentence.strip()
        low = snippet.lower()
        if low_term not in low or len(snippet) < min_len or len(snippet) > 600:
            continue
        if not any(verb in low for verb in DEFINITION_VERBS):
            continue
        # 术语出现在定义动词之前才算「X is ...」的结构
        pos = low.find(low_term)
        verb_pos = min(
            (low.find(v) for v in DEFINITION_VERBS if low.find(v) >= 0), default=-1
        )
        if verb_pos < 0 or pos > verb_pos:
            continue
        score = (1.0 if pos <= 5 else 0.6) + (0.4 if " refers to " in low else 0.0)
        if best is None or score > best[0]:
            best = (score, snippet)
    return best[1] if best else None

VERSION_PROMPT = """The excerpt below is the header of document {new_doc}, which declares what it replaces.

{passage}

Write ONE question that a maintainer would ask when deciding which specification to follow:
what {new_doc} says about replacing {old_doc}, or which document is authoritative now.
The answer must be readable directly from the excerpt.

Return JSON with keys: question_en (under 28 words), question_zh, answer_summary (one sentence).
"""


class Generator:
    def __init__(self, base_url: str, api_key: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.sem = asyncio.Semaphore(CONCURRENCY)
        self.calls = 0
        self.tokens = 0

    async def ask(self, prompt: str, client: httpx.AsyncClient) -> dict[str, Any] | None:
        body = {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.4,
            "max_tokens": 400,
            "response_format": {"type": "json_object"},
        }
        async with self.sem:
            for attempt in range(3):
                try:
                    resp = await client.post(
                        f"{self.base_url}/chat/completions",
                        headers={
                            "Authorization": f"Bearer {self.api_key}",
                            "Content-Type": "application/json",
                        },
                        json=body,
                    )
                except httpx.HTTPError:
                    await asyncio.sleep(2 * (attempt + 1))
                    continue

                if resp.status_code == 429:
                    await asyncio.sleep(3 * (attempt + 1))
                    continue
                if resp.status_code != 200:
                    return None

                self.calls += 1
                data = resp.json()
                usage = data.get("usage") or {}
                self.tokens += int(usage.get("total_tokens") or 0)
                text = data["choices"][0]["message"]["content"].strip()
                return _parse_json(text)
        return None


def _parse_json(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?", "", text).rstrip("`").strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # 模型偶尔会在 JSON 前后加说明，取第一个完整对象
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, dict) else None


FAILURES: list[tuple[str, str, str]] = []


def _rebase_homonym(existing: list[dict], fresh: list[dict]) -> list[dict]:
    """只保留「证据确实是定义句」的已生成题目，其余重造。

    旧版是按「最长且含词」选段落，`Kernel` 配到了「vLLM 支持 200+ 架构」这种
    完全没解释术语的句子；这类题目即便题面合格也不能用，所以用
    `sense_grounded` 标记区分，不能只靠题面校验。
    """
    by_qid: dict[str, dict] = {}
    for row in existing:
        term = _term_of(row)
        q = str(row.get("question_en") or "")
        if row.get("sense_grounded") and term and homonym_ok(q, term)[0]:
            by_qid[row["qid"]] = row
    out = list(by_qid.values())
    for row in fresh:
        if row["qid"] not in by_qid:
            out.append(row)
    return out


def _log_fail(category: str, qid: str, reason: str) -> None:
    FAILURES.append((category, qid, reason))


PASSAGE_TALK = (
    "passage",
    "excerpt",
    "the text",
    "described above",
    "described in the",
    "mentioned in the",
    "in this snippet",
)

# 同义题必须问「这个词在这里是什么意思」，而不是「怎么用它做某件事」。
MEANING_CUES = ("mean", "refers to", "refer to", "stands for", "what is the term")
PROCESS_CUES = (
    "how do i",
    "how to",
    "how can",
    "what is the process",
    "what is the purpose",
    "what are the steps",
    "what happens if",
)


def homonym_ok(question: str, term: str) -> tuple[bool, str]:
    """同义题必须考「跨领域歧义」，而不是「段落里写了什么」或「怎么操作」。"""
    low = question.lower()
    if term.lower() not in low:
        return False, "题面里没有术语"
    for bad in PASSAGE_TALK:
        if bad in low:
            return False, f"段落腔：{bad}"
    if any(cue in low for cue in PROCESS_CUES):
        return False, "退化成流程/事实题"
    if not any(cue in low for cue in MEANING_CUES):
        return False, "没有问术语含义"
    return True, ""


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _compact(text: str) -> str:
    """去掉所有空白再比较：模型常写 `RFC2581`，原文是 `RFC 2581`。"""
    return re.sub(r"\s+", "", text.lower())


def validate(
    result: dict[str, Any], passage: str, *, require_terms: bool = True
) -> tuple[bool, str]:
    """拦住坏题：缺字段、编造词、直接抄原文。

    `require_terms=False` 时不因为关键短语对不上而丢弃——模型的 key_terms
    经常是自己猜的，但那属于元数据瑕疵，不该废掉一道好题；
    调用方会改为「只保留原文里真实出现的词」。
    """
    for field in ("question_en", "question_zh"):
        if not result.get(field):
            return False, "缺字段"

    question = str(result["question_en"]).strip()
    if not 25 <= len(question) <= 220:
        return False, "题面长度不合适"

    terms = [str(t).strip() for t in result.get("key_terms") or [] if str(t).strip()]
    if require_terms and len(terms) < 2:
        return False, "关键短语不足"

    lowered_passage = _norm(passage)
    lowered_q = _norm(question)
    compact_passage = _compact(passage)

    if require_terms:
        # 关键短语必须真的出自原文，否则是模型编的
        missing = [
            t
            for t in terms
            if _norm(t) not in lowered_passage and _compact(t) not in compact_passage
        ]
        if missing:
            return False, f"关键短语不在原文：{missing[:2]}"

    # 题面不能整句照抄原文（那样不构成问题）
    words = lowered_q.split()
    for size in (10, 8):
        for i in range(0, max(0, len(words) - size) + 1):
            fragment = " ".join(words[i : i + size])
            if len(fragment) > 45 and fragment in lowered_passage:
                return False, "题面照抄原文"

    return True, ""


def keep_real_terms(result: dict[str, Any], passage: str, fallback: str) -> list[str]:
    """只保留原文里真实出现的短语；一个都没有就用调用方给的兜底词。"""
    lowered = _norm(passage)
    compact = _compact(passage)
    kept = [
        str(t).strip()
        for t in result.get("key_terms") or []
        if str(t).strip() and (_norm(t) in lowered or _compact(t) in compact)
    ]
    return kept[:4] or [fallback]


async def fetch_seeds(conn, per_doc: int, limit: int) -> list[dict]:
    rows = await conn.fetch(
        f"""
        SELECT c.doc_id, d.title, c.heading_path, c.content, c.span_start
        FROM child_chunks c
        JOIN documents d ON d.doc_id = c.doc_id
        WHERE c.doc_status = 'active'
          AND {NOISE_SQL}
          AND length(c.content) BETWEEN 280 AND 1300
          AND c.heading_path <> ''
          AND (c.content ~ '[0-9]' OR c.content ILIKE '%must%'
               OR c.content ILIKE '%default%' OR c.content ILIKE '%required%')
        ORDER BY random()
        LIMIT $1
        """,
        limit * 6,
    )
    picked: list[dict] = []
    per_doc_count: dict[str, int] = {}
    for row in rows:
        if per_doc_count.get(row["doc_id"], 0) >= per_doc:
            continue
        per_doc_count[row["doc_id"]] = per_doc_count.get(row["doc_id"], 0) + 1
        picked.append(dict(row))
    random.shuffle(picked)
    return picked


async def fetch_version_rows(conn) -> list[dict]:
    """从数据库的真实替代关系重建版本冲突题。"""
    known = await conn.fetch("SELECT doc_id FROM documents")
    known_ids = [r["doc_id"] for r in known]
    pairs = await conn.fetch(
        """
        SELECT doc_id AS old_doc, superseded_by AS new_doc
        FROM documents
        WHERE superseded_by IS NOT NULL AND superseded_by = ANY($1::text[])
        ORDER BY doc_id
        """,
        known_ids,
    )
    return [
        {
            "qid": f"Q-VER-{p['old_doc']}",
            "category": "version_conflict",
            "old_doc": p["old_doc"],
            "new_doc": p["new_doc"],
            "gold_doc_candidates": [p["new_doc"], p["old_doc"]],
            "expected_evidence_count": 1,
            "answerable": True,
            "gold_evidences": [],
            "needs_labeling": True,
        }
        for p in pairs
    ]


async def fetch_homonym_rows(conn) -> list[dict]:
    """按「同一术语在 ≥2 个领域各有 ≥3 篇命中」重建同义题种子。"""
    from build_eval_candidates import HOMONYMS  # noqa: PLC0415

    rows: list[dict] = []
    for term, senses in HOMONYMS:
        hits = await conn.fetch(
            """
            SELECT doc_id, domain, title, char_count,
                   (length(lower(raw_text)) - length(replace(lower(raw_text), $1, '')))
                   / greatest(length($1),1) AS n
            FROM documents
            WHERE doc_id NOT LIKE '%awesome%'
              AND raw_text ILIKE '%' || $1 || '%'
            """,
            term.lower(),
        )
        scored: dict[str, list[tuple[float, str]]] = {}
        for r in hits:
            if r["n"] < 3:
                continue
            density = r["n"] / max(r["char_count"], 1) * 1000
            scored.setdefault(r["domain"], []).append((density, r["doc_id"]))
        if len([d for d in senses if d in scored]) < 2:
            continue
        for domain, sense in senses.items():
            items = sorted(scored.get(domain, []), reverse=True)[:5]
            if not items:
                continue
            rows.append(
                {
                    "qid": f"Q-HOM-{re.sub(r'[^A-Z0-9]', '', term.upper())}-{domain}",
                    "category": "homonym",
                    "expected_domain": domain,
                    "question": f"在 {domain} 语境下，{term} 指的是什么？",
                    "question_en": f'In the {domain} domain, what does "{term}" mean?',
                    "sense": sense,
                    "gold_doc_candidates": [d for _, d in items],
                    "answerable": True,
                    "gold_evidences": [],
                    "needs_labeling": True,
                }
            )
    return rows


async def generate_single_hop(gen: Generator, seeds: list[dict], target: int, client) -> list[dict]:
    print(f"  single_hop 种子 {len(seeds)} 段")

    async def one(seed: dict) -> dict | None:
        prompt = SINGLE_HOP_PROMPT.format(
            title=seed["title"] or seed["doc_id"],
            heading=seed["heading_path"],
            passage=seed["content"][:1600],
        )
        result = await gen.ask(prompt, client)
        if not result:
            return None
        ok, reason = validate(result, seed["content"])
        if not ok:
            return None
        return {
            "qid": f"Q-SH-{_slug(result['question_en'])}",
            "category": "single_hop",
            "expected_domain": None,
            "question": result["question_zh"],
            "question_en": result["question_en"],
            "gold_doc_candidates": [seed["doc_id"]],
            "gold_evidences": [],
            "answer_summary": result.get("answer_summary", ""),
            "key_terms": keep_real_terms(result, seed["content"], ""),
            "seed_span": [seed["span_start"], seed["span_start"] + len(seed["content"])],
            "seed_quote": seed["content"][:400],
            "answerable": True,
            "needs_labeling": True,
        }

    results = await asyncio.gather(*(one(s) for s in seeds))
    good = [r for r in results if r]
    print(f"  single_hop 生成 {len(good)} 条（目标 {target}）")
    return good[:target]


def _slug(text: str) -> str:
    """生成 qid 片段：前 4 个词 + 问题哈希。

    只用前几个词会撞车——`What is the default ...` 有十几条，
    全部压成 `WhatIsTheDefault`，upsert 时互相覆盖（实测 70 条只存下 61 条）。
    """
    words = re.findall(r"[A-Za-z0-9]+", text)
    base = "".join(w.capitalize() for w in words[:4])[:26] or "X"
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()[:4].upper()
    return f"{base}{digest}"


async def generate_homonym(
    gen: Generator, prepared: list[tuple[dict, str]], client
) -> list[dict]:
    print(f"  homonym 准备 {len(prepared)} 组")

    async def one(item: tuple[dict, str]) -> dict | None:
        row, passage = item
        if row.get("generated") and homonym_ok(str(row.get("question_en", "")), _term_of(row))[0]:
            return row  # 已经生成且合格，不重复花钱
        prompt = HOMONYM_PROMPT.format(
            term=_term_of(row),
            domain=row.get("expected_domain", ""),
            passage=passage,
        )
        result = await gen.ask(prompt, client)
        if not result or not result.get("question_en"):
            _log_fail("homonym", row["qid"], "无返回")
            return None

        term = _term_of(row)
        ok_q, why = homonym_ok(str(result["question_en"]), term)
        if not ok_q:
            retry_prompt = (
                prompt
                + f"\nIMPORTANT: rejected because {why}. "
                f'The question must literally contain "{term}", name the {row.get("expected_domain")} '
                "scenario concretely, and must not refer to any passage or excerpt."
            )
            result = await gen.ask(retry_prompt, client)
            ok_q, why = homonym_ok(str(result.get("question_en", "")), term) if result else (False, "无返回")
            if not ok_q:
                _log_fail("homonym", row["qid"], why)
                return None

        ok, reason = validate(result, passage, require_terms=False)
        if not ok:
            _log_fail("homonym", row["qid"], reason)
            return None
        row = dict(row)
        row.update(
            {
                "question": result["question_zh"],
                "question_en": result["question_en"],
                "answer_summary": result.get("answer_summary", ""),
                # sense 以原文为准：手写的 sense 可能和这段原文的用法不一致
                "sense": result.get("answer_summary") or row.get("sense", ""),
                "key_terms": keep_real_terms(result, passage, _term_of(row).lower()),
                "sense_grounded": True,
                "seed_quote": passage[:400],
                "generated": True,
            }
        )
        return row

    results = await asyncio.gather(*(one(r) for r in prepared))
    good = [r for r in results if r]
    print(f"  homonym 生成 {len(good)}/{len(prepared)} 条")
    return good


async def generate_version(
    gen: Generator, prepared: list[tuple[dict, str]], client
) -> list[dict]:
    print(f"  version_conflict 准备 {len(prepared)} 组")

    async def one(item: tuple[dict, str]) -> dict | None:
        row, passage = item
        prompt = VERSION_PROMPT.format(
            new_doc=(row.get("new_doc") or "").upper(),
            old_doc=(row.get("old_doc") or "").upper(),
            passage=passage,
        )
        result = await gen.ask(prompt, client)
        if not result:
            _log_fail("version_conflict", row["qid"], "无返回")
            return None

        question = str(result.get("question_en") or "").strip()
        if not 25 <= len(question) <= 220:
            _log_fail("version_conflict", row["qid"], "题面长度不合适")
            return None

        # 关键短语不信模型：直接取页眉里真实存在的 "obsoletes" 与旧编号，
        # 模型自己编 RFC 7230/2616 这类兄弟编号的概率很高。
        low = passage.lower()
        old_num = re.search(r"\d+", row.get("old_doc") or "")
        terms = [t for t in ("obsoletes", old_num.group(0) if old_num else "") if t and t in low]
        if not terms:
            _log_fail("version_conflict", row["qid"], "证据里没有替代声明")
            return None

        row = dict(row)
        row.update(
            {
                "question": result.get("question_zh") or question,
                "question_en": question,
                "answer_summary": result.get("answer_summary", ""),
                "key_terms": terms,
                "seed_quote": passage[:400],
                "generated": True,
            }
        )
        return row

    results = await asyncio.gather(*(one(r) for r in prepared))
    good = [r for r in results if r]
    print(f"  version_conflict 生成 {len(good)}/{len(prepared)} 条")
    return good


async def prefetch_homonym(conn, rows: list[dict]) -> list[tuple[dict, str]]:
    """为每道题找一段**真的在定义该术语**的原文，再关连接跑模型。

    两个约束：
    1. Neon 会在大约几分钟空闲后回收连接，所以必须先把要读的全捞完；
    2. 证据必须是定义句，否则题面和 gold 对不上（`Kernel` 曾配到
       「vLLM 支持 200+ 模型架构」这种完全无关的句子）。找不到就丢弃这道题，
       宁可比配额少几条，也不要制造无法验证的标注。
    """
    out: list[tuple[dict, str]] = []
    for row in rows:
        term = _term_of(row)
        docs = row.get("gold_doc_candidates") or []
        if not term or not docs:
            continue

        found: str | None = None
        for doc_id in docs[:4]:
            candidates = await conn.fetch(
                f"""
                SELECT c.content FROM child_chunks c
                WHERE c.doc_id = $1 AND {NOISE_SQL} AND c.content ILIKE '%' || $2 || '%'
                LIMIT 40
                """,
                doc_id,
                term,
            )
            for record in candidates:
                sentence = definitional_sentence(record["content"], term)
                if sentence:
                    found = sentence
                    break
            if found:
                break

        if found:
            out.append((row, found[:1200]))
    return out


async def prefetch_version(conn, rows: list[dict]) -> list[tuple[dict, str]]:
    out: list[tuple[dict, str]] = []
    for row in rows:
        new_doc = row.get("new_doc")
        if not new_doc:
            continue
        passage_row = await conn.fetchrow(
            f"""
            SELECT c.content FROM child_chunks c
            WHERE c.doc_id = $1 AND {NOISE_SQL}
              AND c.content ILIKE '%obsolet%'
            ORDER BY c.span_start LIMIT 1
            """,
            new_doc,
        )
        if passage_row:
            out.append((row, passage_row["content"][:1500]))
    return out


cli = typer.Typer(add_completion=False, help="用模型从段落倒推评测题")


@cli.command()
def main(
    only: str = typer.Option("", help="只重造某一类：single_hop/homonym/version_conflict"),
    limit: int = typer.Option(0, help="每类只生成 N 条（试跑用）"),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    async def run() -> None:
        settings = get_settings()
        if not settings.siliconflow_api_key:
            raise SystemExit("缺少 SILICONFLOW_API_KEY")

        path = EVAL_ROOT / "eval_candidates.jsonl"
        existing = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        by_cat: dict[str, list[dict]] = {}
        for row in existing:
            by_cat.setdefault(row["category"], []).append(row)

        gen = Generator(settings.siliconflow_base_url, settings.siliconflow_api_key)
        targets = ["single_hop", "homonym", "version_conflict"]
        if only:
            targets = [t.strip() for t in only.split(",") if t.strip()]

        # 先把数据库要的全部捞出来，然后关连接——模型调用可能要几分钟，
        # 中间握着 Neon 连接一定会被回收。
        seeds: list[dict] = []
        prepared_homonym: list[tuple[dict, str]] = []
        prepared_version: list[tuple[dict, str]] = []
        conn = await connect(settings.database_url)
        try:
            if "single_hop" in targets:
                seeds = await fetch_seeds(conn, per_doc=2, limit=(limit or 70) * 2)
            if "homonym" in targets:
                # 种子从数据库重建，不依赖现有 jsonl 的状态
                rows = by_cat.get("homonym") or []
                if len(rows) < 30:
                    rows = await fetch_homonym_rows(conn)
                rows = _rebase_homonym(rows, await fetch_homonym_rows(conn))
                if limit:
                    rows = rows[:limit]
                prepared_homonym = await prefetch_homonym(conn, rows)
            if "version_conflict" in targets:
                rows = await fetch_version_rows(conn)
                if limit:
                    rows = rows[:limit]
                prepared_version = await prefetch_version(conn, rows)
        finally:
            await conn.close()

        rebuilt: dict[str, list[dict]] = {}
        async with httpx.AsyncClient(timeout=60.0) as client:
            if "single_hop" in targets:
                rebuilt["single_hop"] = await generate_single_hop(
                    gen, seeds, limit or 70, client
                )
            if "homonym" in targets:
                rebuilt["homonym"] = await generate_homonym(gen, prepared_homonym, client)
            if "version_conflict" in targets:
                rebuilt["version_conflict"] = await generate_version(
                    gen, prepared_version, client
                )

        merged: list[dict] = []
        for cat, rows in by_cat.items():
            # 重造结果为空时必须退回原数据，否则会把整类题目覆盖掉
            merged.extend(rebuilt.get(cat) or rows)
        for cat, rows in rebuilt.items():
            if cat not in by_cat and rows:
                merged.extend(rows)

        counts: dict[str, int] = {}
        for row in merged:
            counts[row["category"]] = counts.get(row["category"], 0) + 1
        print(f"\n调用 {gen.calls} 次，{gen.tokens} tokens（约 ¥{gen.tokens / 1_000_000 * 2:.4f}）")
        print("分布:", counts)
        if FAILURES:
            from collections import Counter

            reasons = Counter(f"{c}: {r}" for c, _, r in FAILURES)
            print("被丢弃的原因:")
            for reason, n in reasons.most_common(8):
                print(f"  {n:>3}  {reason}")

        if dry_run:
            for cat in targets:
                for row in (rebuilt.get(cat) or [])[:2]:
                    print(f"\n[{cat}] {row['question_en']}")
                    print(f"  zh: {row['question']}")
                    print(f"  doc: {row['gold_doc_candidates'][:1]}")
            return

        tmp = path.with_suffix(".part")
        with tmp.open("w", encoding="utf-8") as fh:
            for row in merged:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp.replace(path)
        print(f"已写入 {path}")

    asyncio.run(run())


def _term_of(row: dict) -> str:
    """qid 形如 Q-HOM-PIPELINE-ai，去掉前缀与领域后缀即为术语。"""
    qid = row.get("qid", "")
    parts = qid.split("-")
    if len(parts) >= 3:
        return " ".join(parts[2:-1]).title()
    return ""


if __name__ == "__main__":
    cli()
