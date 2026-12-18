"""标注页：本地起服务后在浏览器里选中原文即可标记证据。

与 CLI 的差别只在交互方式——底层定位逻辑共用 `domain_rag.eval.labeling`，
所以网页标出来的坐标和 `label_cli.py verify` 的结果一定一致。

支持四件标注必需的事：
1. 多证据（多跳/版本冲突需要 2 条以上，追加而非覆盖）；
2. 应拒答题（无需证据，但有专门标记）；
3. 已完成列表与重标、撤回；
4. 全库文档搜索（候选指错时能自己找正确文档）。
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from domain_rag.api.deps import with_pool
from domain_rag.core.types import DocStatus, Domain, EvalEvidence, EvalItem
from domain_rag.eval.labeling import (
    CATEGORY_LABELS,
    SpanNotFound,
    _resolve_span,
    delete_item,
    get_item,
    labelled_candidates,
    load_candidates,
    load_eval_set,
    pending_candidates,
    quota_progress,
    upsert_item,
)
from domain_rag.eval.suggest import suggest_for_docs, supersede_evidence

router = APIRouter(tags=["label"])

TEMPLATE = Path(__file__).resolve().parent / "templates" / "label.html"


def _candidate(qid: str) -> dict:
    return {row["qid"]: row for row in load_candidates()}.get(qid, {})


def _category_terms(category: str) -> list[str]:
    """按题类补充定位词。

    版本冲突题的证据通常不是定义句，而是「本文件废弃/替代了 X」这类变更说明，
    所以额外把 obsoletes/supersedes/changes 加进查询。
    """
    if category == "version_conflict":
        return ["obsoletes", "obsoleted", "supersedes", "changes"]
    return []


def _category_headings(category: str) -> tuple[str, ...]:
    """版本冲突的答案几乎总在「Changes / Obsoletes」小节里。"""
    if category == "version_conflict":
        return ("change", "obsolet", "supersed")
    return ()


@router.get("/label", response_class=HTMLResponse)
async def label_page() -> HTMLResponse:
    if not TEMPLATE.exists():
        raise HTTPException(500, f"模板缺失：{TEMPLATE}")
    return HTMLResponse(TEMPLATE.read_text(encoding="utf-8"))


@router.get("/api/label/state")
async def label_state(scope: str = Query("pending")) -> dict:
    pending = [
        {
            "qid": row["qid"],
            "category": row["category"],
            "category_label": CATEGORY_LABELS.get(row["category"], row["category"]),
            "question": row.get("question", ""),
            "expected_evidence_count": row.get("expected_evidence_count", 1),
            "answerable": row.get("answerable", True),
        }
        for row in pending_candidates()
    ]
    done = labelled_candidates()
    items = pending if scope == "pending" else done if scope == "done" else pending + done
    return {"scope": scope, "items": items, "pending": len(pending), "done": len(done),
            "stats": quota_progress(load_eval_set())}


@router.get("/api/label/item/{qid}")
async def label_item(qid: str) -> dict:
    row = _candidate(qid)
    existing = get_item(qid)
    if row is None and existing is None:
        raise HTTPException(404, f"没有这个候选：{qid}")

    row = row or {}
    doc_ids: list[str] = list(row.get("gold_doc_candidates") or [])
    for extra in (row.get("old_doc"), row.get("new_doc")):
        if extra and extra not in doc_ids:
            doc_ids.append(extra)
    # 已标注的条目要把证据所在文档一起列出来，方便重标
    for ev in (existing or {}).get("gold_evidences", []):
        if ev["doc_id"] not in doc_ids:
            doc_ids.append(ev["doc_id"])

    async def _load(pool) -> list[dict]:
        docs: list[dict] = []
        async with pool.acquire() as conn:
            for doc_id in doc_ids[:8]:
                rec = await conn.fetchrow(
                    """
                    SELECT d.doc_id, d.title, d.char_count, d.status, d.superseded_by, d.version
                    FROM documents d WHERE d.doc_id = $1
                    """,
                    doc_id,
                )
                if rec:
                    docs.append(
                        {
                            "doc_id": rec["doc_id"],
                            "title": rec["title"],
                            "char_count": rec["char_count"],
                            "status": rec["status"],
                            "superseded_by": rec["superseded_by"],
                            "version": rec["version"],
                            "is_deprecated": rec["status"] == DocStatus.DEPRECATED.value,
                        }
                    )
        return docs

    docs = await with_pool(_load) if doc_ids else []

    # 自动挑证据句：把「读全文找一句话」变成「确认这三句对不对」
    question_en = row.get("question_en") or (existing or {}).get("question_en", "")
    sense = row.get("sense", "")

    async def _suggest(pool) -> list[dict]:
        async with pool.acquire() as conn:
            out: list[dict] = []
            # 版本冲突题优先给「Obsoletes: 旧编号」这一行，它本身就是权威声明
            if row.get("category") == "version_conflict":
                for doc_id in docs:
                    out.extend(await supersede_evidence(conn, doc_id["doc_id"]))
            out.extend(
                await suggest_for_docs(
                    conn,
                    [d["doc_id"] for d in docs],
                    question_en,
                    sense=sense,
                    extra_terms=_category_terms(row.get("category", "")),
                    prefer_headings=_category_headings(row.get("category", "")),
                )
            )
            # 同一位置、或文字完全相同的建议只留一条
            # （cloud 与 self-host 是同一篇正文，不去重会出现两条一样的句子）
            seen_spans: set[tuple[str, int, int]] = set()
            seen_text: set[str] = set()
            unique: list[dict] = []
            for item in out:
                key = (item["doc_id"], item["span_start"], item["span_end"])
                text_key = " ".join(item["quote"].split()).lower()
                if key in seen_spans or text_key in seen_text:
                    continue
                seen_spans.add(key)
                seen_text.add(text_key)
                unique.append(item)
            return unique[:6]

    suggestions = await with_pool(_suggest) if docs and question_en else []

    return {
        "qid": qid,
        "category": row.get("category") or (existing or {}).get("category", "single_hop"),
        "category_label": CATEGORY_LABELS.get(
            row.get("category") or (existing or {}).get("category", ""), ""
        ),
        "question": row.get("question") or (existing or {}).get("question", ""),
        "question_en": question_en,
        "sense": sense,
        "expected_domain": (
            row.get("expected_domain") or (existing or {}).get("expected_domain", "")
        ),
        "expected_evidence_count": row.get("expected_evidence_count", 1),
        "answerable": (existing or {}).get("answerable", row.get("answerable", True)),
        "docs": docs,
        "labelled": existing is not None,
        "evidences": (existing or {}).get("gold_evidences", []),
        "gold_answer": (existing or {}).get("gold_answer", ""),
        "auto_hint": row.get("auto_hint"),
        "suggestions": suggestions,
    }


@router.get("/api/label/suggest")
async def label_suggest(
    qid: str = Query(...),
    doc_id: str | None = Query(None),
    limit: int = Query(6),
) -> dict:
    """按需为某道题（或某篇文档）重新挑证据句。

    用途：候选文档指错时，从搜索里换一篇文档后立刻看它有没有可用证据。
    """
    row = _candidate(qid)
    existing = get_item(qid)
    if row is None and existing is None:
        raise HTTPException(404, f"没有这个候选：{qid}")
    row = row or {}

    question_en = row.get("question_en") or (existing or {}).get("question_en", "")
    if not question_en:
        return {"qid": qid, "suggestions": []}

    doc_ids = [doc_id] if doc_id else list(row.get("gold_doc_candidates") or [])

    async def _run(pool) -> list[dict]:
        async with pool.acquire() as conn:
            return await suggest_for_docs(
                conn,
                doc_ids,
                question_en,
                sense=row.get("sense", ""),
                extra_terms=_category_terms(row.get("category", "")),
                prefer_headings=_category_headings(row.get("category", "")),
                limit=limit,
            )

    return {"qid": qid, "suggestions": await with_pool(_run)}


@router.get("/api/label/doc/{doc_id}")
async def label_doc(doc_id: str) -> dict:
    async def _load(pool):
        async with pool.acquire() as conn:
            return await conn.fetchrow(
                "SELECT doc_id, title, raw_text FROM documents WHERE doc_id = $1", doc_id
            )

    rec = await with_pool(_load)
    if rec is None:
        raise HTTPException(404, f"文档不存在：{doc_id}")
    return {"doc_id": rec["doc_id"], "title": rec["title"], "raw_text": rec["raw_text"]}


@router.get("/api/label/search")
async def label_search(q: str = Query(..., min_length=1), limit: int = Query(20)) -> dict:
    """全库搜索文档：候选指错时，靠它自己找到正确文档。"""

    async def _load(pool):
        async with pool.acquire() as conn:
            return await conn.fetch(
                """
                SELECT doc_id, title, domain, char_count
                FROM documents
                WHERE doc_id ILIKE '%' || $1 || '%'
                   OR title ILIKE '%' || $1 || '%'
                ORDER BY char_count DESC
                LIMIT $2
                """,
                q,
                limit,
            )

    rows = await with_pool(_load)
    return {
        "results": [
            {
                "doc_id": r["doc_id"],
                "title": r["title"],
                "domain": r["domain"],
                "char_count": r["char_count"],
            }
            for r in rows
        ]
    }


class EvidenceIn(BaseModel):
    doc_id: str
    quote: str
    start: int | None = None
    end: int | None = None


class SaveRequest(BaseModel):
    qid: str
    evidences: list[EvidenceIn] = Field(default_factory=list)
    answerable: bool = True
    answer: str = ""
    domain: str = ""
    phrases: str = ""
    question_en: str = ""


@router.post("/api/label/save")
async def label_save(req: SaveRequest) -> dict:
    base = _candidate(req.qid)
    existing_raw = get_item(req.qid)

    if not req.answerable:
        item = EvalItem(
            qid=req.qid,
            category=base.get("category") or "unanswerable",
            question=base.get("question") or (existing_raw or {}).get("question", ""),
            question_en=req.question_en or base.get("question_en", ""),
            answerable=False,
            gold_evidences=[],
            notes="标记为库内无依据，期望返回 NO_EVIDENCE",
        )
        total = upsert_item(item)
        return {"ok": True, "qid": item.qid, "answerable": False, "evidences": 0, "total": total}

    if not req.evidences:
        raise HTTPException(400, "可答题至少需要一条证据；若确实无依据，请标记为应拒答")

    async def _load(pool) -> dict[str, str]:
        lookup: dict[str, str] = {}
        async with pool.acquire() as conn:
            for ev in req.evidences:
                if ev.doc_id in lookup:
                    continue
                rec = await conn.fetchrow(
                    "SELECT raw_text FROM documents WHERE doc_id = $1", ev.doc_id
                )
                if rec is None:
                    raise HTTPException(404, f"文档不存在：{ev.doc_id}")
                lookup[ev.doc_id] = rec["raw_text"]
        return lookup

    lookup = await with_pool(_load)

    category = base.get("category") or (existing_raw or {}).get("category") or "single_hop"

    # 先把本轮证据全部定位好，再一次性构造 EvalItem。
    # 不能先构造「可答但零证据」的中间对象：类型校验会直接拒绝。
    incoming: list[EvalEvidence] = []
    try:
        for ev in req.evidences:
            raw = lookup[ev.doc_id]
            start, end = _resolve_span(raw, ev.quote, ev.start, ev.end)
            incoming.append(
                EvalEvidence(
                    doc_id=ev.doc_id,
                    span_start=start,
                    span_end=end,
                    key_phrases=[p.strip() for p in req.phrases.split(",") if p.strip()],
                    quote=raw[start:end],
                )
            )
    except SpanNotFound as exc:
        raise HTTPException(400, str(exc)) from exc

    # 同一文档的证据以新提交为准；不同文档追加，保证多跳题不会丢第一条
    merged: dict[str, EvalEvidence] = {}
    for ev in (existing_raw or {}).get("gold_evidences", []):
        merged[ev["doc_id"]] = EvalEvidence(**ev)
    for ev in incoming:
        merged[ev.doc_id] = ev
    final_evidences = sorted(merged.values(), key=lambda e: e.doc_id)

    item = EvalItem(
        qid=req.qid,
        category=category,
        expected_domain=(
            Domain(req.domain)
            if req.domain
            else (
                Domain(existing_raw["expected_domain"])
                if (existing_raw or {}).get("expected_domain")
                else None
            )
        ),
        question=base.get("question") or (existing_raw or {}).get("question", ""),
        question_en=(
            req.question_en
            or base.get("question_en", "")
            or (existing_raw or {}).get("question_en", "")
        ),
        answerable=True,
        gold_answer=(
            req.answer
            or (existing_raw or {}).get("gold_answer", "")
            or base.get("sense", "")
        ),
        gold_evidences=final_evidences,
        notes=(existing_raw or {}).get("notes", ""),
    )

    total = upsert_item(item)
    return {
        "ok": True,
        "qid": item.qid,
        "answerable": True,
        "evidences": len(item.gold_evidences),
        "spans": [
            {"doc_id": e.doc_id, "start": e.span_start, "end": e.span_end}
            for e in item.gold_evidences
        ],
        "total": total,
    }


@router.delete("/api/label/item/{qid}")
async def label_delete(qid: str) -> dict:
    """撤回 / 重标：把条目从评测集移除，回到待标注。"""
    total = delete_item(qid)
    return {"ok": True, "qid": qid, "total": total}


@router.get("/api/label/doc-status/{doc_id}")
async def doc_status(doc_id: str) -> dict:
    """给标注页显示文档状态（active / deprecated），避免把废弃版当证据。"""

    async def _load(pool):
        async with pool.acquire() as conn:
            return await conn.fetchrow(
                "SELECT status, superseded_by, version FROM documents WHERE doc_id = $1", doc_id
            )

    rec = await with_pool(_load)
    if rec is None:
        raise HTTPException(404, f"文档不存在：{doc_id}")
    return {
        "doc_id": doc_id,
        "status": rec["status"],
        "superseded_by": rec["superseded_by"],
        "version": rec["version"],
        "is_deprecated": rec["status"] == DocStatus.DEPRECATED.value,
    }
