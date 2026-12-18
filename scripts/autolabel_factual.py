"""批量标注版本冲突与应拒答两类。

这两类不需要人工判断证据内容：
- 版本冲突：证据就是新版 RFC 页眉里的 `Obsoletes: <旧编号>` 那一行，属规范声明；
- 应拒答：生成时已校验「判别性实体在库内出现 0 次」，直接标记即可。

同义题和单跳题不走这里——它们需要判断证据是否真的支撑题面。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))

from domain_rag.api.deps import get_pool  # noqa: E402
from domain_rag.core.types import Domain, EvalEvidence, EvalItem  # noqa: E402
from domain_rag.eval.labeling import load_candidates, load_eval_set, upsert_item  # noqa: E402
from domain_rag.eval.suggest import supersede_evidence  # noqa: E402


async def label_version(pool) -> tuple[list[str], list[tuple[str, str]]]:
    rows = [r for r in load_candidates() if r["category"] == "version_conflict"]
    labelled = {r["qid"] for r in load_eval_set()}
    saved: list[str] = []
    skipped: list[tuple[str, str]] = []

    for row in rows:
        qid = row["qid"]
        if qid in labelled:
            continue
        new_doc = row.get("new_doc")
        if not new_doc:
            skipped.append((qid, "缺少 new_doc"))
            continue
        async with pool.acquire() as conn:
            evidences = await supersede_evidence(conn, new_doc, limit=1)
        if not evidences:
            skipped.append((qid, f"{new_doc} 页眉里找不到 Obsoletes 行"))
            continue

        ev = evidences[0]
        item = EvalItem(
            qid=qid,
            category="version_conflict",
            expected_domain=Domain.NETWORK,
            question=row.get("question", ""),
            question_en=row.get("question_en", ""),
            answerable=True,
            gold_answer=row.get("answer_summary")
            or f"{new_doc.upper()} 取代 {row.get('old_doc', '').upper()}",
            gold_evidences=[
                EvalEvidence(
                    doc_id=ev["doc_id"],
                    span_start=ev["span_start"],
                    span_end=ev["span_end"],
                    key_phrases=row.get("key_terms") or [],
                    quote=ev["quote"],
                )
            ],
            notes="自动预标：证据为新版 RFC 页眉的 Obsoletes 声明",
        )
        upsert_item(item)
        saved.append(qid)
    return saved, skipped


def label_unanswerable() -> tuple[list[str], list[tuple[str, str]]]:
    rows = [r for r in load_candidates() if r["category"] == "unanswerable"]
    labelled = {r["qid"] for r in load_eval_set()}
    saved: list[str] = []
    skipped: list[tuple[str, str]] = []

    for row in rows:
        qid = row["qid"]
        if qid in labelled:
            continue
        if row.get("answerable", True):
            skipped.append((qid, "候选被标成可答，不符合本类"))
            continue
        item = EvalItem(
            qid=qid,
            category="unanswerable",
            question=row.get("question", ""),
            question_en=row.get("question_en", ""),
            answerable=False,
            notes=(
                "应拒答：判别性实体在库内出现 0 次 "
                f"{row.get('verified_absent', {})}"
            ),
        )
        upsert_item(item)
        saved.append(qid)
    return saved, skipped


cli = typer.Typer(add_completion=False, help="批量标注版本冲突 / 应拒答")


@cli.command()
def main(
    category: str = typer.Option("version_conflict,unanswerable", help="要标注的类别，逗号分隔"),
) -> None:
    targets = [c.strip() for c in category.split(",") if c.strip()]

    async def run() -> None:
        pool = await get_pool()
        try:
            if "version_conflict" in targets:
                saved, skipped = await label_version(pool)
                print(f"\n版本冲突：标注 {len(saved)} 条")
                for qid in saved:
                    print(f"  ✓ {qid}")
                for qid, why in skipped:
                    print(f"  ✗ {qid:<24} {why}")
            if "unanswerable" in targets:
                saved, skipped = label_unanswerable()
                print(f"\n应拒答：标注 {len(saved)} 条")
                for qid, why in skipped:
                    print(f"  ✗ {qid:<24} {why}")
        finally:
            await pool.close()

        rows = load_eval_set()
        by_cat: dict[str, int] = {}
        for row in rows:
            by_cat[row["category"]] = by_cat.get(row["category"], 0) + 1
        print(f"\n评测集合计 {len(rows)} 条：{by_cat}")

    asyncio.run(run())


if __name__ == "__main__":
    cli()
