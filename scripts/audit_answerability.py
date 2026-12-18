"""题目可答性体检：判断「库里到底有没有支撑这道题的内容」。

只读脚本，不改任何数据。目的不是给分，而是先回答一个问题：
现在找不到答案，是**题目问错了**，还是**语料里真的没有**？

对每道题同时跑两条召回：
- BM25（tsvector）：看词面匹配能到什么程度
- 稠密（bge-m3）：看语义层面有没有相近段落

判定分三档：
- `grounded`   gold 文档出现在前 10，且最高分过线 → 标注时应该能找到答案
- `weak`       有命中，但 gold 文档没进前 10 → 依据存在但很弱/被噪声挤掉
- `none`       几乎无命中 → 这道题在库里没有支撑，标了也是白标
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections import defaultdict
from pathlib import Path

import asyncpg
import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_ROOT, write_json  # noqa: E402

from domain_rag.core.db import connect  # noqa: E402
from domain_rag.core.settings import get_settings  # noqa: E402
from domain_rag.retrieval.lexical import lexical_search  # noqa: E402
from domain_rag.retrieval.pg_retriever import dense_search  # noqa: E402

# 噪声文档：体量大、内容杂，几乎会命中所有通用问题，把真正相关的文档挤出前列。
# 这里不删除它们，只是在判定时排除，并单独统计它们有多能挤占名额。
NOISE_PATTERNS = ("devops-exercises", "awesome-")


async def connect_with_retry(dsn: str, attempts: int = 4):
    """Neon 偶尔连建连都会失败（连接数或瞬时抖动），这里退避重试。"""
    last: Exception | None = None
    for i in range(attempts):
        try:
            return await connect(dsn)
        except Exception as exc:  # noqa: BLE001 - 建连失败的原因五花八门
            last = exc
            print(f"  建连失败，重试 {i + 1}/{attempts}: {type(exc).__name__}")
            await asyncio.sleep(3 * (i + 1))
    raise SystemExit(f"无法连接数据库：{last}")

BM25_TOPK = 50
DENSE_TOPK = 50
DENSE_STRONG = 0.62


def _is_noise(doc_id: str) -> bool:
    lowered = doc_id.lower()
    return any(p in lowered for p in NOISE_PATTERNS)


def _gold_rank(gold: list[str], ranked: list[tuple[str, float]], *, skip_noise: bool) -> int | None:
    """gold 文档在召回列表里的最好名次（0 起），排除噪声文档。"""
    gold_set = set(gold)
    pos = 0
    for doc_id, _score in ranked:
        if skip_noise and _is_noise(doc_id):
            continue
        if doc_id in gold_set:
            return pos
        pos += 1
    return None


# 查询构造要丢掉英文虚词。PostgreSQL 的 ts_rank 不做 IDF，
# `the`/`does`/`rfc` 这类词在每个块里都出现，权重和编号一样大，
# 分数会全挤在 0.043 附近，排序等于随机（实测版本类问题就是这么掉到第 14 名的）。
EN_STOPWORDS = frozenset(
    """
a an the is are was were be been being of to in on at for by with from and or but if
then than that this these those it its as into over under about after before between
during while not no all any each every some such only also more most other others
what which who whom whose how does do did done can could should would may might must
will shall according according to information document documents please explain
describe compare given provide provided regarding answer question cite source
""".split()
)


async def _bm25(conn, query: str, top_k: int = BM25_TOPK) -> list[tuple[str, float]]:
    hits = await lexical_search(conn, query, top_k=top_k)
    return [(h.doc_id, h.score) for h in hits]


async def _dense(conn, embedder, query: str, top_k: int = DENSE_TOPK) -> list[tuple[str, float]]:
    try:
        hits = await dense_search(conn, embedder, query, top_k=top_k)
    except Exception:
        return []
    return [(h.doc_id, float(h.dense_score or 0)) for h in hits]


def _verdict(
    gold_docs: list[str],
    bm25: list[tuple[str, float]],
    dense: list[tuple[str, float]],
) -> tuple[str, dict]:
    """按 gold 文档的名次分档。

    用名次而不是绝对分数：ts_rank 在通用问题上普遍落在 0.05 附近，
    绝对阈值无法区分「相关」和「只是词面撞上」。
    """
    noise_in_top10 = sum(1 for d, _ in bm25[:10] if _is_noise(d)) + sum(
        1 for d, _ in dense[:10] if _is_noise(d)
    )
    info = {
        "bm25_top": round(bm25[0][1], 4) if bm25 else 0.0,
        "dense_top": round(dense[0][1], 4) if dense else 0.0,
        "bm25_hits": len(bm25),
        "dense_hits": len(dense),
        "noise_in_top10": noise_in_top10,
    }

    if not gold_docs:
        best_dense = dense[0][1] if dense else 0.0
        info["gold_rank_bm25"] = None
        info["gold_rank_dense"] = None
        if best_dense >= DENSE_STRONG:
            return "grounded", info
        return ("weak" if (bm25 or dense) else "none"), info

    rank_bm25 = _gold_rank(gold_docs, bm25, skip_noise=True)
    rank_dense = _gold_rank(gold_docs, dense, skip_noise=True)
    info["gold_rank_bm25"] = rank_bm25
    info["gold_rank_dense"] = rank_dense

    ranks = [r for r in (rank_bm25, rank_dense) if r is not None]
    if not ranks:
        return "none", info
    best = min(ranks)
    if best < 10:
        return "grounded", info
    if best < 30:
        return "weak", info
    return "none", info


async def audit(limit: int | None, use_dense: bool, categories: list[str] | None) -> dict:
    path = EVAL_ROOT / "eval_candidates.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if categories:
        rows = [r for r in rows if r["category"] in categories]
    if limit:
        rows = rows[:limit]

    settings = get_settings()
    embedder = None
    if use_dense:
        from domain_rag.providers.embedding import build_embedder

        embedder = build_embedder(settings)

    results: list[dict] = []
    conn = await connect_with_retry(settings.database_url)
    reconnects = 0

    async def bm25_safe(question: str) -> list[tuple[str, float]]:
        """检索失败必须重连重试，不能静默返回空。

        Neon 会在几分钟空闲后回收连接。如果这里把异常吞掉、返回空列表，
        体检就会把整批题误判成「库里没有依据」——假阴性比报错危险得多。
        """
        nonlocal conn, reconnects
        for attempt in range(2):
            try:
                return await _bm25(conn, question)
            except (
                asyncpg.InterfaceError,
                asyncpg.exceptions.PostgresConnectionError,
                ConnectionResetError,
                OSError,
            ):
                reconnects += 1
                try:
                    await conn.close()
                except Exception:
                    pass
                conn = await connect_with_retry(settings.database_url)
                if attempt == 1:
                    raise
        return []

    try:
        for i, row in enumerate(rows, 1):
            question = row.get("question_en") or row.get("question") or ""
            gold = list(row.get("gold_doc_candidates") or [])
            bm25 = await bm25_safe(question)
            dense = await _dense(conn, embedder, question) if embedder else []
            verdict, info = _verdict(gold, bm25, dense)
            results.append(
                {
                    "qid": row["qid"],
                    "category": row["category"],
                    "question": question,
                    "gold_docs": gold,
                    "verdict": verdict,
                    **info,
                    "bm25_top_docs": [d for d, _ in bm25[:3]],
                    "dense_top_docs": [d for d, _ in dense[:3]],
                }
            )
            if i % 25 == 0:
                print(f"  … {i}/{len(rows)}")
    finally:
        await conn.close()
    if reconnects:
        print(f"  （过程中重连 {reconnects} 次）")

    by_cat: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in results:
        by_cat[r["category"]][r["verdict"]] += 1
        by_cat[r["category"]]["total"] += 1

    print("\n按类别的可答性：")
    print(f"{'类别':<18}{'总数':>6}{'有依据':>8}{'弱':>6}{'无':>6}")
    for cat, counts in sorted(by_cat.items()):
        print(
            f"{cat:<18}{counts['total']:>6}{counts['grounded']:>8}"
            f"{counts['weak']:>6}{counts['none']:>6}"
        )

    total = len(results)
    grounded = sum(1 for r in results if r["verdict"] == "grounded")
    weak = sum(1 for r in results if r["verdict"] == "weak")
    none = sum(1 for r in results if r["verdict"] == "none")
    print(f"\n合计 {total}：有依据 {grounded} / 弱 {weak} / 无 {none}")

    print("\n最该淘汰的题（无依据）：")
    for r in [x for x in results if x["verdict"] == "none"][:12]:
        print(f"  {r['qid'][:34]:<34} {r['question'][:62]}")

    print("\n弱依据（gold 文档排不进前 10，说明噪声挤占或题面太泛）：")
    for r in [x for x in results if x["verdict"] == "weak"][:12]:
        print(
            f"  {r['qid'][:30]:<30} rank_bm25={r.get('gold_rank_bm25')} "
            f"rank_dense={r.get('gold_rank_dense')} top={r['bm25_top_docs'][:1]}"
        )

    noise_avg = sum(r["noise_in_top10"] for r in results) / max(total, 1)
    noisy = sum(1 for r in results if r["noise_in_top10"] >= 4)
    print(f"\n噪声挤占：平均每条题前 10 里有 {noise_avg:.1f} 个噪声文档；"
          f"{noisy}/{total} 条题的 top10 被噪声占了 4 个以上")

    write_json(
        EVAL_ROOT / "answerability_audit.json",
        {
            "total": total,
            "grounded": grounded,
            "weak": weak,
            "none": none,
            "by_category": {k: dict(v) for k, v in by_cat.items()},
            "items": results,
        },
    )
    print(f"\n明细：{EVAL_ROOT / 'answerability_audit.json'}")
    return {"total": total, "grounded": grounded, "weak": weak, "none": none}


cli = typer.Typer(add_completion=False, help="题目可答性体检（只读）")


@cli.command()
def main(
    limit: int = typer.Option(0, help="只跑前 N 条，0 表示全部"),
    no_dense: bool = typer.Option(False, "--no-dense", help="跳过向量召回（更快、不花钱）"),
    categories: str = typer.Option("", help="只测这些类别，逗号分隔"),
) -> None:
    cats = [c.strip() for c in categories.split(",") if c.strip()] or None
    asyncio.run(audit(limit or None, use_dense=not no_dense, categories=cats))


if __name__ == "__main__":
    cli()
