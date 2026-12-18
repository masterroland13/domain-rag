"""词面检索（BM25 侧）的查询构造与执行。

为什么单独成一个模块：体检脚本、标注页的「建议证据」、以及后续的 E2 混合检索
必须用**同一套**查询构造，否则三处对同一道题给出不同结果，排查时无从下手。

这里解决了两个实测出来的坑：

1. **ts_rank 不做 IDF。** `the`、`does`、`rfc` 在每个块里都出现，权重和编号一样大，
   分数会全挤在 0.043 附近，排序等于随机。所以查询侧必须先删虚词。
2. **连写编号匹配不上。** 文档写 `RFC 793`，题面写 `rfc793`，
   实测版本类问题的可答性因此是 0%。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import asyncpg

from domain_rag.ingestion.tokenizer import expand_tokens, tokenize

EN_STOPWORDS = frozenset(
    """
a an the is are was were be been being of to in on at for by with from and or but if
then than that this these those it its as into over under about after before between
during while not no all any each every some such only also more most other others
what which who whom whose how does do did done can could should would may might must
will shall according information document documents please explain describe compare
given provide provided regarding answer question cite source
""".split()
)

_CLEAN = re.compile(r"[^a-z0-9\u4e00-\u9fff]")

DEFAULT_STRATEGY = "parent_child"


@dataclass(slots=True)
class LexicalQuery:
    """`or_expr` 用于打分，`gate_expr` 用于先缩小候选。"""

    or_expr: str
    gate_expr: str


@dataclass(slots=True)
class LexicalHit:
    chunk_id: str
    parent_id: str
    doc_id: str
    domain: str
    doc_status: str
    doc_version: str
    superseded_by: str | None
    span_start: int
    span_end: int
    content: str
    heading_path: str
    score: float


def query_tokens(text: str) -> list[str]:
    """查询用小写词元：拆连写编号、去虚词、去重。"""
    out: list[str] = []
    for raw in expand_tokens(tokenize(text)):
        safe = _CLEAN.sub("", raw.lower())
        if len(safe) <= 1 or safe in out or safe in EN_STOPWORDS:
            continue
        out.append(safe)
    return out


def build_tsquery(text: str) -> LexicalQuery | None:
    tokens = query_tokens(text)
    if not tokens:
        return None

    numbers = [t for t in tokens if t.isdigit()]
    words = sorted((t for t in tokens if not t.isdigit()), key=len, reverse=True)

    # 编号只出现在少数块里，是最可靠的过滤器；没有编号才用最长实词
    rare = numbers[:2] if numbers else words[:2]
    return LexicalQuery(or_expr=" | ".join(tokens[:14]), gate_expr=" | ".join(rare))


_SQL = """
SELECT chunk_id, parent_id, doc_id, domain, doc_status, doc_version, superseded_by,
       span_start, span_end, content, heading_path,
       ts_rank(tsv, to_tsquery('simple', $1)) AS score
FROM child_chunks
WHERE tsv @@ to_tsquery('simple', $1)
  AND ($2 = '' OR tsv @@ to_tsquery('simple', $2))
  AND chunk_strategy = $3
  AND (NOT $4 OR doc_status = 'active')
  AND ($5::text[] IS NULL OR doc_id = ANY($5::text[]))
ORDER BY score DESC
LIMIT $6
"""


async def lexical_search(
    conn,
    query: str,
    *,
    top_k: int = 20,
    chunk_strategy: str = DEFAULT_STRATEGY,
    only_active: bool = True,
    doc_ids: list[str] | None = None,
) -> list[LexicalHit]:
    """执行词面检索。

    先用稀有词过滤，命中为空再退回纯 OR——宁可召回差一点，也不要不返回结果。
    `doc_ids` 用于把检索范围限定在已知候选文档内（标注页的建议证据会用到）。
    """
    parsed = build_tsquery(query)
    if parsed is None:
        return []

    for gate in (parsed.gate_expr, ""):
        try:
            rows = await conn.fetch(
                _SQL,
                parsed.or_expr,
                gate,
                chunk_strategy,
                only_active,
                doc_ids,
                top_k,
            )
        except (
            asyncpg.InterfaceError,
            asyncpg.exceptions.PostgresConnectionError,
            ConnectionResetError,
            OSError,
        ):
            # 连接断了必须往上抛：静默返回空列表会让体检把整批题误判成「无依据」，
            # 这种假阴性比查询失败本身危险得多。
            # 注意 ConnectionDoesNotExistError 是 PostgresError 的子类，
            # 所以必须排在下面的 PostgresError 之前。
            raise
        except asyncpg.PostgresError:
            continue  # 语法问题（空 tsquery 等），退回下一个查询式
        if rows:
            return [
                LexicalHit(
                    chunk_id=r["chunk_id"],
                    parent_id=r["parent_id"],
                    doc_id=r["doc_id"],
                    domain=r["domain"],
                    doc_status=r["doc_status"],
                    doc_version=r["doc_version"],
                    superseded_by=r["superseded_by"],
                    span_start=r["span_start"],
                    span_end=r["span_end"],
                    content=r["content"],
                    heading_path=r["heading_path"] or "",
                    score=float(r["score"] or 0),
                )
                for r in rows
            ]
    return []
