"""从「已入库的真实数据」生成陷阱清单与评测集骨架。

核心原则：**陷阱不是编的，是从数据库里查出来的**。
- 版本冲突：由 `documents.status='deprecated'` + `superseded_by` 自动配对；
- 同名异义：按领域 × 术语只在单侧命中的真实文档配对；
- 跨文档多跳：同一术语在多个领域都出现，天然需要跨文档比对。

产出：
    data/eval/trap_manifest.json       三类陷阱的可核对清单
    data/eval/eval_candidates.jsonl    候选问题（需人工标注 gold_evidence 后才算评测集）

用法：
    uv run python scripts/build_traps.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_ROOT, write_json  # noqa: E402

from domain_rag.core.db import connect  # noqa: E402
from domain_rag.core.settings import get_settings  # noqa: E402

# 同名异义词表：同一个词在多个领域有完全不同的含义。
# 每条都标注「各领域下的正确所指」，用于构造问题与判分依据。
HOMONYMS: list[dict[str, object]] = [
    {
        "term": "Agent",
        "senses": {
            "ai": "能调用工具、自主规划的 LLM 智能体",
            "network": "SNMP 中被 Manager 管理的网管代理进程",
        },
    },
    {
        "term": "Pipeline",
        "senses": {
            "ai": "RAG 的检索-生成处理管道",
            "se": "CI/CD 构建发布流水线",
        },
    },
    {
        "term": "Token",
        "senses": {
            "ai": "LLM 的文本切分单位，影响上下文预算与计费",
            "network": "OAuth/JWT 中的访问令牌，用于鉴权",
        },
    },
    {
        "term": "Proxy",
        "senses": {
            "ai": "Agent 工具代理 / LLM 代理服务",
            "network": "正向或反向代理服务器",
        },
    },
    {
        "term": "Router",
        "senses": {
            "ai": "把查询分派到不同领域或模型的路由器",
            "network": "转发 IP 报文的三层路由设备",
            "se": "Web 框架的 URL 路由",
        },
    },
    {
        "term": "Retry",
        "senses": {
            "ai": "模型 API 限流后的退避重试",
            "network": "TCP 报文超时重传",
        },
    },
    {
        "term": "Session",
        "senses": {
            "ai": "多轮对话的会话上下文",
            "network": "传输层的会话建立与维护",
        },
    },
    {
        "term": "Cache",
        "senses": {
            "ai": "LLM 响应缓存以减少重复计费",
            "network": "HTTP 缓存与代理缓存",
        },
    },
    {
        "term": "Embedding",
        "senses": {
            "ai": "把文本编码为向量以支持语义检索",
            "se": "把配置或资源嵌入到宿主程序",
        },
    },
    {
        "term": "Chunk",
        "senses": {
            "ai": "RAG 中切分后的文本片段",
            "network": "分块传输编码（Chunked Transfer-Encoding）",
        },
    },
]

# 跨文档多跳：需要同时读多份文档才能回答的题型。
MULTIHOP_TOPICS: list[dict[str, str]] = [
    {
        "topic": "TCP 连接建立",
        "hint": "对比 RFC 793 与 RFC 9293 对三次握手的描述差异",
        "hint_en": "Compare how RFC 793 and RFC 9293 describe the TCP three-way handshake, and explain what changed.",
    },
    {
        "topic": "HTTP 语义演进",
        "hint": "对比 RFC 2616 / RFC 7231 / RFC 9110 的方法语义变化",
        "hint_en": "Compare the method semantics defined in RFC 2616, RFC 7231, and RFC 9110.",
    },
    {
        "topic": "TLS 版本差异",
        "hint": "对比 RFC 5246 与 RFC 8446 的握手流程",
        "hint_en": "Compare the handshake flow in RFC 5246 (TLS 1.2) and RFC 8446 (TLS 1.3).",
    },
    {
        "topic": "DNS 解析流程",
        "hint": "结合 RFC 1034 与 RFC 1035 说明递归与迭代解析",
        "hint_en": "Explain recursive and iterative DNS resolution using RFC 1034 and RFC 1035.",
    },
    {
        "topic": "SNMP 安全模型",
        "hint": "结合 RFC 3411 与 RFC 3414 说明 USM 认证流程",
        "hint_en": "Explain the SNMPv3 User-based Security Model authentication flow using RFC 3411 and RFC 3414.",
    },
    {
        "topic": "OAuth 令牌使用",
        "hint": "结合 RFC 6749 与 RFC 6750 说明 Bearer Token 的获取与使用",
        "hint_en": "Explain how a bearer token is obtained and used, referring to RFC 6749 and RFC 6750.",
    },
    {
        "topic": "RAG 检索策略",
        "hint": "对比 LightRAG 与 RAGFlow 的检索与切分策略",
        "hint_en": "Compare the retrieval and chunking strategies of LightRAG and RAGFlow.",
    },
    {
        "topic": "分块与召回",
        "hint": "对比父子分块与固定切分对召回的影响",
        "hint_en": "Compare the effect of parent-child chunking and fixed-size chunking on retrieval recall.",
    },
]


def _tokenize(text: str) -> str:
    return text.lower()


def _score(doc_text: str, term: str) -> int:
    return _tokenize(doc_text).count(term.lower())


_OBSOLETES_RE = re.compile(r"Obsoletes:\s*([0-9][0-9,\s]{0,80})")


def _parse_obsoletes(head: str) -> list[str]:
    """从新版 RFC 页眉的 `Obsoletes:` 行解析出被废弃的旧编号。

    RFC 只在**新版**里声明它废弃了谁，旧版文件本身不写 "Obsoleted by"，
    所以版本关系必须从新版反向建立——这是真实数据，不是人工编的配对表。
    """
    match = _OBSOLETES_RE.search(head)
    if not match:
        return []
    return [token for token in re.findall(r"\d{3,5}", match.group(1))]


cli = typer.Typer(add_completion=False, help="从真实数据构建陷阱清单")


@cli.command()
def main() -> None:
    import asyncio

    async def _run() -> None:
        settings = get_settings()
        conn = await connect(settings.database_url)
        try:
            docs = await conn.fetch(
                """
                SELECT doc_id, title, domain, status, superseded_by, char_count
                FROM documents ORDER BY domain, doc_id
                """
            )
            # 只取前 4000 字符做命中统计，避免把整库读进内存
            samples = await conn.fetch(
                "SELECT doc_id, domain, left(raw_text, 4000) AS head FROM documents"
            )

            # ---------------- 真实建立「版本冲突」关系 ----------------
            # 旧版文件不写 "Obsoleted by"，只能从新版的 "Obsoletes:" 反向推导。
            # 注意 doc_id 可能是 rfc793 或 rfc-793 两种形式，统一按编号建索引。
            number_to_id: dict[str, str] = {}
            for row in docs:
                match = re.fullmatch(r"rfc-?(\d{3,5})", row["doc_id"])
                if match:
                    number_to_id[match.group(1)] = row["doc_id"]

            linked: list[tuple[str, str]] = []
            for row in samples:
                if row["domain"] != "network":
                    continue
                for number in _parse_obsoletes(row["head"]):
                    old_id = number_to_id.get(number)
                    new_id = row["doc_id"]
                    if not old_id or old_id == new_id:
                        continue
                    await conn.execute(
                        "UPDATE documents SET status='deprecated', superseded_by=$1 "
                        "WHERE doc_id=$2 AND status <> 'deprecated'",
                        new_id,
                        old_id,
                    )
                    await conn.execute(
                        "UPDATE child_chunks SET doc_status='deprecated', superseded_by=$1 "
                        "WHERE doc_id=$2",
                        new_id,
                        old_id,
                    )
                    linked.append((old_id, new_id))
            docs = await conn.fetch(
                """
                SELECT doc_id, title, domain, status, superseded_by, char_count
                FROM documents ORDER BY domain, doc_id
                """
            )
        finally:
            await conn.close()

        heads = {row["doc_id"]: row["head"] for row in samples}

        # ---------------- 版本冲突：真实 deprecated → active 配对 ----------------
        version_pairs = []
        by_id = {row["doc_id"]: row for row in docs}
        for row in docs:
            if row["status"] != "deprecated":
                continue
            target = row["superseded_by"]
            version_pairs.append(
                {
                    "old_doc": row["doc_id"],
                    "old_title": row["title"],
                    "old_version": None,
                    "new_doc": target,
                    "new_exists": bool(target and target in by_id),
                    "topic": "RFC 废弃与替代" if row["doc_id"].startswith("rfc-") else "文档版本演进",
                }
            )

        # ---------------- 同名异义：按领域统计真实命中 ----------------
        # 用 SQL 做整篇词频统计（head 截断会漏掉后半篇的术语，导致误判"语料不足"）。
        # 排序按「词频密度」而非绝对次数：否则 200KB 的链接清单会挤掉真正的解释性文档。
        async def term_hits(term: str) -> dict[str, list[str]]:
            probe = await connect(settings.database_url)
            try:
                rows = await probe.fetch(
                    """
                    SELECT doc_id, domain, char_count,
                           (length(lower(raw_text))
                            - length(replace(lower(raw_text), $1, '')))
                           / greatest(length($1), 1) AS hits
                    FROM documents
                    WHERE doc_id NOT LIKE '%awesome%'
                    """,
                    term.lower(),
                )
            finally:
                await probe.close()
            scored: dict[str, list[tuple[float, str]]] = {}
            for row in rows:
                if row["hits"] < 3:
                    continue
                density = row["hits"] / max(row["char_count"], 1) * 1000
                scored.setdefault(row["domain"], []).append((density, row["doc_id"]))
            return {
                domain: [doc_id for _, doc_id in sorted(items, reverse=True)[:8]]
                for domain, items in scored.items()
            }

        homonym_entries = []
        for item in HOMONYMS:
            term = str(item["term"])
            senses = item["senses"]
            hits = await term_hits(term)
            hits = {domain: hits.get(domain, []) for domain in senses}
            if sum(1 for v in hits.values() if v) >= 2:
                homonym_entries.append(
                    {
                        "term": term,
                        "senses": senses,
                        "doc_hits": hits,
                        "ready": True,
                        "note": "两个领域都有足量命中，可直接构造串域对抗题",
                    }
                )
            else:
                homonym_entries.append(
                    {
                        "term": term,
                        "senses": senses,
                        "doc_hits": hits,
                        "ready": False,
                        "note": "命中不足，需补充语料或调整阈值",
                    }
                )

        # ---------------- 跨文档多跳：按主题找候选文档 ----------------
        multihop_entries = []
        for topic in MULTIHOP_TOPICS:
            keyword = topic["topic"]
            candidates = [
                row["doc_id"]
                for row in docs
                if any(part in row["title"] for part in keyword.split())
                or keyword.split()[0].lower() in (heads.get(row["doc_id"], "").lower())
            ][:6]
            multihop_entries.append({**topic, "doc_candidates": candidates, "ready": len(candidates) >= 2})

        manifest = {
            "generated_from": "documents table",
            "total_docs": len(docs),
            "by_domain": {
                d: sum(1 for row in docs if row["domain"] == d) for d in ("ai", "network", "se")
            },
            "deprecated_docs": sum(1 for row in docs if row["status"] == "deprecated"),
            "version_conflicts": version_pairs,
            "homonyms": homonym_entries,
            "multihop": multihop_entries,
        }
        write_json(EVAL_ROOT / "trap_manifest.json", manifest)

        typer.echo(f"文档总数 {len(docs)}，其中 deprecated {manifest['deprecated_docs']}")
        typer.echo(f"版本冲突对：{len(version_pairs)}（真实配对 {sum(1 for p in version_pairs if p['new_exists'])}）")
        ready_h = sum(1 for e in homonym_entries if e["ready"])
        typer.echo(f"同名异义：{len(homonym_entries)} 组，可用 {ready_h} 组")
        ready_m = sum(1 for e in multihop_entries if e["ready"])
        typer.echo(f"跨文档多跳：{len(multihop_entries)} 组，候选充足 {ready_m} 组")

        # ---------------- 生成候选问题（需人工标注 gold_evidence）----------------
        candidates_path = EVAL_ROOT / "eval_candidates.jsonl"
        with candidates_path.open("w", encoding="utf-8") as fh:
            for entry in homonym_entries:
                if not entry["ready"]:
                    continue
                for domain, sense in entry["senses"].items():
                    hits = entry["doc_hits"].get(domain) or []
                    if not hits:
                        continue
                    question = (
                        f"在 {domain} 语境下，{entry['term']} 指的是什么？"
                        f"请结合文档说明它的作用与工作方式。"
                    )
                    question_en = (
                        f'In the {domain} domain, what does "{entry["term"]}" mean? '
                        f"Explain its role and how it works, citing the source."
                    )
                    fh.write(
                        json.dumps(
                            {
                                "qid": f"Q-HOM-{entry['term'].upper()}-{domain}",
                                "category": "homonym",
                                "expected_domain": domain,
                                "question": question,
                                "question_en": question_en,
                                "sense": sense,
                                "gold_doc_candidates": hits,
                                "answerable": True,
                                "gold_evidences": [],
                                "needs_labeling": True,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            for pair in version_pairs:
                if not pair["new_exists"]:
                    continue
                fh.write(
                    json.dumps(
                        {
                            "qid": f"Q-VER-{pair['old_doc']}",
                            "category": "version_conflict",
                            "question": (
                                f"{pair['old_doc']} 与 {pair['new_doc']} 在技术内容上有哪些关键差异？"
                                f"应以哪一份为准？"
                            ),
                            "question_en": (
                                f"What are the key technical differences between "
                                f"{pair['old_doc']} and {pair['new_doc']}, and which one takes precedence?"
                            ),
                            "old_doc": pair["old_doc"],
                            "new_doc": pair["new_doc"],
                            "answerable": True,
                            "gold_evidences": [],
                            "needs_labeling": True,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            for entry in multihop_entries:
                if not entry["ready"]:
                    continue
                fh.write(
                    json.dumps(
                        {
                            "qid": f"Q-MH-{re.sub(r'[^A-Za-z0-9]+', '-', entry['topic']).strip('-')}",
                            "category": "multi_hop",
                            "question": entry["hint"],
                            "question_en": entry.get("hint_en", ""),
                            "gold_doc_candidates": entry["doc_candidates"],
                            "answerable": True,
                            "gold_evidences": [],
                            "needs_labeling": True,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        count = sum(1 for _ in candidates_path.open(encoding="utf-8"))
        typer.echo(f"候选问题 {count} 条 → {candidates_path}")
        typer.echo("下一步：人工补 gold_evidences(span) 后，才可当作评测集使用。")

    asyncio.run(_run())


if __name__ == "__main__":
    cli()
