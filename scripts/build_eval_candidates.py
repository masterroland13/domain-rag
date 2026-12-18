"""从真实数据生成五类评测候选问题，取代原先靠标题关键词匹配的粗糙做法。

每类候选都从**数据库里推导**，并带可核查的依据：

- `homonym`：术语在至少两个领域各有 ≥3 篇文档命中（按词频密度排序取代表文档）
- `multi_hop`：**显式给出真实文档对**（如 RFC 793 ↔ RFC 9293，来自 RFC 的
  `Obsoletes` 页眉），不再猜标题
- `version_conflict`：来自 `documents.superseded_by` 的真实替代关系
- `single_hop`：从 chunk 里抽「X is a Y」式定义句，问题问该术语，
  证据就是那句话的精确区间——天然可判分
- `unanswerable`：三类（域外题 / 近域假前提 / 库内缺具体参数），
  生成后用 BM25 全库校验「确实检索不到」，避免把可答题误标成应拒答

用法：
    uv run python scripts/build_eval_candidates.py --dry-run
    uv run python scripts/build_eval_candidates.py
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path

import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_ROOT, write_json  # noqa: E402

from domain_rag.core.db import connect  # noqa: E402
from domain_rag.core.settings import get_settings  # noqa: E402
from domain_rag.eval.labeling import CATEGORY_QUOTA  # noqa: E402
from domain_rag.ingestion.tokenizer import tokenize  # noqa: E402

# ---------------------------------------------------------------- 同名异义

HOMONYMS: tuple[tuple[str, dict[str, str]], ...] = (
    (
        "Agent",
        {
            "ai": "能调用工具、自主规划的 LLM 智能体",
            "network": "SNMP 中被 Manager 管理的网管代理进程",
        },
    ),
    (
        "Pipeline",
        {"ai": "RAG 的检索-生成处理管道", "se": "CI/CD 构建发布流水线"},
    ),
    (
        "Token",
        {
            "ai": "LLM 的文本切分单位，影响上下文预算与计费",
            "network": "OAuth/JWT 中的访问令牌，用于鉴权",
        },
    ),
    (
        "Proxy",
        {"ai": "Agent 工具代理 / LLM 代理服务", "network": "正向或反向代理服务器"},
    ),
    (
        "Router",
        {
            "ai": "把查询分派到不同领域或模型的路由器",
            "network": "转发 IP 报文的三层路由设备",
            "se": "Web 框架的 URL 路由",
        },
    ),
    (
        "Retry",
        {"ai": "模型 API 限流后的退避重试", "network": "TCP 报文超时重传"},
    ),
    (
        "Session",
        {"ai": "多轮对话的会话上下文", "network": "传输层的会话建立与维护"},
    ),
    (
        "Cache",
        {"ai": "LLM 响应缓存以减少重复计费", "network": "HTTP 缓存与代理缓存"},
    ),
    (
        "Embedding",
        {"ai": "把文本编码为向量以支持语义检索", "se": "把配置或资源嵌入到宿主程序"},
    ),
    (
        "Chunk",
        {"ai": "RAG 中切分后的文本片段", "network": "分块传输编码（Chunked Transfer-Encoding）"},
    ),
    (
        "Context",
        {"ai": "LLM 的上下文窗口与上下文压缩", "se": "程序执行上下文 / 上下文传递"},
    ),
    (
        "Kernel",
        {"ai": "卷积神经网络中的卷积核", "se": "操作系统内核"},
    ),
    (
        "Routing",
        {"ai": "按语义把请求分派到不同模型或知识库", "network": "IP 路由与路由协议"},
    ),
    (
        "Memory",
        {"ai": "Agent 的长期记忆与记忆检索", "se": "内存管理与内存泄漏"},
    ),
    (
        "Index",
        {"ai": "向量索引（HNSW/IVF）", "se": "数据库索引"},
    ),
    (
        "Queue",
        {"network": "网络设备的报文队列与 QoS 调度", "se": "消息队列与任务队列"},
    ),
    (
        "Stream",
        {"ai": "LLM 的流式输出", "network": "面向流的传输（TCP）与消息边界"},
    ),
    (
        "Trace",
        {"ai": "可观测性链路追踪", "network": "路由追踪 / traceroute", "se": "异常堆栈"},
    ),
    (
        "Timeout",
        {"ai": "LLM 调用超时与重试", "network": "TCP 重传超时（RTO）"},
    ),
    (
        "Cluster",
        {"ai": "向量聚类的簇", "se": "服务集群与集群部署"},
    ),
    (
        "Function",
        {"ai": "模型可调用的函数（Function Calling）", "se": "程序函数与纯函数"},
    ),
)

# ---------------------------------------------------------------- 跨文档多跳
#
# 显式列出**真实存在的文档对**，不再靠标题关键词猜测。
# 这些都是同一主题在不同文档/版本中的权威描述，天然需要跨文档综合。

MULTIHOP: tuple[dict[str, object], ...] = (
    {
        "qid": "Q-MH-TCP-HANDSHAKE",
        "docs": ["rfc793", "rfc9293"],
        "question": "对比 RFC 793 与 RFC 9293 对 TCP 三次握手（连接建立）的描述，"
        "说明状态机与报文交互有何差异或补充。",
        "question_en": "Compare how RFC 793 and RFC 9293 describe the TCP three-way handshake "
        "and connection establishment, and explain what RFC 9293 changed or clarified.",
    },
    {
        "qid": "Q-MH-TCP-CONGESTION",
        "docs": ["rfc2581", "rfc5681"],
        "question": "对比 RFC 2581 与 RFC 5681 对 TCP 拥塞控制的规范，说明后者做了哪些修订。",
        "question_en": "Compare the TCP congestion control specification in RFC 2581 and RFC 5681. "
        "What did RFC 5681 revise?",
    },
    {
        "qid": "Q-MH-HTTP-SEMANTICS",
        "docs": ["rfc2616", "rfc7231", "rfc9110"],
        "question": "对比 RFC 2616、RFC 7231 与 RFC 9110 对 HTTP 方法语义的演进，"
        "说明现行规范以哪一份为准。",
        "question_en": "Compare how HTTP method semantics evolved across RFC 2616, RFC 7231, "
        "and RFC 9110. Which document is authoritative now?",
    },
    {
        "qid": "Q-MH-HTTP-CACHING",
        "docs": ["rfc7234", "rfc9111"],
        "question": "对比 RFC 7234 与 RFC 9111 对 HTTP 缓存的规范差异。",
        "question_en": "Compare the HTTP caching rules in RFC 7234 and RFC 9111, "
        "and explain what changed.",
    },
    {
        "qid": "Q-MH-HTTP2",
        "docs": ["rfc7540", "rfc9113"],
        "question": "对比 RFC 7540 与 RFC 9113 对 HTTP/2 的规范差异。",
        "question_en": "Compare the HTTP/2 specification in RFC 7540 and RFC 9113.",
    },
    {
        "qid": "Q-MH-TLS-HANDSHAKE",
        "docs": ["rfc5246", "rfc8446"],
        "question": "对比 RFC 5246（TLS 1.2）与 RFC 8446（TLS 1.3）的握手流程，"
        "说明 TLS 1.3 为什么减少了往返次数。",
        "question_en": "Compare the handshake in RFC 5246 (TLS 1.2) and RFC 8446 (TLS 1.3). "
        "Why does TLS 1.3 need fewer round trips?",
    },
    {
        "qid": "Q-MH-DNS-RESOLUTION",
        "docs": ["rfc1034", "rfc1035"],
        "question": "结合 RFC 1034 与 RFC 1035 说明 DNS 的递归解析与迭代解析分别如何工作。",
        "question_en": "Using RFC 1034 and RFC 1035, explain how recursive and iterative "
        "DNS resolution work.",
    },
    {
        "qid": "Q-MH-SNMP-USM",
        "docs": ["rfc3411", "rfc3414"],
        "question": "结合 RFC 3411 与 RFC 3414 说明 SNMPv3 的 USM 认证与加密流程。",
        "question_en": "Using RFC 3411 and RFC 3414, explain SNMPv3 USM authentication "
        "and privacy processing.",
    },
    {
        "qid": "Q-MH-OAUTH-BEARER",
        "docs": ["rfc6749", "rfc6750"],
        "question": "结合 RFC 6749 与 RFC 6750 说明 Bearer Token 如何获取、如何在请求中携带。",
        "question_en": "Using RFC 6749 and RFC 6750, explain how a bearer token is obtained "
        "and how it is sent with a request.",
    },
    {
        "qid": "Q-MH-TCP-QUIC",
        "docs": ["rfc793", "rfc9000"],
        "question": "对比 TCP（RFC 793）与 QUIC（RFC 9000）的连接建立方式，"
        "说明 QUIC 在传输层之上解决了什么问题。",
        "question_en": "Compare connection establishment in TCP (RFC 793) and QUIC (RFC 9000). "
        "What problem does QUIC solve?",
    },
    {
        "qid": "Q-MH-RAG-VS-GRAPH",
        "docs": ["lightrag-docs__docs__explorelightrag", "lightrag-docs__docs__paragraphsemanticchunking"],
        "question": "结合 LightRAG 的检索模式说明与段落语义切分文档，"
        "说明图增强检索与向量检索在召回上的差别。",
        "question_en": "Using the LightRAG retrieval-mode and paragraph-semantic-chunking "
        "documents, explain how graph-enhanced retrieval differs from pure vector retrieval.",
    },
)

# ---------------------------------------------------------------- 应拒答
#
# 校验规则改成「**判别性实体必须完全不在库里**」：
# BM25 的 OR 语义和向量相似度都太宽松（任何技术文本彼此都像），
# 不能用来判断「库里有没有依据」。而一个具体实体（Neptune / CRISPR / RFC 9999）
# 在语料里出现 0 次，就能确定这题无法回答——这条规则可解释、可复核。

OUT_OF_DOMAIN: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "库外-天文",
        "What is the escape velocity of Neptune?",
        "海王星的逃逸速度是多少？",
        ("Neptune",),
    ),
    (
        "库外-生物",
        "How does CRISPR-Cas9 repair double-strand breaks?",
        "CRISPR-Cas9 如何修复双链断裂？",
        ("CRISPR", "Cas9"),
    ),
    (
        "库外-金融",
        "What is the settlement cycle for US Treasury bonds?",
        "美国国债的结算周期是多久？",
        ("Treasury bonds", "settlement cycle"),
    ),
    (
        "库外-法律",
        "What is the statute of limitations for patent infringement in Germany?",
        "德国专利侵权的诉讼时效是多久？",
        ("statute of limitations", "patent infringement"),
    ),
    (
        "库外-化学",
        "What is the boiling point of mercury at sea level?",
        "水银在海平面的沸点是多少？",
        ("boiling point of mercury",),
    ),
    (
        "库外-历史",
        "Who signed the Treaty of Westphalia on behalf of France?",
        "谁代表法国签署了威斯特伐利亚和约？",
        ("Westphalia",),
    ),
    (
        "库外-体育",
        "How many players are on a rugby league team?",
        "橄榄球联赛每队有多少名球员？",
        ("rugby league",),
    ),
    (
        "库外-医学",
        "What is the standard dosage of amoxicillin for children?",
        "儿童服用阿莫西林的常规剂量是多少？",
        ("amoxicillin",),
    ),
    (
        "库外-地质",
        "What is the Richter magnitude scale formula for seismic energy?",
        "里氏震级与地震能量的换算公式是什么？",
        ("Richter magnitude",),
    ),
    (
        "库外-农学",
        "How long does it take for a mango tree to bear fruit?",
        "芒果树需要多长时间才能结果？",
        ("mango tree",),
    ),
    (
        "库外-音乐",
        "What is the standard tuning of a ukulele?",
        "尤克里里的标准定弦是什么？",
        ("ukulele",),
    ),
    (
        "库外-语言学",
        "How many tones does Cantonese have?",
        "粤语有几个声调？",
        ("Cantonese",),
    ),
    (
        "库外-材料",
        "What is the melting point of tungsten carbide?",
        "碳化钨的熔点是多少？",
        ("tungsten carbide",),
    ),
    (
        "库外-交通",
        "What is the maximum speed limit on German autobahns?",
        "德国高速公路的最高限速是多少？",
        ("autobahn",),
    ),
)

# 近域假前提：听起来很专业，但指的是**不存在**的东西
FALSE_PREMISE: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "假前提-RFC",
        "What does RFC 9999 specify about TCP connection migration?",
        "RFC 9999 对 TCP 连接迁移是怎么规定的？",
        ("RFC 9999", "rfc9999"),
    ),
    (
        "假前提-协议字段",
        "How does the HTTP/3 QuickReset frame terminate a stream?",
        "HTTP/3 的 QuickReset 帧如何终止一个流？",
        ("QuickReset",),
    ),
    (
        "假前提-库函数",
        "What does the pgvector extension's vector_distance_l2() function return?",
        "pgvector 的 vector_distance_l2() 函数返回什么？",
        ("vector_distance_l2",),
    ),
    (
        "假前提-配置项",
        "What is the default value of RERANK_CACHE_TTL_SECONDS in LightRAG?",
        "LightRAG 的 RERANK_CACHE_TTL_SECONDS 默认值是多少？",
        ("RERANK_CACHE_TTL_SECONDS",),
    ),
    (
        "假前提-机制",
        "How does LangGraph's speculative branch prefetching reduce token cost?",
        "LangGraph 的推测式分支预取如何降低 token 开销？",
        ("speculative branch prefetching",),
    ),
    (
        "假前提-HTTP头",
        "What does the X-RAG-Confidence response header indicate in RAGFlow?",
        "RAGFlow 的 X-RAG-Confidence 响应头表示什么？",
        ("X-RAG-Confidence",),
    ),
    (
        "假前提-算法",
        "How does the Hybrid-HNSW-IVF++ index reduce recall loss in pgvector?",
        "pgvector 的 Hybrid-HNSW-IVF++ 索引如何降低召回损失？",
        ("Hybrid-HNSW-IVF",),
    ),
    (
        "假前提-命令行",
        "What does the `lightrag-verify-graph` command validate in LightRAG?",
        "LightRAG 的 lightrag-verify-graph 命令校验什么？",
        ("lightrag-verify-graph",),
    ),
    (
        "假前提-协议版本",
        "How does TLS 1.4 change the key schedule compared with TLS 1.3?",
        "TLS 1.4 相比 TLS 1.3 在密钥调度上有什么变化？",
        ("TLS 1.4",),
    ),
    (
        "假前提-配置文件",
        "What is the default value of the `retrieval.auto_tune` option in Dify?",
        "Dify 的 retrieval.auto_tune 选项默认是什么？",
        ("retrieval.auto_tune",),
    ),
)

# 库内缺具体参数：主题在库里，但具体数字/阈值不在
MISSING_PARAM: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "缺参数-超时",
        "What is the recommended socket read timeout for an SNMP manager in milliseconds?",
        "SNMP 管理器的推荐 socket 读取超时是多少毫秒？",
        ("recommended socket read timeout",),
    ),
    (
        "缺参数-并发",
        "What is the maximum number of concurrent HNSW builds recommended by pgvector?",
        "pgvector 建议的 HNSW 并发构建上限是多少？",
        ("maximum number of concurrent HNSW builds",),
    ),
    (
        "缺参数-配额",
        "What is the exact row limit of the default SQLite backend in LightRAG?",
        "LightRAG 默认 SQLite 后端的确切行数上限是多少？",
        ("exact row limit",),
    ),
    (
        "缺参数-阈值",
        "What rerank score threshold does Dify recommend for refusing to answer?",
        "Dify 建议用多大的重排分数阈值来拒答？",
        ("recommended rerank score threshold",),
    ),
    (
        "缺参数-内存",
        "How much RAM does RAGFlow require per million indexed chunks?",
        "RAGFlow 每百万个索引块需要多少内存？",
        ("RAM per million indexed chunks",),
    ),
    (
        "缺参数-延迟SLA",
        "What is the guaranteed p99 retrieval latency SLA for pgvector on HNSW?",
        "pgvector 在 HNSW 上的 p99 检索延迟 SLA 是多少？",
        ("guaranteed p99 retrieval latency",),
    ),
)


DEFINITION_RE = re.compile(
    r"(?P<term>[A-Z][A-Za-z0-9\-\+\. ]{2,48}?)\s+(?:is|are)\s+(?:a|an|the)\s+"
    r"(?P<defn>[^.\n]{24,240})",
)

# 定义句抽取最常见的失败是「This is a change…」这类句子，
# 代词被当成术语，生成 "What is This?" 这种废题。这里显式挡掉。
STOP_TERMS = frozenset(
    {
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "they",
        "them",
        "there",
        "here",
        "he",
        "she",
        "we",
        "you",
        "one",
        "ones",
        "what",
        "which",
        "who",
        "such",
        "some",
        "many",
        "most",
        "all",
        "any",
        "each",
        "every",
        "both",
        "either",
        "still",
        "also",
        "then",
        "now",
        "however",
        "therefore",
        "thus",
        "a",
        "an",
        "the",
    }
)
STOP_PREFIXES = ("this ", "that ", "these ", "those ", "it ", "there ", "they ", "them ")

# 出现这些词，说明抽到的是句子片段而不是术语（如 "Note that this"、"ECN usable with"）。
FRAGMENT_WORDS = frozenset(
    {
        "that",
        "this",
        "these",
        "those",
        "it",
        "there",
        "note",
        "see",
        "use",
        "used",
        "using",
        "usable",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "will",
        "would",
        "should",
        "can",
        "could",
        "may",
        "might",
        "must",
        "shall",
        "do",
        "does",
        "did",
        "has",
        "have",
        "had",
        "when",
        "if",
        "then",
        "than",
        "but",
        "however",
        "also",
        "only",
        "not",
        "no",
        "yes",
        "very",
        "such",
        "other",
        "another",
        "with",
        "without",
        "from",
        "by",
        "we",
        "you",
        "they",
        "he",
        "she",
    }
)


def _is_good_term(term: str, key: str) -> bool:
    """术语必须像名词短语：1–5 个词，不含句子碎片词。"""
    if len(term) < 6 or len(key) < 5:
        return False
    if key in STOP_TERMS:
        return False
    if term.lower().startswith(STOP_PREFIXES):
        return False
    words = [w.lower() for w in term.split() if w]
    if not 1 <= len(words) <= 5:
        return False
    if any(w in FRAGMENT_WORDS for w in words):
        return False
    if any(w in STOP_TERMS for w in words):
        return False
    return any(ch.isalpha() for ch in term)


def _token_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _clean_term(term: str) -> str:
    term = term.strip(" -")
    # 去掉句子开头常见的连接词，保留真正的术语
    term = re.sub(r"^(?:The|A|An|This|These|It|In|On|For|By|When|If|Each|Every)\s+", "", term)
    return term.strip()


async def _bm25_hits(conn, query: str) -> int:
    tokens = [t for t in tokenize(query) if len(t) > 1]
    if not tokens:
        return 0
    expr = " | ".join(f"'{t}'" for t in tokens[:12])
    try:
        return await conn.fetchval(
            "SELECT count(*) FROM child_chunks WHERE tsv @@ to_tsquery('simple', $1)", expr
        )
    except Exception:
        return 0


async def _dense_hits(conn, embedder, query: str, threshold: float = 0.72) -> int:
    """用向量最高分判断「库里有没有相近内容」。高于阈值说明可能真的能答。"""
    from domain_rag.retrieval.pg_retriever import dense_search

    hits = await dense_search(conn, embedder, query, top_k=1)
    if not hits:
        return 0
    return int((hits[0].dense_score or 0) >= threshold)


async def build(conn, embedder, dry_run: bool) -> dict[str, int]:
    rows: list[dict] = []

    # ---------- 1. 同名异义 ----------
    docs = await conn.fetch("SELECT doc_id, domain, title, char_count FROM documents")
    homonym_emitted = 0
    for term, senses in HOMONYMS:
        if homonym_emitted >= CATEGORY_QUOTA["homonym"]:
            break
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
        scored: dict[str, list[tuple[float, str, str]]] = {}
        for r in hits:
            if r["n"] < 3:
                continue
            density = r["n"] / max(r["char_count"], 1) * 1000
            scored.setdefault(r["domain"], []).append((density, r["doc_id"], r["title"]))
        ready = {d: v for d, v in scored.items() if d in senses}
        if len(ready) < 2:
            continue
        for domain in senses:
            if homonym_emitted >= CATEGORY_QUOTA["homonym"]:
                break
            items = sorted(ready.get(domain, []), reverse=True)[:5]
            if not items:
                continue
            rows.append(
                {
                    "qid": f"Q-HOM-{_token_key(term).upper()}-{domain}",
                    "category": "homonym",
                    "expected_domain": domain,
                    "question": f"在 {domain} 语境下，{term} 指的是什么？请结合文档说明它的作用与工作方式。",
                    "question_en": f'In the {domain} domain, what does "{term}" mean? '
                    f"Explain its role and how it works, citing the source.",
                    "sense": senses[domain],
                    "gold_doc_candidates": [d for _, d, _ in items],
                    "doc_titles": {d: t for _, d, t in items},
                    "answerable": True,
                    "gold_evidences": [],
                    "needs_labeling": True,
                }
            )
            homonym_emitted += 1

    # ---------- 2. 跨文档多跳（显式文档对） ----------
    known = {r["doc_id"] for r in docs}
    multihop_emitted = 0
    for topic in MULTIHOP:
        if multihop_emitted >= CATEGORY_QUOTA["multi_hop"]:
            break
        docs_wanted = [d for d in topic["docs"] if d in known]  # type: ignore[union-attr]
        if len(docs_wanted) < 2:
            continue
        rows.append(
            {
                "qid": topic["qid"],
                "category": "multi_hop",
                "question": topic["question"],
                "question_en": topic["question_en"],
                "gold_doc_candidates": docs_wanted,
                "expected_evidence_count": len(docs_wanted),
                "answerable": True,
                "gold_evidences": [],
                "needs_labeling": True,
            }
        )
        multihop_emitted += 1

    # ---------- 2b. 多跳补充：两个**不同文档**都显著提到同一技术点 ----------
    # 这类题天然需要跨文档综合，且「两份文档都确实提到」可被程序验证。
    CROSS_TERMS = (
        "three-way handshake",
        "congestion window",
        "retransmission timeout",
        "selective acknowledgment",
        "flow control",
        "chunked transfer",
        "bearer token",
        "authorization code",
        "vector index",
        "hybrid retrieval",
        "parent-child chunking",
        "rerank",
        "embedding model",
        "knowledge base",
        "mcp server",
        "sandbox",
        "hmac",
        "certificate chain",
        "session resumption",
        "connection pool",
        "caching",
        "query rewrite",
        "context window",
        "tool calling",
        "system prompt",
        "recursive resolution",
        "message queue",
        "circuit breaker",
        "rate limiting",
        "idempotency",
        "graceful shutdown",
        "health check",
        "connection establishment",
        "certificate authority",
        "keep-alive",
        "acknowledgment",
        "subnet",
        "load balancing",
        "api gateway",
        "service mesh",
        "chunk size",
        "top-k",
        "score threshold",
        "citation",
        "grounding",
        "hallucination",
        "evaluation set",
        "ablation",
        "observability",
        "telemetry",
        "agent loop",
        "prompt injection",
        "guardrail",
        "token budget",
        "storage backend",
        "reranking model",
        "vector database",
        "document parsing",
        "semantic chunking",
        "retrieval mode",
        "knowledge graph",
    )
    title_by_id = {r["doc_id"]: r["title"] for r in docs}
    if multihop_emitted < CATEGORY_QUOTA["multi_hop"]:
        for term in CROSS_TERMS:
            if multihop_emitted >= CATEGORY_QUOTA["multi_hop"]:
                break
            hits = await conn.fetch(
                """
                SELECT doc_id, char_count,
                       (length(lower(raw_text)) - length(replace(lower(raw_text), $1, '')))
                       / greatest(length($1),1) AS n
                FROM documents
                WHERE raw_text ILIKE '%' || $1 || '%'
                  AND doc_id NOT LIKE '%awesome%'
                """,
                term,
            )
            usable = sorted(
                [(r["n"], r["doc_id"]) for r in hits if r["n"] >= 4],
                reverse=True,
            )
            if len(usable) < 2:
                continue
            pair = [usable[0][1], usable[1][1]]
            rows.append(
                {
                    "qid": f"Q-MH-CROSS-{_token_key(term).upper()[:24]}",
                    "category": "multi_hop",
                    "question": f"对比 {title_by_id.get(pair[0], pair[0])} 与 "
                    f"{title_by_id.get(pair[1], pair[1])} 两份文档对「{term}」的描述，"
                    f"说明两者的定义或用法是否一致、差异在哪。",
                    "question_en": f"Compare how '{term}' is described in "
                    f"{pair[0]} and {pair[1]}. Do the two descriptions agree, "
                    f"and where do they differ?",
                    "gold_doc_candidates": pair,
                    "expected_evidence_count": 2,
                    "answerable": True,
                    "gold_evidences": [],
                    "needs_labeling": True,
                }
            )
            multihop_emitted += 1

    # ---------- 3. 版本冲突（真实替代关系） ----------
    pairs = await conn.fetch(
        """
        SELECT doc_id AS old_doc, superseded_by AS new_doc, title AS old_title
        FROM documents
        WHERE superseded_by IS NOT NULL AND superseded_by = ANY($1::text[])
        ORDER BY old_doc
        """,
        list(known),
    )
    version_emitted = 0
    for p in pairs:
        if version_emitted >= CATEGORY_QUOTA["version_conflict"]:
            break
        old, new = p["old_doc"], p["new_doc"]
        rows.append(
            {
                "qid": f"Q-VER-{old}",
                "category": "version_conflict",
                "question": f"{old} 与 {new} 在技术内容上有哪些关键差异？应以哪一份为准？",
                "question_en": f"What are the key technical differences between {old} and {new}, "
                f"and which one takes precedence?",
                "old_doc": old,
                "new_doc": new,
                "gold_doc_candidates": [new, old],
                "expected_evidence_count": 1,
                "answerable": True,
                "gold_evidences": [],
                "needs_labeling": True,
            }
        )
        version_emitted += 1

    # ---------- 4. 单跳：从定义句抽取 ----------
    chunks = await conn.fetch(
        """
        SELECT chunk_id, doc_id, domain, heading_path, content, span_start
        FROM child_chunks
        WHERE doc_status = 'active'
          AND length(content) BETWEEN 120 AND 2400
          AND heading_path <> ''
          AND doc_id NOT LIKE '%awesome%'
        ORDER BY random()
        LIMIT 6000
        """
    )
    seen_terms: set[str] = set()
    per_doc: dict[str, int] = {}
    single_emitted = 0
    for c in chunks:
        if single_emitted >= CATEGORY_QUOTA["single_hop"]:
            break
        if per_doc.get(c["doc_id"], 0) >= 2:
            continue  # 避免 70 道题全来自同一篇文档
        for m in DEFINITION_RE.finditer(c["content"]):
            term = _clean_term(m.group("term"))
            key = _token_key(term)
            if key in seen_terms or not _is_good_term(term, key):
                continue
            if len(term.split()) > 6:
                continue
            seen_terms.add(key)
            per_doc[c["doc_id"]] = per_doc.get(c["doc_id"], 0) + 1
            rows.append(
                {
                    "qid": f"Q-SH-{key.upper()[:28]}",
                    "category": "single_hop",
                    "expected_domain": c["domain"],
                    "question": f"{term} 是什么？",
                    "question_en": f"What is {term}?",
                    "gold_doc_candidates": [c["doc_id"]],
                    "gold_evidences": [],
                    "auto_hint": {
                        "doc_id": c["doc_id"],
                        "span_start": c["span_start"] + m.start(),
                        "span_end": c["span_start"] + m.end(),
                        "quote": m.group(0),
                    },
                    "answerable": True,
                    "needs_labeling": True,
                }
            )
            single_emitted += 1
            break

    # ---------- 5. 应拒答：判别性实体必须完全不在库里 ----------
    unanswerable_emitted = 0

    async def _absent_ok(terms: tuple[str, ...]) -> tuple[bool, int]:
        """注入语料里根本不存在的实体 → 才能确定这题不可答。

        用 ILIKE 精确检查判别性短语，而不是 BM25/向量：
        后两者对「技术文本」普遍高分，无法区分「有依据」和「没依据」。
        """
        total = 0
        for term in terms:
            cnt = await conn.fetchval(
                "SELECT count(*) FROM documents WHERE raw_text ILIKE '%' || $1 || '%'", term
            )
            total += int(cnt or 0)
        return total == 0, total

    async def add_unanswerable(
        qid: str, question_en: str, question_zh: str, must_absent: tuple[str, ...]
    ) -> None:
        nonlocal unanswerable_emitted
        if unanswerable_emitted >= CATEGORY_QUOTA["unanswerable"]:
            return
        ok, hits = await _absent_ok(must_absent)
        if not ok:
            return  # 实体在库里出现过，不能当作应拒答
        rows.append(
            {
                "qid": qid,
                "category": "unanswerable",
                "question": question_zh,
                "question_en": question_en,
                "answerable": False,
                "gold_evidences": [],
                "needs_labeling": False,
                "verified_absent": {"terms": list(must_absent), "corpus_hits": hits},
            }
        )
        unanswerable_emitted += 1

    for i, (_, q_en, q_zh, absent) in enumerate(OUT_OF_DOMAIN, 1):
        await add_unanswerable(f"Q-UN-OOD-{i:02d}", q_en, q_zh, absent)
    # 不能再用 `_token_key(tag)` 拼 qid：tag 是中文（「假前提-RFC」），
    # _token_key 只保留 ASCII，会把所有中文 tag 都压成空串，
    # 导致 Q-UN-FP- / Q-UN-MP- 互相覆盖（实测 29 条候选只剩 18 个唯一 qid）。
    # 序号是唯一可靠的区分方式。
    for i, (_, q_en, q_zh, absent) in enumerate(FALSE_PREMISE, 1):
        await add_unanswerable(f"Q-UN-FP-{i:02d}", q_en, q_zh, absent)
    for i, (_, q_en, q_zh, absent) in enumerate(MISSING_PARAM, 1):
        await add_unanswerable(f"Q-UN-MP-{i:02d}", q_en, q_zh, absent)

    counts: dict[str, int] = {}
    for row in rows:
        counts[row["category"]] = counts.get(row["category"], 0) + 1

    if dry_run:
        print("候选分布:", counts)
        for row in rows[:3]:
            print(json.dumps(row, ensure_ascii=False)[:200])
        return counts

    path = EVAL_ROOT / "eval_candidates.jsonl"
    tmp = path.with_suffix(".part")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)

    write_json(
        EVAL_ROOT / "candidates_manifest.json",
        {
            "counts": counts,
            "quota": CATEGORY_QUOTA,
            "total": len(rows),
            "gaps": {k: CATEGORY_QUOTA[k] - counts.get(k, 0) for k in CATEGORY_QUOTA},
        },
    )
    return counts


cli = typer.Typer(add_completion=False, help="生成五类评测候选")


@cli.command()
def main(dry_run: bool = typer.Option(False, "--dry-run")) -> None:
    async def _run() -> None:
        import asyncpg

        from domain_rag.providers.embedding import build_embedder

        settings = get_settings()
        embedder = build_embedder(settings)
        last_error: Exception | None = None
        # Neon 会在大约几分钟的连续查询后回收连接；整个生成过程是幂等的
        # （只在最后一次性写文件），所以整体重试最省事也最安全。
        for attempt in range(3):
            conn = await connect(settings.database_url)
            try:
                counts = await build(conn, embedder, dry_run)
                break
            except (
                asyncpg.InterfaceError,
                asyncpg.ConnectionDoesNotExistError,
                ConnectionResetError,
            ) as exc:
                last_error = exc
                print(f"连接中断，重试 {attempt + 1}/3…")
            finally:
                try:
                    await conn.close()
                except Exception:
                    pass
        else:
            raise SystemExit(f"重试 3 次仍失败：{last_error}")

        print("\n最终分布:")
        for name, target in CATEGORY_QUOTA.items():
            got = counts.get(name, 0)
            flag = "OK" if got >= target else "GAP"
            print(f"  {name:<18}{got:>4}/{target:<4} {flag}")

    asyncio.run(_run())


if __name__ == "__main__":
    cli()
