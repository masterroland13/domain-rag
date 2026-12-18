"""中文感知分词。

为什么不用 PostgreSQL 原生分词器：
PG 的 'simple'/'english' 配置按空格切词，中文整句会变成一个词条，BM25 直接失效。
这里用 jieba（挂领域专词表）在应用层预分词，把结果以空格拼接入库到 tokenized_text 列，
再由数据库生成 to_tsvector('simple', tokenized_text)。查询侧必须走同一个 tokenize()。
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import jieba

DEFAULT_DICT_PATH = Path(__file__).resolve().parents[3] / "configs" / "dict" / "domain_terms.txt"

# 只保留有检索价值的字符：中日韩文字、字母、数字、少量连接符
_MEANINGFUL = re.compile(r"[\u4e00-\u9fffa-zA-Z0-9+#._-]")
# 从「中英混排的大词」里再抽出纯 ASCII 片段（如 tcp三次握手过程 -> tcp）
_ASCII_RUN = re.compile(r"[a-z0-9][a-z0-9+#._-]*")


@lru_cache(maxsize=1)
def load_user_dict(path: str | None = None) -> bool:
    """加载领域词典。返回是否成功加载（缺文件不视为错误）。"""
    import logging

    # jieba 默认往 stderr 打印建词典日志，会污染 CLI 与 CI 输出
    jieba.setLogLevel(logging.WARNING)
    target = Path(path) if path else DEFAULT_DICT_PATH
    if not target.exists():
        return False
    jieba.load_userdict(str(target))
    return True


def tokenize(text: str) -> list[str]:
    """搜索引擎模式分词：长词会被额外切出子词，提升召回。"""
    load_user_dict()
    tokens: list[str] = []
    for raw in jieba.cut_for_search(text):
        token = raw.strip()
        if not token or not _MEANINGFUL.search(token):
            continue
        # 纯标点（如 "...", "——"）丢弃；中英统一小写便于匹配
        if not any(ch.isalnum() for ch in token):
            continue
        lowered = token.lower()
        tokens.append(lowered)
        # 中英混排词再补一层 ASCII 子词，保证 RFC 编号 / API 名可被精确匹配
        if any("\u4e00" <= ch <= "\u9fff" for ch in lowered):
            tokens.extend(
                run for run in _ASCII_RUN.findall(lowered) if len(run) >= 2 and run != lowered
            )
    return tokens


def to_tokenized_text(text: str) -> str:
    """入库用的空格分隔形式。"""
    return " ".join(tokenize(text))


# 连写编号：`rfc793`、`sha256`、`ipv6`。文档里常写 `RFC 793`（带空格），
# 题面却写 `rfc793`，直接查询会一条都匹配不上——实测这是版本类问题
# 可答性为 0% 的直接原因。
_GLUED_ID = re.compile(r"^([a-z]+)(\d{2,5})$")


def expand_tokens(tokens: list[str]) -> list[str]:
    """查询侧扩展：把连写编号拆开，同时保留原样。

    只在**查询侧**调用，不动索引。这样：
    - 文档写 `RFC 793` → 索引里是 rfc + 793，拆出来的 793 能命中；
    - 文档写 `RFC793`  → 索引里是 rfc793，原样 token 也能命中。
    """
    out: list[str] = []
    for token in tokens:
        if token not in out:
            out.append(token)
        match = _GLUED_ID.match(token)
        if not match:
            continue
        prefix, digits = match.group(1), match.group(2)
        for part in (prefix, digits):
            if len(part) > 1 and part not in out:
                out.append(part)
    return out
