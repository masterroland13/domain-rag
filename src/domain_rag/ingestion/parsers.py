"""解析层：Markdown / RFC 纯文本 / PDF（MinerU 离线产物）。

设计取舍：
- MD 与 RFC 是纯文本，自己做零依赖解析，保证 span 完全可控；
- 复杂 PDF 走 MinerU 离线批量转 Markdown 后再进 MarkdownParser，
  避免在无 GPU 的本机上跑版面/OCR 模型。
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Protocol

from domain_rag.core.types import DocStatus, Domain, ParsedDocument

_SLUG_STRIP = re.compile(r"[^\w\u4e00-\u9fff-]+")
_RFC_FILE = re.compile(r"rfc(\d+)", re.IGNORECASE)

# ---- YAML frontmatter ----
# 文档站（Mintlify / Docusaurus）的 .mdx 开头是 `---` 包围的元数据块。
# 不解析它会导致：43.5% 的文档标题变成字面量 "---"（实测 307/706），
# 因为 `_first_heading` 把分隔线当成了首行标题。
_FRONTMATTER = re.compile(r"^---\s*\n(.*?)\n---\s*(?:\n|$)", re.DOTALL)
_FM_TITLE = re.compile(r"^title:\s*(.+?)\s*$", re.MULTILINE)
_RFC_PAGE_FURNITURE = re.compile(
    r"^(?:"
    r"RFC\s+\d+\s+.*\b(?:19|20)\d{2}\s*"  # 页眉：RFC 793  Title  September 1981
    r"|.*\[Page\s+\d+\]\s*"  # 任意带 [Page N] 的页脚行
    r")$"
)
_RFC_HEADER_KEYS = (
    "Request for Comments",
    "Category",
    "ISSN",
    "Obsoletes",
    "Obsoleted by",
    "Updates",
    "Updated by",
    "STD",
    "BCP",
)


def slugify(text: str) -> str:
    slug = _SLUG_STRIP.sub("-", text.strip().lower()).strip("-")
    return re.sub(r"-{2,}", "-", slug) or "doc"


# ---- Markdown 文档里的 MDX / HTML 组件清洗 ----
# 这些标签来自 Mintlify / Docusaurus / Nextra 等文档框架，对检索是纯噪声：
# `<Card`、`title=`、`>` 会被 jieba 与向量当成词，制造假匹配并浪费 token 预算。
_FENCE = re.compile(r"^\s*(```|~~~)")
_MDX_COMMENT = re.compile(r"\{/\*.*?\*/\}", re.DOTALL)
_TAGGED_TITLE = re.compile(
    r"^\s*<(Tab|Card|Accordion|Steps|Step|Column|Info|Tip|Warning|Note|Check)\b"
    r'[^>]*\btitle="([^"]{1,80})"[^>]*>\s*$',
    re.IGNORECASE,
)
_IMG_TAG = re.compile(r"<img\b([^>]*)>", re.IGNORECASE)
_IMG_ALT = re.compile(r'alt="([^"]*)"', re.IGNORECASE)
_MD_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_ANY_TAG = re.compile(r"</?([A-Za-z][A-Za-z0-9]*)\b[^>]*?/?>", re.IGNORECASE)


def _keep_alt(match: re.Match[str]) -> str:
    """图片标签换成它的 alt 文本：路径是噪声，但 alt 往往有语义（如 "Agent 预览图"）。"""
    alt = _IMG_ALT.search(match.group(1))
    return alt.group(1).strip() if alt else ""


def strip_markup(text: str) -> str:
    """清掉 Markdown 里的 MDX/HTML 组件标签，保留正文与代码块。

    四条规则：
    1. 代码块（``` / ~~~）内一律不动 —— 代码里的 `<div>` 是内容，不是噪声；
    2. 带 title 的容器标签转成小标题（`<Tab title="Python">` → `### Python`），
       标题本身有检索价值，直接删会丢语义；
    3. 图片（`<img>` 与 `![](path)`）只保留 alt 文本，路径直接丢弃；
    4. 其余标签删除，并压缩多余空行。
    """
    out: list[str] = []
    in_fence = False

    for raw_line in text.splitlines(keepends=True):
        if _FENCE.match(raw_line):
            in_fence = not in_fence
            out.append(raw_line)
            continue

        if in_fence:
            out.append(raw_line)
            continue

        line = _MDX_COMMENT.sub("", raw_line)

        titled = _TAGGED_TITLE.match(line)
        if titled:
            out.append(f"### {titled.group(2).strip()}\n")
            continue

        line = _MD_IMAGE.sub(lambda m: m.group(1).strip(), line)
        line = _IMG_TAG.sub(_keep_alt, line)
        out.append(_ANY_TAG.sub("", line))

    cleaned = re.sub(r"\n{3,}", "\n\n", "".join(out))
    return cleaned.strip() + "\n"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_text(raw: str) -> str:
    """统一行尾与不可见字符，保证同一文档多次解析得到同一 raw_text（幂等前提）。"""
    text = raw.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    return text.replace("\x00", "")


class Parser(Protocol):
    def parse(
        self,
        path: Path,
        *,
        domain: Domain,
        doc_id: str | None = None,
        title: str | None = None,
        version: str | None = None,
        status: DocStatus = DocStatus.ACTIVE,
        superseded_by: str | None = None,
        source_url: str | None = None,
    ) -> ParsedDocument: ...


class MarkdownParser:
    """Markdown / 已转成 Markdown 的 PDF 产物。"""

    source_type = "markdown"

    def parse(
        self,
        path: Path,
        *,
        domain: Domain,
        doc_id: str | None = None,
        title: str | None = None,
        version: str | None = None,
        status: DocStatus = DocStatus.ACTIVE,
        superseded_by: str | None = None,
        source_url: str | None = None,
    ) -> ParsedDocument:
        raw = normalize_text(path.read_text(encoding="utf-8", errors="replace"))
        if not raw.strip():
            raise ValueError(f"{path}: 内容为空")

        meta, body = extract_frontmatter(raw)
        # 标题优先级：显式参数 > frontmatter title > 正文首个标题 > 文件名
        if title is None:
            title = meta.get("title") or _first_heading(body) or path.stem
        # description 是一句话摘要，对「这个文档讲什么」类问题很有检索价值；
        # 放进正文首段，比丢弃或当元数据更划算。
        description = meta.get("description", "").strip()
        if description:
            body = f"{description}\n\n{body}"

        raw = strip_markup(body)
        return ParsedDocument(
            doc_id=doc_id or slugify(path.stem),
            title=title,
            domain=domain,
            source_type=self.source_type,
            source_url=source_url,
            version=version or "1.0",
            status=status,
            superseded_by=superseded_by,
            content_hash=sha256_text(raw),
            raw_text=raw,
        )


class RfcTextParser:
    """IETF RFC 纯文本（https://www.rfc-editor.org/rfc/rfcXXXX.txt）。

    额外做两件事，直接影响检索质量：
    1. 去掉每页重复的页眉页脚与分页符（否则 BM25 里全是 "RFC 9293 [Page 12]" 噪声）；
    2. 解析 Obsoletes / Obsoleted by，为「版本冲突」陷阱提供结构化元数据（坑 #7）。
    """

    source_type = "rfc"

    def parse(
        self,
        path: Path,
        *,
        domain: Domain = Domain.NETWORK,
        doc_id: str | None = None,
        title: str | None = None,
        version: str | None = None,
        status: DocStatus = DocStatus.ACTIVE,
        superseded_by: str | None = None,
        source_url: str | None = None,
    ) -> ParsedDocument:
        original = normalize_text(path.read_text(encoding="utf-8", errors="replace"))
        if not original.strip():
            raise ValueError(f"{path}: 内容为空")

        # 元数据必须在清洗前解析：页眉行本身会被当作 furniture 删掉，
        # 而它恰好承载 RFC 编号与标题。
        headers = _parse_rfc_headers(original[:4000])
        raw_title = _rfc_title(original)
        raw = _clean_rfc(original)

        number = headers.get("Request for Comments") or _rfc_number_from_name(path)
        if number is None:
            raise ValueError(f"{path}: 无法识别 RFC 编号")

        if status is DocStatus.ACTIVE and headers.get("Obsoleted by"):
            # 被新 RFC 废弃：标记 deprecated 并指向替代者，供版本消歧使用
            newest = _first_rfc_number(headers["Obsoleted by"])
            if newest:
                status = DocStatus.DEPRECATED
                superseded_by = superseded_by or f"rfc-{newest}"

        return ParsedDocument(
            doc_id=doc_id or f"rfc-{number}",
            title=title or raw_title or f"RFC {number}",
            domain=domain,
            source_type=self.source_type,
            source_url=source_url or f"https://www.rfc-editor.org/rfc/rfc{number}.txt",
            version=version or f"RFC {number}",
            status=status,
            superseded_by=superseded_by,
            headers=headers,
            content_hash=sha256_text(raw),
            raw_text=raw,
        )


def extract_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """拆出 YAML frontmatter，返回 (元数据, 去掉 frontmatter 后的正文)。

    不引入 PyYAML：这些文件里的 frontmatter 只是简单 `key: value`，
    手写解析足够，且能容忍不合法的 YAML（不会因为一行格式错误就整篇失败）。
    """
    match = _FRONTMATTER.match(text)
    if not match:
        return {}, text

    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value:
            meta[key] = value
    return meta, text[match.end() :]


def _first_heading(raw: str) -> str | None:
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped in {"---", "..."}:
            continue
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip() or None
        if 3 <= len(stripped) <= 80 and not stripped.endswith((".", ":", ";")):
            return stripped
        return None
    return None


def _rfc_title(raw: str) -> str | None:
    """从 RFC 页眉行取标题：`RFC 793  Transmission Control Protocol  September 1981`。"""
    for line in raw.splitlines()[:12]:
        match = re.match(r"^RFC\s+\d+\s{2,}(?P<title>.+?)\s{2,}[A-Z][A-Za-z]*.*\d{4}\s*$", line)
        if match:
            return match.group("title").strip()
    return None


def _rfc_number_from_name(path: Path) -> str | None:
    match = _RFC_FILE.search(path.name)
    return match.group(1).lstrip("0") or "0" if match else None


def _first_rfc_number(value: str) -> str | None:
    match = re.search(r"\b(\d{3,5})\b", value)
    return match.group(1) if match else None


def _parse_rfc_headers(prelude: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    lines = [ln.strip() for ln in prelude.splitlines()]
    for idx, line in enumerate(lines):
        for key in _RFC_HEADER_KEYS:
            if not line.startswith(key):
                continue
            rest = line[len(key) :].lstrip(" :")
            if key == "Request for Comments":
                # 该行右侧可能还有作者/机构列，只取编号
                match = re.match(r"(\d{1,5})", rest)
                if match:
                    headers[key] = match.group(1)
                continue
            if rest:
                headers[key] = rest
            elif idx + 1 < len(lines) and lines[idx + 1] and ":" not in lines[idx + 1]:
                headers[key] = lines[idx + 1]
    # 形如 "Obsoletes: 793" 或 "Obsoleted by: 9293, 9000" 的续行拼接
    return headers


def _clean_rfc(text: str) -> str:
    """去分页符、页眉页脚、行尾多余空格。"""
    text = text.replace("\f", "\n")
    kept: list[str] = []
    for line in text.splitlines():
        if _RFC_PAGE_FURNITURE.match(line.strip()):
            continue
        kept.append(line.rstrip())
    cleaned = "\n".join(kept)
    return re.sub(r"\n{4,}", "\n\n\n", cleaned).strip() + "\n"


def get_parser(source_type: str) -> Parser:
    normalized = source_type.lower()
    if normalized in {"markdown", "md", "pdf_as_markdown"}:
        return MarkdownParser()
    if normalized in {"rfc", "rfc_text"}:
        return RfcTextParser()
    raise ValueError(
        f"不支持的 source_type={source_type!r}；PDF 请先用 MinerU 转成 Markdown 再入库"
    )
