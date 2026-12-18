"""解析器：去页眉页脚、版本元数据、幂等哈希。"""

from __future__ import annotations

import pytest

from domain_rag.core.types import DocStatus, Domain
from domain_rag.ingestion.parsers import (
    MarkdownParser,
    RfcTextParser,
    extract_frontmatter,
    get_parser,
    slugify,
    strip_markup,
)

RFC_SAMPLE = """RFC 793              Transmission Control Protocol              September 1981

Internet Engineering Task Force                                   J. Postel
Request for Comments: 793                                              ISI

1.  Introduction

   The Transmission Control Protocol (TCP) is intended for use as a highly
   reliable host-to-host protocol.

RFC 793              Transmission Control Protocol              September 1981
                                                                    [Page 12]

2.  Philosophy

   TCP must be able to recover from data that is damaged.
                                                                    [Page 21]
"""

RFC_OBSOLETED = """RFC 793              Transmission Control Protocol              September 1981

Obsoleted by: 9293

1.  Introduction

   Old text about TCP.
"""


def test_markdown_parser_basic(tmp_path) -> None:
    path = tmp_path / "langchain-rag.md"
    path.write_text("# LangChain RAG\n\n检索链路说明。\n", encoding="utf-8")

    doc = MarkdownParser().parse(path, domain=Domain.AI)

    assert doc.doc_id == "langchain-rag"
    assert doc.title == "LangChain RAG"
    assert doc.domain is Domain.AI
    assert doc.source_type == "markdown"
    assert len(doc.content_hash) == 64
    assert doc.char_count == len(doc.raw_text)


def test_markdown_parser_is_idempotent(tmp_path) -> None:
    path = tmp_path / "a.md"
    path.write_text("# 标题\n\n内容\r\n内容二\r\n", encoding="utf-8")
    first = MarkdownParser().parse(path, domain=Domain.SE)
    second = MarkdownParser().parse(path, domain=Domain.SE)
    assert first.content_hash == second.content_hash
    assert "\r" not in first.raw_text


def test_markdown_parser_rejects_empty(tmp_path) -> None:
    path = tmp_path / "empty.md"
    path.write_text("   \n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="内容为空"):
        MarkdownParser().parse(path, domain=Domain.AI)


def test_rfc_parser_strips_page_furniture(tmp_path) -> None:
    path = tmp_path / "rfc793.txt"
    path.write_text(RFC_SAMPLE, encoding="utf-8")

    doc = RfcTextParser().parse(path)

    assert doc.doc_id == "rfc-793"
    assert doc.version == "RFC 793"
    assert doc.domain is Domain.NETWORK
    assert "[Page 12]" not in doc.raw_text
    assert "[Page 21]" not in doc.raw_text
    assert "Transmission Control Protocol" in doc.raw_text  # 正文标题行保留
    assert doc.headers.get("Request for Comments") == "793"


def test_rfc_parser_marks_obsoleted_as_deprecated(tmp_path) -> None:
    path = tmp_path / "rfc793.txt"
    path.write_text(RFC_OBSOLETED, encoding="utf-8")

    doc = RfcTextParser().parse(path)

    assert doc.status is DocStatus.DEPRECATED
    assert doc.superseded_by == "rfc-9293"


def test_rfc_parser_unrecognized_number(tmp_path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("no rfc header here\n", encoding="utf-8")
    with pytest.raises(ValueError, match="无法识别 RFC 编号"):
        RfcTextParser().parse(path)


def test_get_parser_dispatch() -> None:
    assert isinstance(get_parser("markdown"), MarkdownParser)
    assert isinstance(get_parser("rfc"), RfcTextParser)
    with pytest.raises(ValueError, match="不支持的 source_type"):
        get_parser("pdf")


def test_slugify() -> None:
    assert slugify("LangChain RAG 指南 v0.3") == "langchain-rag-指南-v0-3"
    assert slugify("...") == "doc"

MARKUP_DOC = """---
title: Demo
---

<Card title="Quick Start" icon="rocket">
Build a knowledge pipeline.
</Card>

<Steps>

<Step title="Create pipeline">
Start from a template.
</Step>

</Steps>

```python
<div class="x">code keeps tags</div>
```

<Frame>
  ![](/images/a.png)
</Frame>

<img src="/images/b.png" alt="Agent preview image">
"""


def test_strip_markup_removes_component_tags() -> None:
    cleaned = strip_markup(MARKUP_DOC)
    assert "<Card" not in cleaned
    assert "</Steps>" not in cleaned
    assert "<Frame>" not in cleaned
    assert "Build a knowledge pipeline." in cleaned


def test_strip_markup_keeps_code_fence_content() -> None:
    cleaned = strip_markup(MARKUP_DOC)
    # 代码块里的标签是代码内容，必须原样保留
    assert '<div class="x">code keeps tags</div>' in cleaned


def test_strip_markup_converts_titled_containers_to_headings() -> None:
    cleaned = strip_markup(MARKUP_DOC)
    assert "### Quick Start" in cleaned
    assert "### Create pipeline" in cleaned


def test_strip_markup_drops_image_paths_but_keeps_alt() -> None:
    cleaned = strip_markup(MARKUP_DOC)
    assert "/images/a.png" not in cleaned
    assert "/images/b.png" not in cleaned
    assert "Agent preview image" in cleaned


def test_strip_markup_is_idempotent() -> None:
    once = strip_markup(MARKUP_DOC)
    assert strip_markup(once) == once


def test_markdown_parser_strips_markup_before_hashing(tmp_path) -> None:
    path = tmp_path / "doc.mdx"
    path.write_text(MARKUP_DOC, encoding="utf-8")
    doc = MarkdownParser().parse(path, domain=Domain.AI)
    assert "<Card" not in doc.raw_text
    assert "Build a knowledge pipeline." in doc.raw_text


FRONTMATTER_DOC = """---
title: Build a Custom Knowledge Base
sidebarTitle: Overview
description: Orchestrate and monitor AI applications in your workspace
---

To build a custom knowledge base, you design a knowledge pipeline.
"""


def test_frontmatter_title_takes_precedence() -> None:
    meta, body = extract_frontmatter(FRONTMATTER_DOC)
    assert meta["title"] == "Build a Custom Knowledge Base"
    assert body.startswith("To build a custom knowledge base")


def test_markdown_parser_reads_frontmatter_title(tmp_path) -> None:
    path = tmp_path / "readme.mdx"
    path.write_text(FRONTMATTER_DOC, encoding="utf-8")
    doc = MarkdownParser().parse(path, domain=Domain.AI)
    # 曾经 43.5% 的文档标题是字面量 "---"，就因为 frontmatter 分隔线被当成首行标题
    assert doc.title == "Build a Custom Knowledge Base"
    assert not doc.raw_text.startswith("---")
    assert "title:" not in doc.raw_text


def test_frontmatter_description_kept_as_first_paragraph(tmp_path) -> None:
    path = tmp_path / "readme.mdx"
    path.write_text(FRONTMATTER_DOC, encoding="utf-8")
    doc = MarkdownParser().parse(path, domain=Domain.AI)
    assert doc.raw_text.startswith("Orchestrate and monitor AI applications")


def test_dashes_are_never_a_title(tmp_path) -> None:
    path = tmp_path / "odd.md"
    path.write_text("---\n\n# Real Title\n\nBody text here.\n", encoding="utf-8")
    doc = MarkdownParser().parse(path, domain=Domain.SE)
    assert doc.title == "Real Title"
