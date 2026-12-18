"""采集官方技术文档（GitHub raw markdown），作为 ai / se / network 领域的辅语料。

为什么不爬官网 HTML：
1. HTML 需要额外的正文抽取，噪声（导航、广告、脚本）会污染 BM25 与向量；
2. 官方仓库的 Markdown 就是文档源头，语义密度最高；
3. raw 直链稳定、可复现，且天然满足"公开可引用"。

分支名不可假定：脚本对每篇文章依次尝试 main / master，命中即停。
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    RAW_ROOT,
    fetch_bytes,
    human_size,
    save_if_new,
    sha256_bytes,
    write_json,
)


@dataclass(frozen=True)
class DocItem:
    domain: str  # ai | network | se
    repo: str  # owner/name
    path: str  # 仓库内路径
    slug: str  # 落盘文件名
    title: str


SOURCES: tuple[DocItem, ...] = (
    # ------------------------- AI / Agent / RAG -------------------------
    DocItem("ai", "langchain-ai/langchain", "README.md", "langchain", "LangChain"),
    DocItem("ai", "langchain-ai/langgraph", "README.md", "langgraph", "LangGraph"),
    DocItem("ai", "run-llama/llama_index", "README.md", "llama-index", "LlamaIndex"),
    DocItem("ai", "fastapi/fastapi", "README.md", "fastapi", "FastAPI"),
    DocItem("ai", "vllm-project/vllm", "README.md", "vllm", "vLLM"),
    DocItem("ai", "infiniflow/ragflow", "README.md", "ragflow", "RAGFlow"),
    DocItem("ai", "HKUDS/LightRAG", "README.md", "lightrag", "LightRAG"),
    DocItem("ai", "microsoft/graphrag", "README.md", "graphrag", "GraphRAG"),
    DocItem("ai", "SciPhi-AI/R2R", "py/README.md", "r2r", "R2R"),
    DocItem("ai", "langgenius/dify", "README.md", "dify", "Dify"),
    DocItem("ai", "pgvector/pgvector", "README.md", "pgvector", "pgvector"),
    DocItem("ai", "opendatalab/MinerU", "README.md", "mineru", "MinerU"),
    DocItem("ai", "docling-project/docling", "README.md", "docling", "Docling"),
    DocItem("ai", "Tencent/WeKnora", "README.md", "weknora", "WeKnora"),
    DocItem("ai", "VectifyAI/PageIndex", "README.md", "pageindex", "PageIndex"),
    DocItem("ai", "Marker-Inc-Korea/AutoRAG", "README.md", "autorag", "AutoRAG"),
    DocItem("ai", "promptfoo/promptfoo", "README.md", "promptfoo", "promptfoo"),
    DocItem("ai", "explodinggradients/ragas", "README.md", "ragas", "RAGAS"),
    DocItem("ai", "deepset-ai/haystack", "README.md", "haystack", "Haystack"),
    DocItem("ai", "stanfordnlp/dspy", "README.md", "dspy", "DSPy"),
    DocItem("ai", "huggingface/transformers", "README.md", "transformers", "Transformers"),
    DocItem("ai", "ollama/ollama", "README.md", "ollama", "Ollama"),
    DocItem("ai", "BerriAI/litellm", "README.md", "litellm", "LiteLLM"),
    DocItem("ai", "openai/openai-python", "README.md", "openai-python", "OpenAI Python SDK"),
    DocItem("ai", "modelcontextprotocol/python-sdk", "README.md", "mcp-python-sdk", "MCP Python SDK"),
    DocItem("ai", "chroma-core/chroma", "README.md", "chroma", "Chroma"),
    DocItem("ai", "qdrant/qdrant", "README.md", "qdrant", "Qdrant"),
    DocItem("ai", "milvus-io/milvus", "README.md", "milvus", "Milvus"),
    DocItem("ai", "crewAIInc/crewAI", "README.md", "crewai", "CrewAI"),
    DocItem("ai", "microsoft/autogen", "README.md", "autogen", "AutoGen"),
    DocItem("ai", "geekan/MetaGPT", "README.md", "metagpt", "MetaGPT"),
    DocItem("ai", "assafelovic/gpt-researcher", "README.md", "gpt-researcher", "GPT Researcher"),
    DocItem("ai", "dair-ai/Prompt-Engineering-Guide", "README.md", "prompt-guide", "Prompt Engineering Guide"),
    DocItem("ai", "e2b-dev/awesome-ai-agents", "README.md", "awesome-ai-agents", "Awesome AI Agents"),
    # ------------------------- 软件工程 / 架构 -------------------------
    DocItem("se", "donnemartin/system-design-primer", "README.md", "sdp", "System Design Primer"),
    DocItem("se", "karanpratapsingh/system-design", "README.md", "system-design", "System Design"),
    DocItem("se", "goldbergyoni/nodebestpractices", "README.md", "node-best-practices", "Node.js Best Practices"),
    DocItem("se", "kamranahmedse/design-patterns-for-humans", "README.md", "design-patterns", "Design Patterns for Humans"),
    DocItem("se", "faif/python-patterns", "README.md", "python-patterns", "Python Patterns"),
    DocItem("se", "mtdvio/every-programmer-should-know", "README.md", "every-programmer", "Every Programmer Should Know"),
    DocItem("se", "elsewhencode/project-guidelines", "README.md", "project-guidelines", "Project Guidelines"),
    DocItem("se", "charlax/professional-programming", "README.md", "professional-programming", "Professional Programming"),
    DocItem("se", "google/eng-practices", "README.md", "eng-practices", "Google Engineering Practices"),
    DocItem("se", "microsoft/api-guidelines", "README.md", "api-guidelines", "Microsoft API Guidelines"),
    DocItem("se", "Sairyss/domain-driven-hexagon", "README.md", "ddd-hexagon", "Domain-Driven Hexagon"),
    DocItem("se", "mehdihadeli/awesome-software-architecture", "README.md", "awesome-architecture", "Awesome Software Architecture"),
    DocItem("se", "bregman-arie/devops-exercises", "README.md", "devops-exercises", "DevOps Exercises"),
    DocItem("se", "jwasham/coding-interview-university", "README.md", "ciu", "Coding Interview University"),
    # ------------------------- 网络 / 运维（非 RFC 部分）-------------------------
    DocItem("network", "trimstray/the-book-of-secret-knowledge", "README.md", "secret-knowledge", "The Book of Secret Knowledge"),
    DocItem("network", "practical-tutorials/project-based-learning", "README.md", "pbl", "Project Based Learning"),
)

BRANCHES = ("main", "master")
OUT_ROOT = RAW_ROOT
INDEX_PATH = RAW_ROOT / "_docs_index.json"


def _raw_url(repo: str, branch: str, path: str) -> str:
    return f"https://raw.githubusercontent.com/{repo}/{branch}/{path}"


cli = typer.Typer(add_completion=False, help="采集官方技术文档 markdown")


@cli.command()
def main(
    domain: str = typer.Option("", help="只采某个领域：ai | se | network"),
    force: bool = typer.Option(False, "--force", help="已存在也重新下载"),
    delay: float = typer.Option(0.3, help="请求间隔秒数"),
) -> None:
    items = [s for s in SOURCES if not domain or s.domain == domain]
    if not items:
        typer.echo("没有匹配的文档源")
        raise typer.Exit(code=1)

    stats = {"written": 0, "cached": 0, "empty": 0, "failed": 0}
    total_bytes = 0
    entries: dict[str, dict] = {}

    with httpx.Client(
        timeout=45.0, follow_redirects=True, headers={"User-Agent": "domain-rag-corpus-bot/0.1"}
    ) as client:
        for n, item in enumerate(items, 1):
            out_path = OUT_ROOT / item.domain / "docs" / f"{item.slug}.md"
            data: bytes | None = None
            used_branch = ""
            for branch in BRANCHES:
                try:
                    data = fetch_bytes(_raw_url(item.repo, branch, item.path), client=client)
                except Exception:
                    continue
                used_branch = branch
                break

            if data is None:
                stats["failed"] += 1
                typer.echo(f"[{n:>2}/{len(items)}] FAIL {item.slug:<24} {item.repo}")
                entries[item.slug] = {
                    "domain": item.domain,
                    "repo": item.repo,
                    "path": item.path,
                    "status": "failed",
                }
                continue

            status, changed = save_if_new(out_path, data, force=force)
            stats[status] += 1
            total_bytes += len(data)
            entries[item.slug] = {
                "domain": item.domain,
                "repo": item.repo,
                "path": item.path,
                "branch": used_branch,
                "status": status,
                "bytes": len(data),
                "sha256": sha256_bytes(data),
                "file": str(out_path.relative_to(OUT_ROOT.parents[1])),
            }
            flag = "OK  " if changed else "SKIP"
            typer.echo(
                f"[{n:>2}/{len(items)}] {flag} {item.slug:<24} {item.domain:<8} "
                f"{human_size(len(data)):>8}  {item.title}"
            )
            if delay > 0:
                time.sleep(delay)

    write_json(
        INDEX_PATH,
        {"source": "raw.githubusercontent.com", "count": len(entries), "stats": stats, "items": entries},
    )
    typer.echo(
        f"\n完成：写入 {stats['written']} / 跳过 {stats['cached']} / "
        f"失败 {stats['failed']} / 共 {human_size(total_bytes)}"
    )
    typer.echo(f"索引：{INDEX_PATH}")


if __name__ == "__main__":
    cli()
