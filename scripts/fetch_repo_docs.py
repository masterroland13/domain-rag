"""从 GitHub 仓库 tarball 批量抽取 markdown 文档（真正的「按篇」语料）。

为什么走 codeload 而不是逐页下载或 API：
- api.github.com 在本机网络被限流（403），且未认证只有 60 次/小时；
- codeload 一次请求拿到整包，只解压 *.md / *.mdx，一次可产出上百篇真实文档；
- 每篇都是独立文件，篇数、字数、chunk 数全部真实可核，不做任何拼凑。

用法：
    uv run python scripts/fetch_repo_docs.py --repo fastapi/fastapi --prefix docs/en/docs --domain ai
    uv run python scripts/fetch_repo_docs.py --preset ai      # 按预设批量跑
"""

from __future__ import annotations

import io
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW_ROOT, human_size, write_json  # noqa: E402

INDEX_PATH = RAW_ROOT / "_repo_docs_index.json"
BRANCHES = ("main", "master")
DOC_SUFFIXES = (".md", ".mdx")
MIN_BYTES = 600  # 低于此值多为导航/占位页，进库只会制造噪声
MAX_BYTES = 400_000  # 超大单页（自动生成的全量 API 参考）会挤爆图文预算


@dataclass(frozen=True)
class Preset:
    repo: str
    prefix: str
    domain: str
    slug: str


PRESETS: tuple[Preset, ...] = (
    Preset("fastapi/fastapi", "docs/en/docs/", "ai", "fastapi-docs"),
    Preset("langgenius/dify-docs", "en/", "ai", "dify-docs"),
    Preset("HKUDS/LightRAG", "docs/", "ai", "lightrag-docs"),
    Preset("microsoft/autogen", "docs/", "ai", "autogen-docs"),
    Preset("karanpratapsingh/system-design", "", "se", "system-design-notes"),
    Preset("goldbergyoni/nodebestpractices", "sections/", "se", "node-sections"),
    Preset("Sairyss/domain-driven-hexagon", "", "se", "ddd-hexagon-notes"),
    Preset("google/eng-practices", "review/", "se", "eng-practices-docs"),
)

# 同一份文档的多语言翻译不能算多篇：只保留英文原文与中文译本。
LANG_TOKENS = {
    "basque",
    "brazilian",
    "brazilian-portuguese",
    "french",
    "japanese",
    "korean",
    "polish",
    "russian",
    "spanish",
    "italian",
    "german",
    "portuguese",
    "dutch",
    "turkish",
    "ukrainian",
    "vietnamese",
    "thai",
    "arabic",
    "hebrew",
    "hindi",
    "indonesian",
    "chinese-simplified",
    "chinese-traditional",
}
KEEP_LANG = {"chinese"}


def _is_wanted_language(name: str) -> bool:
    """`x.brazilian-portuguese.md` 这种翻译副本一律丢弃。"""
    stem_parts = Path(name).name.split(".")
    for part in stem_parts:
        if part in LANG_TOKENS:
            return False
    return True


def _download_tarball(repo: str, *, max_mb: int = 200) -> tuple[bytes, str] | None:
    for branch in BRANCHES:
        url = f"https://codeload.github.com/{repo}/tar.gz/refs/heads/{branch}"
        try:
            with httpx.Client(
                timeout=180.0,
                follow_redirects=True,
                headers={"User-Agent": "domain-rag-corpus-bot/0.1"},
            ) as client:
                with client.stream("GET", url) as resp:
                    if resp.status_code != 200:
                        continue
                    chunks: list[bytes] = []
                    total = 0
                    for chunk in resp.iter_bytes(1 << 16):
                        total += len(chunk)
                        if total > max_mb * 1024 * 1024:
                            return None
                        chunks.append(chunk)
                    return b"".join(chunks), branch
        except Exception:
            continue
    return None


def _extract(
    blob: bytes,
    *,
    prefix: str,
    out_root: Path,
    domain: str,
    slug: str,
    min_bytes: int = MIN_BYTES,
    max_bytes: int = MAX_BYTES,
) -> tuple[int, int, list[str]]:
    """解压 markdown。返回 (写入篇数, 总字节, 跳过说明列表)。"""
    written = 0
    total = 0
    notes: list[str] = []
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            name = member.name
            if not name.endswith(DOC_SUFFIXES):
                continue
            # tar 包第一层是 "{repo}-{branch}/"，剥掉它再匹配前缀
            parts = name.split("/", 1)
            if len(parts) != 2:
                continue
            rel = parts[1]
            if ".." in Path(rel).parts or rel.startswith("/"):
                notes.append(f"跳过可疑路径 {rel}")
                continue
            if prefix and not rel.startswith(prefix):
                continue
            if not _is_wanted_language(rel):
                continue
            if member.size < min_bytes:
                continue
            if member.size > max_bytes:
                notes.append(f"跳过超大文件 {rel} ({human_size(member.size)})")
                continue
            handle = tar.extractfile(member)
            if handle is None:
                continue
            data = handle.read()
            target = out_root / domain / "docs" / slug / rel
            if target.exists() and target.stat().st_size == member.size:
                written += 1
                total += member.size
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(delete=False, dir=target.parent, suffix=".part") as fh:
                fh.write(data)
                tmp = Path(fh.name)
            tmp.replace(target)
            written += 1
            total += len(data)
    return written, total, notes


cli = typer.Typer(add_completion=False, help="从仓库 tarball 抽取 markdown 文档")


@cli.command()
def main(
    repo: str = typer.Option("", help="owner/name，如 fastapi/fastapi"),
    prefix: str = typer.Option("", help="只抽这个目录前缀，如 docs/en/docs/"),
    domain: str = typer.Option("ai", help="ai | network | se"),
    slug: str = typer.Option("", help="落盘子目录名，默认取仓库名"),
    preset: str = typer.Option("", "--preset", help="按预设批量跑：all | ai | se"),
    delay: float = typer.Option(0.5, help="仓库之间的间隔秒数"),
) -> None:
    if preset:
        targets = [
            p for p in PRESETS if preset == "all" or p.domain == preset
        ]
    elif repo:
        targets = [Preset(repo, prefix, domain, slug or repo.split("/")[-1])]
    else:
        typer.echo("请给 --repo 或 --preset")
        raise typer.Exit(code=1)

    if not targets:
        typer.echo("预设里没有匹配项")
        raise typer.Exit(code=1)

    index = {}
    grand_docs = 0
    grand_bytes = 0

    for n, item in enumerate(targets, 1):
        typer.echo(f"[{n}/{len(targets)}] {item.repo}  prefix={item.prefix or '(全仓库)'}")
        blob = _download_tarball(item.repo)
        if blob is None:
            typer.echo("    下载失败或超出体积上限，跳过")
            index[f"{item.slug}"] = {"repo": item.repo, "status": "failed"}
            continue
        data, branch = blob
        written, total, notes = _extract(
            data,
            prefix=item.prefix,
            out_root=RAW_ROOT,
            domain=item.domain,
            slug=item.slug,
        )
        grand_docs += written
        grand_bytes += total
        typer.echo(
            f"    分支 {branch} · 包 {human_size(len(data))} · 抽取 {written} 篇 / {human_size(total)}"
        )
        for note in notes[:3]:
            typer.echo(f"    {note}")
        index[item.slug] = {
            "repo": item.repo,
            "prefix": item.prefix,
            "domain": item.domain,
            "branch": branch,
            "tarball_bytes": len(data),
            "docs": written,
            "bytes": total,
            "status": "ok",
        }
        if delay > 0:
            time.sleep(delay)

    existing = {}
    if INDEX_PATH.exists():
        import json

        try:
            existing = json.loads(INDEX_PATH.read_text(encoding="utf-8")).get("items", {})
        except Exception:
            existing = {}
    existing.update(index)
    write_json(
        INDEX_PATH,
        {"source": "codeload.github.com", "count": len(existing), "items": existing},
    )
    typer.echo(f"\n合计：本次抽取 {grand_docs} 篇 / {human_size(grand_bytes)}")
    typer.echo(f"索引：{INDEX_PATH}")


if __name__ == "__main__":
    cli()
