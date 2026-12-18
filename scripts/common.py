"""采集脚本共用工具：带重试的下载、原子写入、清单管理。

为什么不用 requests：项目已经依赖 httpx，避免再加一个 HTTP 栈；
为什么写临时文件再 rename：中断时不会留下半截文件被后续流程误当成有效语料。
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx

RAW_ROOT = Path(__file__).resolve().parents[1] / "data" / "raw"
EVAL_ROOT = Path(__file__).resolve().parents[1] / "data" / "eval"

DEFAULT_UA = "domain-rag-corpus-bot/0.1 (+local research project)"


class FetchError(RuntimeError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_bytes(
    url: str,
    *,
    timeout: float = 45.0,
    attempts: int = 3,
    backoff: float = 1.5,
    client: httpx.Client | None = None,
) -> bytes:
    owned = client is None
    http = client or httpx.Client(
        timeout=timeout, follow_redirects=True, headers={"User-Agent": DEFAULT_UA}
    )
    last: Exception | None = None
    try:
        for attempt in range(attempts):
            try:
                resp = http.get(url)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last = exc
            else:
                if resp.status_code == 200:
                    return resp.content
                if resp.status_code in (429, 500, 502, 503, 504):
                    last = FetchError(f"HTTP {resp.status_code}: {url}")
                else:
                    raise FetchError(f"HTTP {resp.status_code}: {url}")
            time.sleep(backoff ** attempt)
    finally:
        if owned:
            http.close()
    raise FetchError(f"重试 {attempts} 次仍失败：{url}（{last}）")


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def save_if_new(path: Path, data: bytes, *, force: bool = False) -> tuple[str, bool]:
    """返回 (status, changed)。status ∈ written / cached / empty。"""
    if not data.strip():
        return "empty", False
    if path.exists() and not force and path.stat().st_size > 0:
        return "cached", False
    write_atomic(path, data)
    return "written", True


def read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def human_size(n: int) -> str:
    value = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f}{unit}"
        value /= 1024
    return f"{value:.1f}GB"
