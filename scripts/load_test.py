"""并发压测：模拟 50 并发用户打 `/api/v1/query`，记录 p50/p95/p99 与错误率。

默认跑 E0 baseline 的 offline 模式（不调生成模型，只走真实的检索链路），
避免压测把生成费用打上去了；也可以 `--config e3_rerank` 压完整检索+重排链路。

用法：
    uv run python scripts/load_test.py --concurrency 50 --requests 100
    uv run python scripts/load_test.py --config e3_rerank --offline false
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import httpx
import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_ROOT  # noqa: E402

from domain_rag.eval.labeling import load_eval_set  # noqa: E402

BASE_URL = "http://127.0.0.1:8000"


async def run_load(
    *,
    config: str,
    offline: bool,
    concurrency: int,
    requests: int,
    timeout_s: float,
) -> dict:
    rows = load_eval_set()
    questions = [
        r.get("question_en") or r.get("question") for r in rows if r.get("question_en")
    ][:40]
    if not questions:
        raise SystemExit("评测集为空，无法构造请求")

    latencies: list[float] = []
    errors: list[str] = []
    done = 0
    sem = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(timeout=timeout_s) as client:
        async def one(i: int) -> None:
            nonlocal done
            question = questions[i % len(questions)]
            payload = {"question": question, "config_name": config, "offline": offline}
            async with sem:
                t = time.perf_counter()
                try:
                    resp = await client.post(f"{BASE_URL}/api/v1/query", json=payload)
                    elapsed = time.perf_counter() - t
                    if resp.status_code != 200:
                        errors.append(f"HTTP {resp.status_code}: {resp.text[:120]}")
                    else:
                        body = resp.json()
                        if body.get("status") == "DEGRADED_ERROR":
                            errors.append(f"DEGRADED_ERROR: {body.get('error', '')[:80]}")
                        latencies.append(elapsed)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{type(exc).__name__}: {exc}")
                done += 1
                if done % 10 == 0:
                    print(f"  … {done}/{requests}", flush=True)

        started = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(requests)))
        wall = time.perf_counter() - started

    def pct(values: list[float], p: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        idx = min(len(ordered) - 1, int(round((len(ordered) - 1) * p)))
        return round(ordered[idx], 3)

    total = requests
    summary = {
        "target": BASE_URL,
        "config": config,
        "offline": offline,
        "concurrency": concurrency,
        "requests": total,
        "completed": len(latencies),
        "errors": len(errors),
        "error_rate": round(len(errors) / max(total, 1), 4),
        "wall_seconds": round(wall, 2),
        "rps": round(total / wall, 2) if wall > 0 else 0,
        "latency_s": {
            "mean": round(statistics.mean(latencies), 3) if latencies else 0,
            "p50": pct(latencies, 0.50),
            "p95": pct(latencies, 0.95),
            "p99": pct(latencies, 0.99),
            "max": round(max(latencies), 3) if latencies else 0,
        },
        "error_samples": errors[:5],
    }
    return summary


def main(
    config: str = typer.Option("e0_baseline", help="实验配置名"),
    offline: bool = typer.Option(True, "--offline/--no-offline", help="offline 模式不调生成模型"),
    concurrency: int = typer.Option(50, help="并发数"),
    requests: int = typer.Option(100, help="总请求数"),
    timeout_s: float = typer.Option(120.0, help="单请求超时（秒）"),
) -> None:
    print(
        f"压测 {BASE_URL} config={config} offline={offline} "
        f"并发={concurrency} 请求={requests}"
    )
    summary = asyncio.run(
        run_load(
            config=config,
            offline=offline,
            concurrency=concurrency,
            requests=requests,
            timeout_s=timeout_s,
        )
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    out = EVAL_ROOT / "reports" / "load_test.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果：{out}")
    if summary["error_rate"] > 0.05:
        raise SystemExit(1)


if __name__ == "__main__":
    typer.run(main)
