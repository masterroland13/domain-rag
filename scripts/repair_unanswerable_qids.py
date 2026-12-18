"""修复应拒答候选里重复的 qid，并清掉受影响的人工标注。

背景：旧生成逻辑用 `_token_key(tag)` 拼 qid，而 tag 是中文，
`_token_key` 只保留 ASCII，导致所有中文 tag 被压成空串：
  「假前提-RFC」→ "Q-UN-FP-"
  「假前提-机制」→ "Q-UN-FP-"   ← 与上一条冲突
于是 29 条候选只剩 18 个唯一 qid，upsert 时静默互相覆盖。

修法：按「出现顺序」重编号（OOD 已唯一，只处理 FP/MP），
并把 eval_set 里这批应拒答清空后重标——它们没有证据，重标零成本。
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_ROOT  # noqa: E402

CANDIDATES = EVAL_ROOT / "eval_candidates.jsonl"
EVAL_SET = EVAL_ROOT / "eval_set.jsonl"


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".part")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main() -> None:
    rows = read(CANDIDATES)
    counters = {"Q-UN-FP": 0, "Q-UN-MP": 0}
    renamed = 0

    for row in rows:
        if row["category"] != "unanswerable":
            continue
        qid = row["qid"]
        for prefix in ("Q-UN-FP", "Q-UN-MP"):
            if qid == prefix or qid.startswith(prefix + "-"):
                counters[prefix] += 1
                new_qid = f"{prefix}-{counters[prefix]:02d}"
                if new_qid != qid:
                    renamed += 1
                row["qid"] = new_qid
                break

    un = [r for r in rows if r["category"] == "unanswerable"]
    print(f"应拒答候选 {len(un)} 条，重命名 {renamed} 条，唯一 qid {len({r['qid'] for r in un})} 个")
    dup = [q for q, n in Counter(r["qid"] for r in un).items() if n > 1]
    if dup:
        raise SystemExit(f"仍有重复：{dup}")
    write(CANDIDATES, rows)

    labelled = read(EVAL_SET)
    kept = [r for r in labelled if r["category"] != "unanswerable"]
    removed = len(labelled) - len(kept)
    write(EVAL_SET, kept)
    print(f"eval_set：清除 {removed} 条旧应拒答，保留 {len(kept)} 条")


if __name__ == "__main__":
    main()
