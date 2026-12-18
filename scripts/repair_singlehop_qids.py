"""修复单跳候选里重复的 qid。

背景：qid 原本只用问题前 4 个词生成（`Q-SH-WhatIsTheDefault`），
`What is the default ...` 这类题有十几条，qid 全撞在一起，
upsert 时后写的覆盖先写的——实测标了 70 条只存下 61 条。

修法：保留第一次出现的 qid，后续重复项追加 `-2`、`-3`……
已标注的 61 条 qid 仍指向「第一次出现」那条，不会错位。
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_ROOT  # noqa: E402

CANDIDATES = EVAL_ROOT / "eval_candidates.jsonl"


def main() -> None:
    rows = [
        json.loads(line)
        for line in CANDIDATES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seen: Counter[str] = Counter()
    renamed = 0
    for row in rows:
        if row["category"] != "single_hop":
            continue
        qid = row["qid"]
        seen[qid] += 1
        if seen[qid] > 1:
            new_qid = f"{qid}-{seen[qid]}"
            print(f"  重命名 {qid} → {new_qid}")
            row["qid"] = new_qid
            renamed += 1

    tmp = CANDIDATES.with_suffix(".part")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(CANDIDATES)

    sh = [r for r in rows if r["category"] == "single_hop"]
    print(f"\n单跳候选 {len(sh)} 条，重命名 {renamed} 条，唯一 qid {len({r['qid'] for r in sh})} 个")


if __name__ == "__main__":
    main()
