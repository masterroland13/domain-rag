"""验证「采用建议」这条真实路径：建议句坐标必须能原样存成 Gold 证据。"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000"


def call(method: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        BASE + path, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return {"error": exc.code, "detail": exc.read().decode()[:300]}


CASES = ["Q-HOM-PIPELINE-ai", "Q-MH-TCP-HANDSHAKE", "Q-VER-rfc793"]
saved: list[str] = []

for qid in CASES:
    item = call("GET", f"/api/label/item/{qid}")
    sugs = item.get("suggestions") or []
    need = item.get("expected_evidence_count", 1)
    print(f"\n{qid}: {len(sugs)} 条建议, 需要 {need} 条")
    if not sugs:
        print("  没有建议，跳过")
        continue

    chosen = sugs[:need]
    payload = {
        "qid": qid,
        "answerable": True,
        "evidences": [
            {"doc_id": s["doc_id"], "quote": s["quote"], "start": s["span_start"], "end": s["span_end"]}
            for s in chosen
        ],
        "answer": "",
        "domain": "",
        "phrases": "",
        "question_en": item.get("question_en", ""),
    }
    result = call("POST", "/api/label/save", payload)
    print(f"  保存 -> {result}")
    if not result.get("ok"):
        continue
    saved.append(qid)

    # 逐字复核：存储的坐标处原文必须等于引文
    back = call("GET", f"/api/label/item/{qid}")
    for ev in back["evidences"]:
        raw = call("GET", f"/api/label/doc/{ev['doc_id']}")["raw_text"]
        ok = raw[ev["span_start"] : ev["span_end"]] == ev["quote"]
        print(f"  {ev['doc_id']}[{ev['span_start']}:{ev['span_end']}] 一致={ok}")
        assert ok, "建议坐标存进去后被改动，说明定位逻辑不一致"

print("\n=== 撤回测试条目 ===")
for qid in saved:
    print(f"  {qid}: {call('DELETE', f'/api/label/item/{qid}')}")
print("\n建议路径 OK")
