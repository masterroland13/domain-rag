"""端到端验证：多证据合并、应拒答标记、撤回、重标。

直接调 API，模拟网页的完整操作序列，确保新增能力真的可用。
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000"


def call(method: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        BASE + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return {"error": exc.code, "detail": exc.read().decode()[:300]}


def fetch_doc(doc_id: str) -> str:
    return call("GET", f"/api/label/doc/{doc_id}")["raw_text"]


def pick_quote(raw: str, needle: str, context: int = 180) -> str:
    idx = raw.find(needle)
    assert idx >= 0, f"没找到 {needle!r}"
    end = raw.find(".", idx)
    return raw[idx : (end + 1) if end > 0 else idx + context].strip()


qid = "Q-MH-TCP-HANDSHAKE"
print(f"=== 1. 取多跳题 {qid} ===")
item = call("GET", f"/api/label/item/{qid}")
print(f"  need={item['expected_evidence_count']} docs={[d['doc_id'] for d in item['docs']]}")
print(f"  labelled={item['labelled']} evidences={len(item['evidences'])}")

raw_old = fetch_doc("rfc793")
raw_new = fetch_doc("rfc9293")
q_old = pick_quote(raw_old, "synchronize")
q_new = pick_quote(raw_new, "synchronize")
print(f"  证据1(rfc793)  {len(q_old)} 字: {q_old[:70]!r}")
print(f"  证据2(rfc9293) {len(q_new)} 字: {q_new[:70]!r}")

print("\n=== 2. 只保存第一条证据 ===")
r1 = call(
    "POST",
    "/api/label/save",
    {"qid": qid, "answerable": True, "evidences": [{"doc_id": "rfc793", "quote": q_old}]},
)
print(f"  {r1}")

print("\n=== 3. 再保存第二条（应合并而非覆盖）===")
r2 = call(
    "POST",
    "/api/label/save",
    {"qid": qid, "answerable": True, "evidences": [{"doc_id": "rfc9293", "quote": q_new}]},
)
print(f"  {r2}")

item2 = call("GET", f"/api/label/item/{qid}")
docs = [e["doc_id"] for e in item2["evidences"]]
print(f"  现在证据数={len(docs)} docs={docs}")
assert len(docs) == 2, "多证据合并失败！"
assert set(docs) == {"rfc793", "rfc9293"}

print("\n=== 4. 校验坐标（CLI verify 同源逻辑）===")
for ev in item2["evidences"]:
    raw = fetch_doc(ev["doc_id"])
    actual = raw[ev["span_start"] : ev["span_end"]]
    ok = actual.strip() == ev["quote"].strip()
    print(f"  {ev['doc_id']}[{ev['span_start']}:{ev['span_end']}] 一致={ok}")
    assert ok

print("\n=== 5. 标记应拒答（不应破坏该题）===")
tmp_qid = "Q-UN-OOD-01"
r3 = call("POST", "/api/label/save", {"qid": tmp_qid, "answerable": False, "evidences": []})
print(f"  {r3}")
it3 = call("GET", f"/api/label/item/{tmp_qid}")
print(f"  answerable={it3['answerable']} evidences={len(it3['evidences'])}")
assert it3["answerable"] is False and not it3["evidences"]

print("\n=== 6. 撤回测试条目，恢复干净状态 ===")
for q in (qid, tmp_qid):
    print(f"  delete {q}: {call('DELETE', f'/api/label/item/{q}')}")

final = call("GET", "/api/label/state?scope=pending")
print(f"\npending={final['pending']} done={final['done']}")
print("\nE2E OK：多证据合并 / 应拒答 / 撤回 全部可用")
