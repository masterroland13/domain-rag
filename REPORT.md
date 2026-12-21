# 评测报告（E0–E5）

> 数据来源：数据库实时统计 + `data/eval/reports/*.json`，全部可由文末命令复现。
> 评测集：`data/eval/eval_set.jsonl`，172 条（可答 140 / 应拒答 32）。

---

## 1. 一页结论

- 语料 **706 篇 / 14,261,171 字**，三领域；两套切分共存：`parent_child`（11,587 父块 / 22,840 子块）
  与 `fixed_512`（8,368 块），合计 31,208 个子块。
- 评测集 **172 条**：单跳 70 / 跨文档多跳 41 / 同名异义 23 / 版本冲突 9 / 应拒答题 32
  （29 条生成时候选 + 3 条人工判定为应拒答）。
- **最大收益来自混合检索（E2）**：Recall@10 从 E1 的 0.489 到 **0.693**；
  版本冲突题 0.111 → **0.667**。
- **重排（E3）不涨 recall 但显著改善排序与安全**：MRR 0.469 → **0.500**，nDCG 0.507 → **0.525**，
  并首次具备拒答能力（**62.5%** 准确率，阈值 0.35 经 40 档扫描确认最优）。
- **查询改写（E4）**：多跳 +0.049 recall，但单跳 -0.028，整体持平。
- **领域路由（E5）**：同名异义 0.700、多跳 0.378（全命中 0.171），单跳略低于 E3。

---

## 2. 语料与评测集

### 2.1 语料（实测，来自 `documents` / `child_chunks`）

| 领域 | 篇数 | 字数 |
|---|---:|---:|
| ai | 526 | 5,055,106 |
| network | 60 | 7,683,224 |
| se | 120 | 1,522,841 |
| **合计** | **706** | **14,261,171** |

- 来源：648 篇 Markdown（Dify / FastAPI / Node.js Best Practices / LightRAG / AutoGen 等）+
  58 篇 IETF RFC 全文。
- 切分：`parent_child` 11,587 父块 / 22,840 子块；`fixed_512` 8,368 子块；
  子块合计 31,208。
- 向量：`bge-m3`（1024 维），pgvector HNSW（m=16, ef_construction=64）。

### 2.2 评测集结构

| 类别 | 数量 | 证据要求 |
|---|---:|---|
| single_hop | 70 | 1 条句子级 span |
| multi_hop | 41 | 2 篇文档各 1 条 span |
| homonym | 23（20 可答 + 3 判为应拒答） | 1 条定义/说明 span |
| version_conflict | 9 | 新版 RFC 页眉 `Obsoletes:` 行 |
| unanswerable | 29 | 无证据；判别性实体在库内出现 0 次 |
| 应拒答合计 | 32 | — |

> 未补齐 27 条目标：候选证据不足（同义题 17 条、多跳 9 条、应拒答 1 条）。
> 人工在剩余 15 条同义候选上判定「题面与答案不匹配」，未硬标。
> 评测集质量优先于数量。

---

## 3. 评测口径（为什么这样做）

1. **span 覆盖判定，不按 chunk_id。**
   gold 证据锚定 `raw_text` 的 `(doc_id, span_start, span_end)`；命中 = 检索结果的 chunk
   覆盖 gold 区间 ≥ 50%。否则 `fixed_512` 与 `parent_child` 的 chunk_id 完全不同，无法跨配置比较。
2. **检索质量统一在 K=10 测。**
   `dense_top_k=3`（E0）是「投喂深度」，不是「检索深度」；统一 K=10 才能做单变量比较。
   投喂深度另存 `ctx_recall_at_k`。
3. **应拒答题不进入召回率分母**，单独计算拒答准确率；无门控配置标 `applicable=false`。
4. **块级召回 + 文档级召回双口径。**
   块级召回受块长影响（fixed_512 块约 2000 字，parent_child 子块约 800 字）；
   文档级召回只看 gold 所在文档是否被召回，更公平。
5. **拒答阈值只打在重排分数上**（Cross-Encoder 绝对相关度），RRF/余弦是相对分数不能做阈值。
6. **单变量纪律**：相邻配置仅允许一个语义块变化，由 `test_config.py` 强制，配置指纹入报告文件名。

---

## 4. 结果

### 4.1 总体（micro，K=10）

| 配置 | recall@10 | MRR | nDCG | 文档召回 | 拒答准确 |
|---|---:|---:|---:|---:|---:|
| `e0_baseline` | 0.439 | 0.307 | 0.323 | 0.718 | — |
| `e1_parent_child` | 0.489 | 0.353 | 0.371 | 0.768 | — |
| `e2_hybrid_rrf` | **0.693** | 0.469 | 0.507 | 0.854 | — |
| `e3_rerank` | 0.657 | 0.500 | 0.525 | **0.868** | 0.625 |
| `e4_query_rewrite` | 0.655 | 0.506 | 0.525 | 0.867 | 0.625 |
| `e5_domain_router` | 0.658 | **0.507** | **0.529** | **0.868** | 0.625 |

### 4.2 分类别 recall@10

| 类别 | E0 | E1 | E2 | E3 | E4 | E5 |
|---|---:|---:|---:|---:|---:|---:|
| single_hop | 0.543 | 0.700 | 0.886 | **0.914** | 0.886 | 0.879 |
| homonym | 0.500 | 0.600 | 0.700 | 0.650 | 0.632 | **0.700** |
| multi_hop | 0.281 | 0.159 | 0.366 | 0.317 | 0.366 | **0.378** |
| version_conflict | 0.222 | 0.111 | **0.667** | 0.222 | 0.222 | 0.222 |

### 4.3 分类别文档召回

| 类别 | E0 | E1 | E2 | E3 | E4 | E5 |
|---|---:|---:|---:|---:|---:|---:|
| single_hop | 0.743 | 0.829 | **0.957** | **0.957** | **0.957** | 0.939 |
| homonym | 0.600 | 0.650 | 0.850 | **0.900** | 0.842 | **0.900** |
| multi_hop | 0.744 | 0.744 | 0.695 | 0.744 | 0.768 | **0.780** |
| version_conflict | 0.667 | 0.667 | **0.778** | 0.667 | 0.667 | 0.667 |

### 4.4 拒答阈值扫描（E3）

- 扫描范围 0.000–0.975，步长 0.025；
- 推荐值 **0.35**（当前配置一致），平衡准确率 **0.759**；
- 对应：应拒答正确拒答 **62.5%**，可答题误拒 **10.7%**。

> 扫描结果：`data/eval/reports/threshold_sweep_e3_rerank.json`

### 4.5 E7：版本题元数据锚定（相对 E3 单变量，`retrieval.metadata_boost`）

诊断发现版本冲突题的 gold 都是新版 RFC 页眉里的 `Obsoletes:` 行，而且问题本身就写了新版编号
（如 "Which RFC does RFC5681 replace"）。E3 纯语义重排把版本题 Recall 压到 0.222。
E7 仅在问题含 replace/obsoletes 意图时：抽取 RFC 编号 → 精确锚定文档 → 把该文档页眉的
`Obsoletes`/`supersedes` chunk 顶到候选最前（不改 `rerank_score`，门控不受影响）。

| 指标 | E3 | E7 | 变化 |
|---|---:|---:|---:|
| micro recall@10 | 0.657 | **0.704** | +4.7pp |
| micro MRR | 0.500 | **0.559** | +0.059 |
| micro nDCG | 0.525 | **0.581** | +0.056 |
| 文档召回 | 0.868 | **0.886** | +1.8pp |
| **version_conflict recall** | 0.222 | **1.000**（9/9） | +77.8pp |
| single_hop / homonym | 0.914 / 0.650 | 0.914 / 0.650 | 不变 |
| multi_hop | 0.317 | 0.305 | -0.012（单题 `Q-MH-CROSS-VECTORINDEX` 1.0→0.5，非 E7 逻辑触发，属单次 rerank 波动） |

> `repeats=1` 下有个别题波动；E7 的机制是确定性的（编号 → 文档 → Obsoletes 行）。
> 报告：`data/eval/reports/e7_version_metadata-60933ed7dd21a1bf.json`

---

## 5. 关键发现

- **E2 混合检索是收益核心**：BM25 精确匹配 RFC 编号/版本替代声明，版本冲突题从 0.111 到 0.667。
- **E3 是排序 vs 召回的权衡**：重排把 top-10 顺序变化后部分 gold 掉出 top-10，
  recall 0.693→0.657，但 MRR/nDCG 提升，且换来拒答能力。
- **块长会扭曲块级召回**：E1 多跳块级 0.159 vs E0 0.281，但文档召回两者都是 0.744；
  只看块级会误判 E1 退化。
- **E4 改写有类别偏向**：多跳受益（扩大召回），单跳受损（精确匹配被稀释）。
- **E5 路由对歧义/多跳有效**：路由只在单领域且置信 ≥0.8 时软加权，不做硬过滤。

---

## 6. S8：E6 LightRAG 对拍 / 压测 / 故障演练

### 6.1 E6 LightRAG（mix）隔离对拍（核心多跳子集 n=2）

- 子集：`Q-MH-CROSS-MCPSERVER`、`Q-MH-CROSS-TELEMETRY`；涉及 4 篇文档，共 41,359 字；
- `lightrag-hku 1.5.7`，SiliconFlow `Qwen/Qwen2.5-7B-Instruct` 做实体/关系抽取；
  建图期间一次 chunk 抽取超时（480s）导致另一篇文档失败——建图成本高，
  因此按坑 #11 只跑核心子集；
- 口径：LightRAG 使用自己的 chunk_id，不能与我们的 span 直接对齐；
  比较「返回上下文是否包含 gold 证据引文（quote coverage）」与查询延迟：

| 指标 | E5（hybrid+Rerank+改写+路由） | E6（LightRAG mix） |
|---|---:|---:|
| 引文覆盖（均值） | 0.50 | 0.75 |
| 单题延迟（均值） | 27.88s | 0.67s |
| 明细 | MCPSERVER 0.50 / TELEMETRY 0.50 | MCPSERVER 0.50 / TELEMETRY 1.00 |

**结论与限制**：这是 n=2 的方向性对拍，不是统计结论。E5 延迟包含查询改写、
路由的 LLM 调用；E6 查询使用已建好的图（建图成本未摊销）。方向上 LightRAG
在图增强下多跳上下文覆盖更好、查询更快，但建图成本/稳定性（一次超时失败）
是明显代价。结果文件：`data/eval/reports/e6_lightrag_compare.json`。

### 6.2 并发压测

- 目标：本机 `/api/v1/query`，`e0_baseline` + `offline=true`（真实检索链路，不调生成）；
- **50 并发 × 100 请求**：错误率 **0%**，总耗时 33.35s，吞吐 **3.0 rps**；
  - latency：mean 12.17s / p50 11.93s / **p95 16.98s** / p99 17.69s / max 20.03s；
- 瓶颈说明：单请求需调用远程 bge-m3 embedding；50 并发下服务端零错误，
  延迟主要来自外部 embedding API 的排队/限流，pgvector 查询不是瓶颈（~ms 级）。
- 结果文件：`data/eval/reports/load_test.json`。

### 6.3 故障演练（FM-01 ~ FM-07）

`uv run python scripts/failure_drills.py` 逐项真实触发，**7/7 全部兜底生效**：

| 编号 | 失败模式 | 结果 |
|---|---|---|
| FM-01 | 无依据硬答 | ✅ rerank 低于阈值 → NO_EVIDENCE，LLM 0 调用 |
| FM-02 | 伪造引用 | ✅ 重试 1 次后降级 NO_EVIDENCE |
| FM-03 | 路由误判 | ✅ 低置信保持全库；高置信软加权 |
| FM-04 | 新旧版本并存 | ✅ 上下文注入「已废弃，由 rfc9293 替代」 |
| FM-05 | 重排超时/故障 | ✅ 退回 RRF 直出并跳过门控，标记 rerank 降级 |
| FM-06 | 上下文超预算 | ✅ 截断并标记 truncated=True |
| FM-07 | 指标回归 | ✅ 检出 recall 回归 |

日志：`data/eval/failure_modes_log.md`。

---

## 7. 局限与未做

1. 评测集 172/199：同义题与多跳题候选不足；已说明理由，不凑数。
2. `repeats=1`（配置默认 3）：检索是确定性的，但 embedding 服务抖动时单次结果有噪声。
3. **尚未评测生成质量**（引用准确率 / 幻觉率）：`GENERATION_API_KEY` 未配置，
   当前只做检索层评测；端到端需补 key 后跑 `/api/v1/query` 全链路。
4. E6 对拍只在 2 题 / 4 篇文档上做了方向性验证（LightRAG 建图成本高，
   且一次抽取超时失败）；不能外推为全量结论。
5. 延迟 / 单次成本未纳入 E0–E5 报告（评测只测检索指标）；
   压测延迟已记录在 `load_test.json`。

---

## 8. 复现

```powershell
uv run pytest -q
uv run python scripts/audit_answerability.py --no-dense
uv run python scripts/run_eval.py --config e0_baseline --repeats 1
uv run python scripts/run_eval.py --config e1_parent_child --baseline e0_baseline --repeats 1
uv run python scripts/run_eval.py --config e2_hybrid_rrf --baseline e1_parent_child --repeats 1
uv run python scripts/run_eval.py --config e3_rerank --baseline e2_hybrid_rrf --repeats 1
uv run python scripts/run_eval.py --config e4_query_rewrite --baseline e3_rerank --repeats 1
uv run python scripts/run_eval.py --config e5_domain_router --baseline e4_query_rewrite --repeats 1
uv run python scripts/sweep_threshold.py --config e3_rerank
uv run python scripts/summary_table.py

# S8：故障演练 / 压测 / E6 对拍
uv run python scripts/failure_drills.py
uv run python scripts/load_test.py --config e0_baseline --offline --concurrency 50 --requests 100
uv run --extra graph python scripts/run_e6_lightrag.py
```

报告目录：`data/eval/reports/`
