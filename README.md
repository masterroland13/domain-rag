# domain-rag

面向 **AI / 网络工程 / 软件工程** 三领域的 RAG 检索与评测实验台。

目标不是"能问答"，而是**用同一套人工标注评测集证明每次改动提升了什么**：所有黄金证据锚定原文 span，所有策略差异收口到配置，每个结果都能用命令复现。

## 结果速览

- **语料**：706 篇 / 1,426 万字；`parent_child`（11,587 父块 / 22,840 子块）与 `fixed_512`（8,368 块）双策略共库，共 31,208 个子块
- **评测集**：172 条，人工标注原文 span 证据（可答 140 / 应拒答 32），覆盖单跳 / 跨文档多跳 / 同名异义 / 版本冲突 / 应拒答
- **消融**：单变量 E0–E5 + 版本题元数据 E7，统一 K=10 口径、同一评测集

| 配置 | 唯一新增变量 | recall@10 | MRR | nDCG | 文档召回 | 拒答准确 |
|---|---|---:|---:|---:|---:|---:|
| `e0_baseline` | 固定 512 + 纯向量 top-3 | 0.439 | 0.307 | 0.323 | 0.718 | — |
| `e1_parent_child` | 父子分块（子 256 / 父 1024） | 0.489 | 0.353 | 0.371 | 0.768 | — |
| `e2_hybrid_rrf` | BM25 + 向量 + RRF | 0.693 | 0.469 | 0.507 | 0.854 | — |
| `e3_rerank` | bge-reranker-v2-m3 (20→5) + 拒答门控 | 0.657 | 0.500 | 0.525 | 0.868 | 0.625 |
| `e4_query_rewrite` | 查询改写 + 多查询扩展 | 0.655 | 0.506 | 0.525 | 0.867 | 0.625 |
| `e5_domain_router` | 领域路由软加权 | 0.658 | 0.507 | 0.529 | 0.868 | 0.625 |
| `e7_version_metadata` | 版本题 RFC 编号 + `Obsoletes` 元数据锚定 | **0.704** | **0.559** | **0.581** | **0.886** | 0.625 |

**几个值得看的点**

- **E2 混合检索是最大收益项**：`Recall@10` 0.489 → 0.693，版本冲突题 0.111 → 0.667（BM25 精确匹配 RFC 编号/`Obsoletes`）
- **E3 是排序与召回的权衡**：重排让 `MRR 0.469→0.500`、`nDCG 0.507→0.525`，但块级 recall 降到 0.657；同时带来拒答能力（阈值经 40 档扫描，0.35 最优，平衡准确率 0.759）
- **E7 修复版本题漏检**：版本题 gold 是 RFC 页眉 `Obsoletes:` 行，纯语义重排后 recall 仅 0.222；用元数据锚定后 **9/9 命中（1.000）**，整体 recall 0.657 → 0.704
- **必须同时看块级与文档级召回**：块长会扭曲块级召回（E0 块约 2000 字、E1 子块约 800 字）；E1 多跳块级 0.159 但文档召回与 E0 同为 0.744
- **E6 LightRAG（mix）隔离对拍**：核心多跳子集 n=2 上引文覆盖 0.50 → 0.75；建图成本高、一次 chunk 抽取超时即失败，仅作方向性验证

完整数字、分类别表、阈值扫描、压测与故障演练见 [`REPORT.md`](REPORT.md)，原始 JSON 在 [`data/eval/reports/`](data/eval/reports/)。

## 快速开始

```powershell
uv sync                          # 依赖（uv 自动下载 Python 3.12；E6 需要 --extra graph）
copy .env.example .env           # 填写 DATABASE_URL、SILICONFLOW_API_KEY 等

uv run python -m domain_rag.cli initdb     # 建表（幂等，自动应用 migrations/）
uv run python -m domain_rag.cli healthz    # 探活：表 / 索引 / pgvector
uv run pytest                              # 161 条测试

uv run uvicorn domain_rag.api.app:app --port 8000
```

- `http://127.0.0.1:8000/docs` — Swagger
- `http://127.0.0.1:8000/label` — 评测集标注网页
- `http://127.0.0.1:8000/healthz` — 探活

问一个问题：

```powershell
$body = @{ question = "What does RFC 9293 replace?"; config_name = "e7_version_metadata"; offline = $true } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/v1/query" -ContentType "application/json" -Body $body
```

`offline=true` 不调用生成模型（用 EchoChat 复述上下文），未配置 `GENERATION_API_KEY` 时也能演示完整检索链路；配置后设 `offline=false` 走真实生成。

## 目录结构

```text
configs/
  experiments/e0..e7.yaml     # 实验矩阵：差异即变量
  pricing.yaml                # 模型单价（RMB / 1M token）
  dict/domain_terms.txt       # jieba 领域词表
migrations/                   # PostgreSQL + pgvector DDL
src/domain_rag/
  core/       # 配置、类型契约、数据库、成本
  ingestion/  # 解析（Markdown/RFC）→ 切分 → jieba 分词 → 向量化入库
  retrieval/  # 稠密 / BM25 / 混合 RRF / 重排 / 改写 / 路由 / 元数据锚定 / 上下文组装
  generation/ # 强制引用 Prompt 与校验
  eval/       # 标注、指标、runner、建议证据
  api/        # FastAPI + 标注网页
scripts/      # 采集、入库、标注、评测、压测、故障演练、E6 对拍
data/eval/    # eval_set.jsonl、reports/、failure_modes_log.md（入库）
tests/        # 单元测试
REPORT.md     # 完整评测报告
```

## 评测口径（为什么可信）

1. **命中按 span 覆盖判定，不按 chunk_id**：gold 锚定 `raw_text` 的 `(doc_id, span_start, span_end)`，chunk 覆盖 ≥50% 即命中；不同切分策略共用同一把尺。
2. **检索质量统一在 K=10 测**：`candidate_top_k` 只是投喂深度，另存 `ctx_recall_at_k`；避免各配置用不同 k 造成假提升。
3. **块级 + 文档级双口径**：文档召回不受块长影响，跨切分策略比较时一起看。
4. **应拒答题不进召回分母**：单独算拒答准确率；未开拒答门控的配置标 `applicable=false`。
5. **回归门**：报告自带配置指纹、k、题目集合与语料快照；k 或题目集合不一致时直接拒绝对比。

指标：`recall@k`、`hit@k`、`full_recall@k`、`doc_recall@k`、`MRR@k`、`nDCG@k`、拒答准确率 / 过度拒答率；汇总同时给 micro 与 macro。

## 复现实验

```powershell
# 单变量消融（带基线做回归判定）
uv run python scripts/run_eval.py --config e3_rerank --baseline e2_hybrid_rrf --repeats 1
uv run python scripts/run_eval.py --config e7_version_metadata --baseline e3_rerank --repeats 1

# 汇总表 / 拒答阈值扫描
uv run python scripts/summary_table.py
uv run python scripts/sweep_threshold.py --config e3_rerank

# S8：故障演练 / 50 并发压测 / E6 LightRAG 对拍
uv run python scripts/failure_drills.py
uv run python scripts/load_test.py --config e0_baseline --offline --concurrency 50 --requests 100
uv run --extra graph python scripts/run_e6_lightrag.py
```

所有报告写入 `data/eval/reports/`，文件名带配置指纹，改配置不会覆盖旧结果。

## 评测集标注

启动服务后打开 `/label`：右侧会从候选文档中自动挑出最像答案的句子作为「建议证据」，点「采用」或按 `1`–`5` 即可；`G` 一键采用前 N 条（多跳题跨文档取），`Enter` 保存跳下一条，`R` 标记应拒答。长文默认只渲染命中附近几百字，避免滚动十几万字。

```powershell
uv run python scripts/label_cli.py verify   # 全量校验坐标与引文逐字一致
uv run python scripts/label_cli.py stats    # 配额进度
uv run python scripts/label_cli.py repair   # 语料变更后重定位 span
```

网页与 CLI 共用 `domain_rag.eval.labeling` 的定位逻辑，结果一致。

## 语料与候选生成

```powershell
uv run python scripts/fetch_rfc.py
uv run python scripts/fetch_docs.py
uv run python scripts/fetch_repo_docs.py --preset all
uv run python scripts/ingest_corpus.py --strategy parent_child --dry-run
uv run python scripts/ingest_corpus.py --strategy parent_child --max-cost 15
uv run python scripts/ingest_corpus.py --strategy fixed_512 --max-cost 5

uv run python scripts/generate_questions.py        # 用模型从真实段落倒推题目
uv run python scripts/audit_answerability.py --no-dense   # 可答性体检（只读）
uv run python scripts/build_eval_candidates.py     # 从真实数据派生陷阱候选
```

- 语料为英文（中文占比 0.01%）；检索与生成用 `question_en`，中文题面仅用于人工核对
- 双策略共库：去重按 `(doc_id, chunk_strategy)` 判断，换 `--strategy` 不会覆盖另一套切分

## 工程纪律与已知限制

- 不写死 `chunk_id` 作为评测依据；拒答阈值只打在 Rerank 分数上；中文 BM25 走应用层 jieba 预分词
- 评测集 172/199（同义、多跳候选不足，宁缺不凑）；`repeats=1`（配置默认 3）
- 生成层评测（引用准确率 / 幻觉率）未跑：当前 `GENERATION_API_KEY` 为空，只评测检索层
- E6 LightRAG 仅 2 题/4 篇文档的方向性验证；建图成本高，不宜全量
- 压测 50 并发 100 请求 0 错误、p95 17.0s，瓶颈在远程 embedding API
