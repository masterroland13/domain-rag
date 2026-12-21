# domain-rag

面向 **AI / 网络工程 / 软件工程** 三领域的 RAG 检索与评测实验台。

核心目标不是"能问答"，而是**能证明每次改动到底提升了什么**：

- 172 条黄金评测集（人工标注原文 span，跨切分策略不失效）
- E0–E6 单变量消融，3 次取中位，指标可复现
- 每条改动附 badcase 归因，核心指标回退即回滚
- 全链路 token / 人民币成本账与 Langfuse trace

> 完整架构、选型理由与踩坑清单见 `../domain-rag-design/`（README、01-architecture、02-tech-stack、03-implementation-plan、04-pitfalls-and-details）。

---

## 快速开始

```powershell
# 1. 依赖（uv 会自动下载 Python 3.11/3.12）
uv sync

# 2. 环境变量
copy .env.example .env
#   然后填写 DATABASE_URL 与 API Key

# 3. 数据库（二选一）
docker compose up -d                 # 本地 pgvector:pg16，映射到 5433
# 或用 Neon / Supabase 免费库，把连接串写进 .env

# 4. 建表
uv run python -m domain_rag.cli initdb
uv run python -m domain_rag.cli healthz

# 5. 自检
uv run pytest

# 6. 起服务
uv run uvicorn domain_rag.api.app:app --reload --port 8000
```

访问 <http://127.0.0.1:8000/healthz> 应返回 `status: ok` 与已建表清单。

---

## 目录结构

```text
configs/
  experiments/e0..e7.yaml   # 八组实验配置，差异即实验变量
  pricing.yaml              # 模型单价（人民币/1M token），成本账唯一口径
  dict/domain_terms.txt     # jieba 领域专词表（中文 BM25 的前提）
migrations/001_init_schema.sql
src/domain_rag/
  core/    config.py  types.py  cost.py  db.py  settings.py
  api/     app.py
  cli.py
tests/unit/
```

---

## 实验矩阵

| 组 | 新增变量 | 状态（172 条评测集，K=10） |
|---|---|---|
| E0 baseline | 固定 512 + 纯向量 top-3 | ✅ recall 0.439 / MRR 0.307 |
| E1 parent_child | 父子分块（256/1024）+ 父块去重 | ✅ recall 0.489 / MRR 0.353 |
| E2 hybrid_rrf | BM25 + 向量 + RRF | ✅ recall 0.693 / MRR 0.469 |
| E3 rerank | bge-reranker-v2-m3 (20→5) + 拒答门控 | ✅ recall 0.657 / MRR 0.500 / 拒答 0.625 |
| E4 query_rewrite | 查询改写 + 多查询扩展 | ✅ recall 0.655 / MRR 0.506 |
| E5 domain_router | 领域路由软加权 + 版本标注 | ✅ recall 0.658 / MRR 0.507 |
| E6 graph_lightrag | LightRAG mix 对拍 | ✅ 核心多跳子集 n=2：引文覆盖 0.50→0.75（样本小，见 REPORT.md） |
| E7 version_metadata | 版本题元数据锚定（相对 E3） | ✅ recall 0.657→**0.704** / 版本题 0.222→**1.000** |

相邻组"只许改一个块"由 `tests/unit/test_config.py::test_single_variable_discipline` 强制，
`uv run python -m domain_rag.cli configs` 可打印每组指纹与变化块。

完整评测报告见 `REPORT.md`。

---

## 进度

- [x] **S0** 骨架 / Schema / 配置装配 / 成本账 / 最小服务 / 单测
- [x] **S1** 解析 + 切分（span 精确）+ jieba 分词 + 幂等入库 + 稠密检索
- [x] **S2** E0 全链路闭环（检索 → 组装 → 生成 → 引用校验 → 拒答降级）+ `/query`
- [x] **S3** 语料采集（706 篇真实入库，双切分共 31,208 块）+ 三类陷阱清单
- [x] **S4** 评测集 172 条（可答 140 / 应拒答 32）+ 指标 + runner
- [ ] **S4 补量** 同义题 23/40、多跳 41/50（候选不足，见下）
- [x] **S5** E0/E1 消融（172 条同一评测集）
- [x] **S6** E2/E3 消融 + 重排 Provider + 阈值扫描（0.35 为最优）
- [x] **S7** E4/E5 消融（改写 / 领域路由）+ E7 版本题元数据锚定（版本 recall 0.222→1.000）
- [x] **S8** E6 对拍（核心子集 n=2）+ 50 并发压测 + FM-01~07 故障演练
- [x] **S9** 报告、README 打磨、简历数字回填

**当前评测集缺口**（不是没标，是候选不够 / 题面与证据对不上）：

| 类别 | 已标 | 目标 | 原因 |
|---|---:|---:|---|
| 单跳 | 70 | 70 | — |
| 版本冲突 | 9 | 9 | 语料内真实 `Obsoletes` 关系只有 9 对 |
| 应拒答 | 29 | 30 | 候选 29 条 |
| 多跳 | 41 | 50 | 候选 47 条，6 条拿不到两篇文档的相关句子 |
| 同名异义 | 23 | 40 | 候选 32 条，前 19 条证据不是定义句被剔除；余 15 条题面与证据仍不匹配，人工未标 |

**E0–E5 消融结果**（172 条评测集，k=10，块级 recall 口径）：

| 配置 | recall@10 | MRR | nDCG | 文档召回 | 拒答准确 |
|---|---:|---:|---:|---:|---:|
| `e0_baseline` | 0.439 | 0.307 | 0.323 | 0.718 | — |
| `e1_parent_child` | 0.489 | 0.353 | 0.371 | 0.768 | — |
| `e2_hybrid_rrf` | 0.693 | 0.469 | 0.507 | 0.854 | — |
| `e3_rerank` | 0.657 | 0.500 | 0.525 | 0.868 | 0.625 |
| `e4_query_rewrite` | 0.655 | 0.506 | 0.525 | 0.867 | 0.625 |
| `e5_domain_router` | 0.658 | 0.507 | 0.529 | 0.868 | 0.625 |

分类别 recall@10：

| 类别 | E0 | E1 | E2 | E3 | E4 | E5 |
|---|---:|---:|---:|---:|---:|---:|
| 单跳 | 0.543 | 0.700 | 0.886 | **0.914** | 0.886 | 0.879 |
| 同名异义 | 0.500 | 0.600 | 0.700 | 0.650 | 0.632 | **0.700** |
| 多跳 | 0.281 | 0.159 | 0.366 | 0.317 | 0.366 | **0.378** |
| 版本冲突 | 0.222 | 0.111 | **0.667** | 0.222 | 0.222 | 0.222 |

分类别文档召回（不受块长影响）：

| 类别 | E0 | E1 | E2 | E3 | E4 | E5 |
|---|---:|---:|---:|---:|---:|---:|
| 单跳 | 0.743 | 0.829 | **0.957** | **0.957** | **0.957** | 0.939 |
| 同名异义 | 0.600 | 0.650 | 0.850 | **0.900** | 0.842 | **0.900** |
| 多跳 | 0.744 | 0.744 | 0.695 | 0.744 | 0.768 | **0.780** |
| 版本冲突 | 0.667 | 0.667 | **0.778** | 0.667 | 0.667 | 0.667 |

**诚实的读法**：
- E1（父子分块）提升单跳/同义约 +0.16 recall；
- E2（混合检索 + RRF）是**最大收益来源**，版本冲突题 0.111 → 0.667，整体 0.489 → 0.693；
- E3 重排不提高 recall（0.693 → 0.657，候选排序变化让部分 gold 掉出 top-10），
  但 MRR / nDCG 提升（0.469→0.500 / 0.507→0.525），且换来拒答能力（准确率 0.625）；
- E4 查询改写对多跳有帮助（0.317→0.366）但轻微稀释单跳（0.914→0.886）；
- E5 领域路由把同义/多跳拉回并略超 E2，单跳仍略低于 E3；
- 阈值扫描确认 `gate.rerank_threshold = 0.35` 是平衡准确率最优点（0.759）。

> 块级 recall 会被块长影响（E0 的 fixed_512 块约 2000 字、E1 子块约 800 字），
> 跨策略比较时请结合「文档召回」一起看。

## 语料规模（实测，来自数据库而非下载目录）

| 领域 | 篇数 | 字数 | 来源 |
|---|---:|---:|---|
| ai | 526 | 5,055,106 | FastAPI / Dify / LightRAG / AutoGen 官方文档 + 开源项目 README |
| network | 60 | 7,683,224 | 58 篇 IETF RFC 全文（其中 9 篇为已被替代的旧版，用于版本冲突题）+ 2 篇网络资料 |
| se | 120 | 1,522,841 | Node.js Best Practices + Google 代码评审规范等 |
| **合计** | **706** | **14,261,171** | 648 markdown + 58 rfc |

- 切片（双策略共存）：**11,587 父块 / 22,840 子块**（`parent_child`）+
  **8,368 块**（`fixed_512`），子块合计 **31,208**
- 向量化费用：约 **¥3.1**（bge-m3，两套切分，含 429 重跑）
- 语言：**中文占比 0.01%**（纯英文语料）。已清除同内容的多语言副本，
  否则 BM25 会召回中文译本而非英文原文（用 `scripts/check_bm25.py` 可复现）
- 真实派生出的陷阱：**9 组版本冲突**（从新版 RFC 的 `Obsoletes:` 页眉反向解析）、
  **22 组同名异义候选**（Agent / Pipeline / Token / Proxy / Router / Retry / Session / Cache / Embedding / Chunk 等）、
  **跨文档多跳文档对**（RFC 真实版本对 + 共享技术术语的双文档对）

> **评测语言约定**：语料为英文，评测集每条带 `question_en`，检索与生成都使用英文题面；
> 中文题面仅用于人工核对与现场演示。混用会让 BM25 分支失效，E2 的结论不可信。

## 评测集标注

**网页版（推荐，标 200 条用这个）**

```powershell
uv run uvicorn domain_rag.api.app:app --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000/label
```

**核心思路：不让标注者读全文。** 语料里 RFC 动辄十几万字，人工滚动找一句话是最慢的一环。
页面会先用 tsvector 把范围缩到两三个段落，再在段落里挑出最像答案的句子，
以「建议证据」的形式列在右上角，点一下「采用」就完成标注：

- **点「采用」** 即把该句加入证据（不需要手动选中原文）
- **<kbd>1</kbd>–<kbd>5</kbd>** 采用第 N 条建议；**<kbd>G</kbd>** 一键采用前 N 条（多跳题自动从不同文档取）
- **<kbd>Enter</kbd>** 保存并跳下一条；**<kbd>R</kbd>** 标记应拒答；**<kbd>S</kbd>** 跳过
- 建议不准时点「在原文定位」跳到那一句；仍不对就搜全库换文档，换完会自动为新文档重算建议
- 长文默认「片段模式」只渲染附近几百字，避免十几万字把浏览器拖死；需要时点开看全文

建议句怎么来的：`src/domain_rag/eval/suggest.py`。命中词按长度加权、
定义句（`X is a …`）加权、文档靠前段落轻微加权；版本冲突题直接取新版页眉里的
`Obsoletes: <旧编号>` 那一行——它本身就是权威声明，比在正文里找「变化」句子可靠。

其余能力：

- **多证据**：多跳题在两份文档各采用一条，保存时按 doc_id 合并，不会互相覆盖
- **应拒答题**：一键标记，无需证据
- **已完成 / 重标**：顶部切「已完成」可回看、补证据、撤回
- **旧版有标记**：被替代的 RFC 标签显示「旧版」，避免拿废弃规范当证据

**命令行版（脚本化 / CI）**

```powershell
uv run python scripts/label_cli.py list                      # 还有哪些没标
uv run python scripts/label_cli.py show Q-HOM-AGENT-network  # 看问题与建议文档
uv run python scripts/label_cli.py set QID --doc DOC --clip  # 剪贴板里的引文直接提交
uv run python scripts/label_cli.py repair                    # 语料变更后重定位坐标
uv run python scripts/label_cli.py verify                    # 全量校验坐标
uv run python scripts/label_cli.py stats                     # 配额进度
```

网页和 CLI 共用 `domain_rag.eval.labeling` 的定位逻辑，结果必然一致——
不存在"网页标出来的坐标和 CLI 校验结果不一致"这种最难排查的问题。

## 评测候选如何生成

```powershell
# 1. 用模型从真实段落倒推题目（约 ¥0.5 / 200 题）
uv run python scripts/generate_questions.py
uv run python scripts/generate_questions.py --only single_hop --limit 5 --dry-run

# 2. 体检：这道题在库里到底有没有依据（只读，不改数据）
uv run python scripts/audit_answerability.py --no-dense
uv run python scripts/audit_answerability.py --categories single_hop,homonym
```

**为什么用模型倒推而不是模板拼**：早期按词频生成 `What is format?` 这类题面，
实测可答性只有 1%——题面没有判别性实体，检索只会返回巨型问答库，真文档进不了前 30。
现在改成「给模型一段真实原文，让它写一道工程师真会问、且只能靠这段回答的题」，
再用检索体检自动筛掉「gold 文档召不回来」的题。

**体检判定**：gold 文档在检索结果里排前 10 = 有依据；10–30 = 弱；之外 = 无。
`unanswerable` 一类不计入分母（它们本来就该检索不到）。

| 类别 | 生成依据 | 数量 | 可答性 |
|---|---|---:|---:|
| `single_hop` | 从有事实性的段落倒推问题 | 70 | 91% |
| `multi_hop` | 真实文档对（RFC 793↔9293 等）+ 共享技术术语的双文档对 | 47 | 70% |
| `homonym` | 术语在 ≥2 领域各 ≥3 篇命中，按词频密度排序，模型写带工作场景的题面 | 40 | 92% |
| `version_conflict` | `documents.superseded_by` 的真实替代关系（语料内共 9 对） | 9 | 78% |
| `unanswerable` | 判别性实体在库内出现 0 次才收录 | 29 | 按设计不适用 |
| **合计** | | **195** | **85%** |

## 评测与指标

```powershell
uv run python scripts/run_eval.py --config e0_baseline            # 跑单个配置
uv run python scripts/run_eval.py --all                           # 跑全部配置
uv run python scripts/run_eval.py --config e1_parent_child --baseline e0_baseline
uv run python scripts/run_eval.py --dry-run                       # 只看评测集
```

报告落在 `data/eval/reports/<config>-<指纹>.json`。文件名带配置指纹，
改一个字符就生成新文件，不会悄悄覆盖历史结果。

### 三个必须讲清楚的口径

**1. 命中按 span 覆盖判定，不按 chunk_id。**
`fixed_512` 与 `parent_child` 切出的 chunk_id 完全不同，按 chunk_id 比就永远无法
判断「E1 比 E0 好在哪」。所以 gold 锚定 `raw_text` 的 `(doc_id, span_start, span_end)`，
命中 = chunk 覆盖 gold 区间的 ≥50%。阈值可调，报告里会写明用的哪个。

**2. 检索质量统一在 K=10 上测。**
E0 的 `dense_top_k=3` 是「喂给 LLM 几条」，不是「检索多深」。若各配置按自己的
top_k 算 recall，`recall@3` 与 `recall@5` 含义不同，E1 变好可能只是因为多拿了两条。
所以 `recall_at_k` 一律用 K=10，投喂深度另存 `ctx_recall_at_k`。

实测这个区分立刻有价值：E1 的 `top-5` 召回是 0，`top-10` 召回是 0.5——
答案落在第 6–10 条，naive 只取 5 条就完全拿不到。

**3. 应拒答题不进入召回率分母。**
它们没有 gold，混进分母会让「召回率」变成「召回率 × 可答比例」，看着像模型变差。
它们单独算拒答准确率；而且**配置没有拒答门控时直接标 `applicable=false`**，
不把必然的 0% 报成「拒答能力差」（E0–E2 没有 rerank，就无法拒答）。

### 指标

| 指标 | 含义 | 为什么需要 |
|---|---|---|
| `recall_at_k` | 被覆盖的 gold 占比 | 多证据题给部分分，不把"命中一半"算成全错 |
| `hit_at_k` | 至少覆盖一条 | 回答"用户能不能拿到答案" |
| `full_recall_at_k` | 覆盖全部 gold | 多跳题真正关心的：两篇文档都得拿到 |
| `doc_recall_at_k` | gold **所在文档**被检索到的占比 | **不受块长影响**，跨切分策略比较时用它 |
| `MRR@k` | 第一条命中的倒数排名 | 排序质量 |
| `nDCG@k` | 折损累计增益 | 同一条 gold 被父子块重复覆盖时不重复计分 |

**为什么必须同时看块级和文档级**：块越长，越容易覆盖 gold 句子，
块级召回会系统性偏高。E0（fixed_512，块约 2000 字）与 E1（parent_child，块约 800 字）
对比时，E1 的多跳块级召回从 0.281 掉到 0.159，但**文档召回两边都是 0.744**——
说明两边都能找到正确文档，差异纯粹来自块长。只看块级会误判 E1 退化了。

汇总同时给 **micro**（按题加权）与 **macro**（各类别等权），避免只看好看的那个。

### 回归门

`compare_reports` 比较两份报告，超过配置里的阈值（`eval.max_recall_drop_pp` 等）就判定回归。
但 k 不同、题目集合不同时**直接拒绝对比**，而不是给出一个看似合理的数字——
`recall@3` 拿去比 `recall@10` 是最容易犯的错。

## 词面检索的查询构造

`src/domain_rag/retrieval/lexical.py`。两个实测出来的坑：

1. **PostgreSQL 的 `ts_rank` 不做 IDF。** `the`、`does`、`rfc` 在每个块里都出现，
   权重和编号一样大，分数会全挤在 0.043 附近，排序等于随机。所以查询侧先删虚词，
   再用「编号 / 最长实词」做稀有词过滤。
2. **连写编号匹配不上。** 文档写 `RFC 793`，题面写 `rfc793`，
   版本类问题的可答性因此一度是 0%。

改这两处后，同一批题的可答性从 29% 提到 85%。

## 常用命令
```powershell
uv run python -m domain_rag.cli initdb                    # 建表（幂等）
uv run python -m domain_rag.cli ingest data\samples --domain ai            # 单目录入库
uv run python -m domain_rag.cli dbstats                   # 语料规模真实统计
uv run python -m domain_rag.cli search "查询" --top-k 5     # 稠密检索冒烟
uv run python -m domain_rag.cli ask "问题"                 # 端到端问答
uv run python -m domain_rag.cli ask "问题" --offline       # 不调生成模型，验证链路
uv run uvicorn domain_rag.api.app:app --port 8000

# ---- 语料采集（S3）----
uv run python scripts/fetch_rfc.py                        # IETF RFC 全文
uv run python scripts/fetch_docs.py                       # 开源项目 README
uv run python scripts/fetch_repo_docs.py --preset all      # 仓库 tarball 内 markdown 文档
uv run python scripts/ingest_corpus.py --dry-run           # 只统计（不花钱）
uv run python scripts/ingest_corpus.py --max-cost 15       # 真入库（可重复跑，自动跳过已入库）
uv run python scripts/ingest_corpus.py --strategy fixed_512 --max-cost 5   # 第二套切分，与 parent_child 共存
uv run python scripts/corpus_report.py                     # 导出真实规模清单
uv run python scripts/build_traps.py                       # 从真实数据生成陷阱清单
```

**双策略共库很重要**：E0 要 `fixed_512`、E1 要 `parent_child`，两者必须同时存在。
`--strategy` 换一个值就是重灌一套切分，不会覆盖另一套（去重逻辑按
`(doc_id, chunk_strategy)` 判断，不是只比内容哈希）。

`/api/v1/query` 支持 `offline: true`，在未配置生成 Key 时也能演示完整链路。

---

## 三条不可违反的工程纪律

1. **不写死 chunk_id 作为评测依据**：黄金证据锚定 `(doc_id, span_start, span_end)`，靠区间重叠判定命中。
2. **拒答阈值只能打在 Rerank 分数上**：RRF / 余弦分数只反映相对排序，配置层已强制校验。
3. **中文 BM25 必须走应用层 jieba 预分词**：PostgreSQL 原生分词器对中文整句失效。
