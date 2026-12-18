-- ============================================================
-- 001_init_schema.sql
-- domain-rag 核心 Schema（PostgreSQL 16 + pgvector）
-- 幂等：可重复执行（IF NOT EXISTS）
-- ============================================================

CREATE EXTENSION IF NOT EXISTS vector;

-- ------------------------------------------------------------
-- 1. 文档主表
--    raw_text 是唯一不可变的原文锚点；所有 span 偏移都相对它计算
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS documents (
    doc_id          TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    domain          TEXT NOT NULL CHECK (domain IN ('ai', 'network', 'se')),
    source_type     TEXT NOT NULL,                 -- rfc | arxiv | official_doc | book_note | sop
    source_url      TEXT,
    version         TEXT NOT NULL DEFAULT '1.0',
    status          TEXT NOT NULL DEFAULT 'active'
                    CHECK (status IN ('active', 'deprecated', 'draft')),
    superseded_by   TEXT REFERENCES documents(doc_id) ON DELETE SET NULL,
    published_at    DATE,
    content_hash    TEXT NOT NULL UNIQUE,          -- SHA256(raw_text) 去重键
    raw_text        TEXT NOT NULL,
    char_count      INTEGER NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_docs_domain_status ON documents (domain, status);

-- ------------------------------------------------------------
-- 2. 父块表：上下文回取单元（~1024 token）
--    chunk_strategy 让 fixed_512 与 parent_child 两套索引共存
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS parent_chunks (
    parent_id       TEXT PRIMARY KEY,              -- {doc_id}::{strategy}::p{seq}
    doc_id          TEXT NOT NULL REFERENCES documents (doc_id) ON DELETE CASCADE,
    chunk_strategy  TEXT NOT NULL,
    heading_path    TEXT NOT NULL DEFAULT '',
    content         TEXT NOT NULL,
    span_start      INTEGER NOT NULL,
    span_end        INTEGER NOT NULL,
    token_count     INTEGER NOT NULL,
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    CONSTRAINT parent_span_valid CHECK (span_end > span_start),
    CONSTRAINT parent_span_in_range CHECK (span_start >= 0)
);

CREATE INDEX IF NOT EXISTS idx_parent_doc_strategy ON parent_chunks (doc_id, chunk_strategy);

-- ------------------------------------------------------------
-- 3. 子块表：向量检索 + BM25 检索单元
--    tokenized_text 由应用层 jieba 预分词后写入（坑 #1 的解法）
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS child_chunks (
    chunk_id        TEXT PRIMARY KEY,              -- {doc_id}::{strategy}::c{seq}
    parent_id       TEXT NOT NULL REFERENCES parent_chunks (parent_id) ON DELETE CASCADE,
    doc_id          TEXT NOT NULL REFERENCES documents (doc_id) ON DELETE CASCADE,
    domain          TEXT NOT NULL,
    doc_status      TEXT NOT NULL DEFAULT 'active',
    doc_version     TEXT NOT NULL DEFAULT '1.0',
    superseded_by   TEXT,
    chunk_strategy  TEXT NOT NULL,
    heading_path    TEXT NOT NULL DEFAULT '',
    content         TEXT NOT NULL,
    tokenized_text  TEXT NOT NULL,
    tsv             TSVECTOR GENERATED ALWAYS AS (to_tsvector('simple', tokenized_text)) STORED,
    embedding       VECTOR(1024) NOT NULL,
    span_start      INTEGER NOT NULL,
    span_end        INTEGER NOT NULL,
    token_count     INTEGER NOT NULL,
    CONSTRAINT child_span_valid CHECK (span_end > span_start),
    CONSTRAINT child_span_in_range CHECK (span_start >= 0)
);

-- HNSW：2–5 万行规模下查询 <15ms，且无需像 IVFFlat 那样预先训练
CREATE INDEX IF NOT EXISTS idx_child_embedding_hnsw
    ON child_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- 中文预分词后的 GIN 倒排索引
CREATE INDEX IF NOT EXISTS idx_child_tsv_gin ON child_chunks USING gin (tsv);

CREATE INDEX IF NOT EXISTS idx_child_strategy_domain
    ON child_chunks (chunk_strategy, domain, doc_status);

-- ------------------------------------------------------------
-- 4. 评测运行记录表：支撑 3 次取中位、指标 diff 与回归闸门
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS eval_runs (
    run_id              TEXT PRIMARY KEY,
    exp_name            TEXT NOT NULL,
    config_hash         TEXT NOT NULL,
    config_snapshot     JSONB NOT NULL,
    corpus_snapshot_id  TEXT NOT NULL DEFAULT 'unset',
    git_commit          TEXT,
    repeat_index        INTEGER NOT NULL DEFAULT 1 CHECK (repeat_index >= 1),
    metrics_summary     JSONB NOT NULL DEFAULT '{}'::jsonb,
    status              TEXT NOT NULL DEFAULT 'running'
                        CHECK (status IN ('running', 'passed', 'regressed', 'failed')),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_eval_runs_exp ON eval_runs (exp_name, created_at DESC);

-- ------------------------------------------------------------
-- 5. 单条评测明细：支持按 category 切片对比（homonym / multihop / version ...）
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS eval_items (
    run_id          TEXT NOT NULL REFERENCES eval_runs (run_id) ON DELETE CASCADE,
    qid             TEXT NOT NULL,
    category        TEXT NOT NULL,
    status          TEXT NOT NULL,
    recall_at_5     DOUBLE PRECISION,
    reciprocal_rank DOUBLE PRECISION,
    ndcg_at_10      DOUBLE PRECISION,
    latency_ms      DOUBLE PRECISION,
    cost_rmb        DOUBLE PRECISION,
    trace_id        TEXT,
    detail          JSONB NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (run_id, qid)
);

CREATE INDEX IF NOT EXISTS idx_eval_items_cat ON eval_items (run_id, category);
