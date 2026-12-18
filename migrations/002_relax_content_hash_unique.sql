-- ============================================================
-- 002_relax_content_hash_unique.sql
--
-- 问题：documents.content_hash 原本带 UNIQUE 约束，导致
-- 「不同 doc_id、相同正文」的文档无法共存也无法刷新。
-- 典型场景：Dify 官方文档的 cloud 版与 self-host 版是同一篇正文，
-- 只是部署上下文不同；去重键把它们误判成同一份数据。
--
-- 后果（实测）：重灌时这类文档被跳过，保留了旧的 raw_text 与旧标题
-- （307 篇标题为 '---' 中的 2 篇即由此而来）。
--
-- 修正：唯一性只应由 doc_id 保证；content_hash 降级为普通索引，
-- 仅用于「新文档查重」这一应用层判断。
-- ============================================================

ALTER TABLE documents DROP CONSTRAINT IF EXISTS documents_content_hash_key;

CREATE INDEX IF NOT EXISTS idx_docs_content_hash ON documents (content_hash);
