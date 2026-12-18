# LangChain RAG 链路速览

LangChain 把 RAG 拆成 loader、splitter、embedding、vectorstore、retriever、prompt、llm 七个环节。
其中 splitter 的切分粒度直接决定了召回质量与上下文完整性的权衡。

## 父子分块

父子分块用小 chunk 做检索、用大 chunk 做投喂：检索命中率高，同时避免把上下文切碎。
典型参数是子块 256 token、父块 1024 token，父块之间按标题边界切分，不跨章节。

## 混合检索

BM25 擅长精确标识符，向量检索擅长语义相似，两者用 RRF 融合可以互补。
RRF 只依赖排名，不依赖分数量纲，因此不需要做归一化，但也因此不能拿来当拒答阈值。

## 常见失败模式

同名异义是最典型的串域召回：Agent 在 AI 语境下是智能体，在 SNMP 语境下是网管代理。
另一种是版本冲突：同一份 RFC 的废弃版与现行版同时入库，模型会把两版内容拼在一起。
