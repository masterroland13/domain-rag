# 失败模式演练日志（FM-01 ~ FM-07）

> 由 `scripts/failure_drills.py` 真实触发各兜底分支产生。

| 编号 | 失败模式 | 演练结果 | 观测 |
|---|---|---|---|
| FM-01 | 无依据硬答 | ✅ 兜底生效 | status=NO_EVIDENCE, LLM 调用次数=0 |
| FM-02 | 伪造引用 | ✅ 兜底生效 | status=NO_EVIDENCE, 重试=2 次, error=引用校验未通过：出现不存在的引用编号：[ |
| FM-03 | 路由误判 | ✅ 兜底生效 | 低置信保持原序=se, 高置信加权后=ai |
| FM-04 | 新旧版本并存 | ✅ 兜底生效 | 标注=有，name 出现=True |
| FM-05 | 重排/Embedding 故障 | ✅ 兜底生效 | status=ANSWERED, error=rerank 降级（RRF 直出）：TimeoutError: rerank a |
| FM-06 | 上下文超预算 | ✅ 兜底生效 | 块数=1, tokens=48, truncated=True |
| FM-07 | 指标回归 | ✅ 兜底生效 | 检出 1 项回归：micro.recall_at_k |

**总计：全部通过（7/7）**
