# Contracts 职责盘点（重构前）

基线：95d0ab3。下表保留重构前盘点；实施后的边界见下方，不能把旧问题栏当成当前调用关系。

| 信息 | 权威定义现状 | 生产 / 消费 | 问题 / 本轮边界 |
|---|---|---|---|
| 缓存遍历与坐标绑定 | cache/inputs.py:CacheTraversalSnapshot | model/lowering/cache_projection.py → cache/evidence.py | 包含 coordinate_bindings；保留 source 内部值域约束 |
| 报告中的同一遍历证据 | results/memory.py:CacheTraversalProvenance | results/validation.py 解码；CacheHierarchyReport 消费 | 重复字段且无 coordinate_bindings；应复用共享定义 |
| 层级缓存证据 | cache/evidence.py:MemoryHierarchyEvidence | model/lowering/cache_projection.py 构造；content_digest | 与报告重建的 evidence_payload 不一致 |
| 对外缓存报告 | results/memory.py:CacheHierarchyReport | results/validation.py 解码；public_contracts 导出；报告与诊断消费 | 手写第二套证据内容字典；应单一投影 |
| 周期估计 | results/profile.py:PeriodicEstimate | profile 结果及 results/performance.py:PeriodicRegionReport | 后者引用未导入；需检查循环依赖，不复制定义 |
| JSON 规范化、内容摘要 | codec/json.py:canonical_json/content_digest | 全仓数据身份、缓存和证据 | 算法已集中；不改变现有身份摘要 |
| 文本/字节摘要 | codec/json.py:text_digest/byte_digest | 编译/源码及历史资料消费者 | 保持现有身份含义；审阅后决定不新增无消费者的文件协议 |
| 历史扫描资料校验 | tools/tileops_scan_r0.py、build_tileops_scan_candidate_r1.py | R0/R1 清单及测试 | 手工 raw hash/size；混合平台换行口径 |
| Phase0 fixture 清单 | tests/fixtures/vnext-phase0/manifest.json | tests/test_vnext_phase0_contracts.py | 混合换行摘要、四个悬空 artifacts 引用 |
| semantic/schema 不变量 | contracts/schema/validation.py | 结构解码与图构造边界 | 非法 expression 引用/环需先拒绝，再运行查询 |
| 数据流和 workload | contracts/semantics/、work/、source/ | model/semantics、queries、work、graph | 此轮不改变解析/计量语义 |
| runtime 数据 | contracts/runtime/ 与 runtime/src/tilesight_tilelang_runtime/contracts.py | runtime import/diagnose/joint/report | 盘点跨层引用；不重复定义模型字段，不改变观测值或反馈策略 |

兼容 facade（public_contracts、lowering/cache、models 等）可以继续导出权威类型；导出不是第二份定义。测试替身必须满足实际输入合同，不能由生产代码普遍忽略缺失字段来照顾过时替身。

## 实施后的职责

- `cache/shared.py` 管理共享缓存参数与遍历身份；当前内部遍历增加坐标绑定，正式 source 分析继续消费完整内部证据。
- `cache/legacy.py` 只管理冻结 v1 离线报告的明确投影。不承接正式成本路径；非空坐标不能转成旧格式。
- `results/timing.py` 唯一定义 `PeriodicEstimate`，原导入位置转发同一个类。
- `codec/json.py` 仍管理内容摘要；格式化 JSON 的 LF/CRLF 不影响读回内容。源码及二进制身份摘要不变。
- 旧 R0/R1 扫描发布工具及专属清单已退役；现行 provider、显式测例 suite、身份与输出完整性测试保留。
- runtime 数据定义、反馈算法以及 semantic/work 计算逻辑没有在本轮重写。

具体删除范围、替代测试及独立审阅结论见 [测试处置清单](contracts-test-triage-20260920-cn.md) 和 [审阅记录](contracts-consolidation-review-20260920-cn.md)。全仓验收状态见 [阶段验证记录](../validation/contracts-consolidation-progress-20260920-cn.md)。

原始失败日志位于仓库外 `tilesight-preview-validation-20260920/`，包含本地全套、旧基线 19 项、183 重放和禁用插件的缓存报告单测。历史同名失败可查 `history-cleanup-baseline-failures.xml` 与 docs/validation/history-cleanup-20260914-cn.md。新的基线全套运行使用 183、旧 TileSight、显式 PYTHONPATH、禁用 pytest cache provider，不采 GPU 计时。
