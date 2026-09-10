# 源码工作量计数修正：独立代码审阅

日期：2026-09-10。范围：[修正方案](../source-work-count-correction-plan-cn.md) v0.2。

## 结论

**CODE PASS。** 代码复核确认 Work → 逐 access cache 输入 → 官方资源 service → Timing 的正式消费链成立。
审阅中发现并要求修复线程归约固有轴被再次乘入、cache 遍历再次展开已折叠 Work 次数两个问题。
两项修复均已复核，定向回归通过，未发现剩余阻断项。
这是代码审阅结论；完整实施验收仍需汇总最终 CPU 重放和打包验证，
`selected-r1` 中 GEMV 的 latency 不是最终结果。

本审阅没有修改实现、调节参数、运行全仓测试或启动 GPU/CUPTI 扫描。
比较基准是 `artifacts/source-count-correction-20260910/before-src-tests.tar.gz` 的精确 src/tests，
没有把已有 dirty 工作树相对 HEAD 的全部差异当成本轮修改。

## 正式链路核查

1. `backends/tilesight_h200/memory_costs.py::_phase_access_work` 从实际
   `SourceWorkProjection.interpreted_operations` 的 `AccessProjectionSet.access_footprints`
   按 `operation.access_ids` 原始顺序生成输入；检查条数以及 access kind/scope/dtype，
   没有按 buffer 名称聚合后分摊。未启用操作传显式 0，未解析数量保留 `None`。
2. `bind_source_memory_costs(cache_policy="auto")` 正式构造请求时同时传递
   `source_work.multiplicity` 和 `phase_access_work`。请求检查 access/operation/phase 所属关系、
   唯一 access ID，并将数量及账本纳入 digest。
3. generic cache 路径直接使用逐 access bytes，跳过旧 domain/periodic 倍数重建。
   regular contraction 路径先核对几何 payload 与 Work 数量，不能吻合时转 generic。
   缺失或未知的 source 数量使 cache 投影 incomplete，不会在 generic 内静默回到旧域推导。
   后端已有 streaming fallback 消费的仍是同一份 Work footprint。
4. shared service 与 streaming service 均消费已乘次数的 access facet。
   原始索引事实没有因移除有限循环 payload 倍数而删除。
5. `TileLangSemanticInterpreter` 在基础解释之外按语义 region 祖先补 Work 内执行轴；
   已在逻辑域或 lifted ownership 中的普通轴排除。typed shape 保留，bytes/FLOPs 同步乘次数。
   pointwise 的 logical elements/histogram 已计次数，官方 binder 不另乘该次数。
6. contraction/reduction 用 `tl.work.official_repetitions` 累加同一个官方 workload 的
   count、FLOPs 和 service。`_phase_timing` 实际按这些 binding 的 `per_sm_service_s`
   聚合资源并构造官方 `Timing`，因此修正不只停留在展示字段。
7. 提取器按 TVM Var 身份在词法作用域内写 `FactSource.details.bound_axis_fact_id`，
   `SemanticValueIndex.bound_axis_ids` 沿表达式/定义引用解析；新线程计数不按显示名称匹配。

## 发现的必要修正及处置

初版 `_with_execution_count` 仅用 `domain.axis_ids - enclosing_ids` 判断 collective。
`tirx.tvm_thread_allreduce` 可没有独立 domain，基础解释却已按线程归约轴形成固有 shape。
因此该轴会再次被当成标量线程执行倍数。

审阅最小复现：32 线程归约的基础 shape 为 `(32,)`、FLOPs 为 31，包装后错误成为 992，
且 `official_repetitions=32`。实施者核对真实 GEMV，确认其 32 个 tk 线程、8 个 tn 组被初版
计成 `31 × 256 = 7936`；正确计数是 `31 × 8 = 248`。

当前修正由归约 arg4 的稳定轴身份记录 `tl.work.intrinsic_execution_axis_ids`，
包装层排除已由归约消费的 tk 轴，只将独立 tn 组计入额外次数；无 domain 的 typed
transfer/contraction/reduction 也按其操作语义识别 collective。该方式没有添加 kernel family 路由。
同时补齐 reduction 的 combine/finalize 计数字段，使其随外层重复与 FLOPs 一致。

第二个问题位于 generic cache 的 `inner_iterations`：逐 access payload 虽已消费 Work，
遍历仍无条件从原 graph periodic annotation 读取次数。最小复现使用现有
`_periodic_pointwise_cache_bundle`：k=64、账本 owner=work、折叠 payload=4×64=256 bytes，
cache 仍产生 `inner_iterations=64` 和 report expansion=64。最终 memory phase 会除以请求数，
因此不是 phase bytes 又乘 64，而是 cache 遍历、总请求数/流量及复用模拟多展开了一层。
实施者确认正式 auto 路径可达。已复核修正：source 请求按同一份账本决定 cache periodic 展开，
只有 selected periodic 轴全部仍由 periodic 层拥有时才沿用 graph 次数；Work/其他外层拥有时 inner=1，
混合 periodic 与其他 owner 显式拒绝该投影。该修正不要求模拟 finite 地址序列。

## 证据与验收边界

已有新增合同测试检查 typed copy/MMA 的 16 次 Work 重复、shape 保持、cache 显式 payload
1/3/9/64/512、缺失 payload 不重建，以及 32×8 线程域和 parallel tile 的区分；
官方 MMA binder 测试检查重复后的数量和 service。审阅者在最终两项修正后独立运行
`PYTHONPATH=src python -m pytest tests/test_source_work_counts.py -q`，结果 **8 passed, 1 skipped**；
跳过项是当前进程未配置固定官方 TileSight root 的 MMA binding 测试，不能把跳过当成通过。
归约已锁定 248 和固有 shape 32；cache 折叠用例已锁定 payload=256 且 inner=1。

独立读取 `selected-r1/progress.json` 及各 case 的 `reference.json`，确认 11 个重算均 complete，
其中 GEMM、GQA、ReLU、Reduce 的总 latency 与冻结基线数值严格一致。
这项检查只说明已有 r1 控制样例结果，没有把它扩张为对最终源码全部 Work/Timing 的逐项验证。
GEMV 必须使用审阅修复后的最终重放；发布前测试、最终源码身份和 wheel 隔离安装证据由实施报告汇总。

## 非阻断 open

- finite-loop 地址推进的 cache 复用仍是 block 坐标近似，代码已写入假设；数量修正不代表实现了新复用模型。
- 复杂线程谓词仍为显式 all-active 服务上界，不声称恢复精确活跃线程人数。
- 历史语义包未记录 `bound_axis_fact_id` 时不能凭本轮修正补回词法身份；需要重新提取才能验证新的线程身份路径。
- TopK 状态递推/分支调度、少 CTA 完成时间、非线性操作类别等原问题不纳入本轮，也不以修改官方常数补偿。

上述边界没有被当成重复扫描、重构 cache 或增加另一套成本模型的理由。
