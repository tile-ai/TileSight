# R3：线程私有标量的依赖排除合同

状态：待独立设计审阅；尚未修改实现。2026-09-21。

## 1. 可复现证据

冻结测例 `fp8-lightning-indexer` 在 R1 重建后已通过语义提取，但仍因 `VNEXT_ACCESS_ORDER_UNRESOLVED` 不完整。证据为远端 R1 checkout 的 `r1-semantic-replay/fp8-lightning-indexer/bundle.json.gz`，本地副本 `Temp/r1-fp8-bundle.json.gz`。

22 项未定访问对全部属于两个 buffer：`buffer:0013/cu_k_s_min`、`buffer:0014/cu_k_e_max`。它们由源码 `T.alloc_var` 声明，提取器将 TileLang 的 `local.var` 映射为 `scalar_state`；事实中保留 `allocation_origin=local_allocation` 及各自 storage_identity。每一对访问均处于同一个 `control:0000` 的相反分支，谓词为 `expr:0030`，是线程轴与常量的比较。中间层自动线程分区复制了这些私有状态的计算，不是两个角色共写同一块 shared memory。

现有 `SourceAccessProofs._private` 只接受 `scope == local`，因此已有的 `private_exclusion` 无法应用。与此不同，`access_frontier.py` 和 `pipeline_data.py` 已将 `scalar_state` 列为私有存储。这是语义存储类别在不同消费者之间不一致，不是 FP8 指令或 kernel 名称的问题。

## 2. 最小修复范围

为访问排除证明统一声明线程私有标量范围：`local` 和由 `local.var` 规范化得到的 `scalar_state`，且必须带 `local_allocation` 来源。首轮不自动推广到 fragment、register、unknown 或共享别名。

复用现有相反分支证明：同一条件节点、同一条件表达式、相反 arm，谓词必须通过现有纯且迭代不变检查。不能因为 actor 不同就排除依赖，不能把 shared 的分支互斥当作跨线程互斥。既有读写前沿和版本顺序保持不变。

`_private` 同时被 `_reaching_store` 使用。本轮明确解耦：新增仅供分支排除的存储资格查询，原 `_private` 及 reaching-store 的 local 支持域不变。新增 scalar_state 路径必须具有 local_allocation、有效 storage_identity，且不存在同 storage_identity 的其他 buffer view；信息缺失或有别名均拒绝。后者有单独的等价守卫方案，不能以改一个集合的形式隐含放开另一项证明。

不修改 allocator、不改 buffer 的事实 scope、不删诊断或依赖检查、不根据 buffer 名称或 kernel 类别选择路径，不引入 device 指令关联。

## 3. 验证

正例：同一线程分区相反分支中的 `local.var` 初始化和更新不互相依赖；原 local 私有变量行为不回退；同一分支内写后读依赖仍保留。保留 scalar_state 的 workload 数量和输入依赖，不将其操作整体删除。

现有 `test_source_dependency_closure.py` 明确将 scalar_state 作为尚不支持的反例。本轮是带来源约束的能力扩展，必须新增真实 TileLang local.var → scalar_state 提取集成测试，以及未证明来源仍拒绝的测试；不能只改旧 expected。原 reaching-store 对 scalar_state 的拒绝亦须保留测试。

反例：shared/global/unknown 存储仍不能因线程分区排除；缺少本地分配来源仍不排除；动态数据谓词、随循环改变的谓词、不同或不能证明一致的守卫仍不排除；别名引入共享存储时不能使用私有证明。涉及同 storage_identity 的别名，若当前规范不能证明一致私有，保守拒绝。

真实测例先仅从保存的语义事实重新解析依赖，验证原 22 项误判消失，同时操作、访问、工作量源事实不变；若有后续 blocker，单独记录，不把图完整写成 latency 成功。随后走一次正式准备及模型入口，限时并逐阶段记录，不修改新遇到的其他问题。

回归覆盖现有访问关系、线程分区、状态/依赖测试；与 shared-expert 等价守卫小组共用一次 GEMM/GQA/GELU/Sum 正式回归，不重复全仓或 NCU/CUPTI。四代表无相关语义变化应保持原结果。最终独立代码审阅后才批准提交。
