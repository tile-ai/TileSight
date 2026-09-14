# 联合路径：完整 kernel 计数到每轮访存量

## 实际问题

新采集的 8192³ GEMM：纯模型 2.672 ms，NCU 约 2.402 ms，初次联合结果却为 228.043 ms。缓存证据的 `request_count=4096` 是一轮的 CTA 请求数，不包含 128 轮。原绑定器把整个 kernel 的计数除以 4096 后交给每轮 Phase，后端再执行 128 轮，放大了访存需求。仅验证分配字节总量守恒不能发现这一错误。

## 修正边界

仅修改显式传入 runtime 观测时的需求绑定；纯模型的 cache 预测、每次访问字节、原始请求数及 TileSight 成本公式不变。

复用已有 `CacheAccessBinding` 的 `semantic_placement`、`modeled_occurrence_scope` 和 `inner_expansion_factor_for_kernel_report`，与语义树祖先循环及 multiplicity ledger 相互核验：

- 一轮请求数必须等于显式观测的 CTA 总数，且每个 Phase occurrence 只有一次缓存事件。
- 只有 `periodic_iteration` 所属循环额外乘入；`work` 已计入 workload，`work_grid` 已计入 CTA 数，`predicate` 只是槽位选择，不重复计数。
- 循环内访问乘确切轮数；循环外加载、写回保持一次。一个 Phase 内各访问必须属于相同的完整执行次数范围。
- 条件处理复用源层常量求值、完整线程坐标证明和已注册的参数化槽位选择证明。不基于 kernel 名称，也不以“分支结构被忽略”作为执行次数证据。多个线程条件取交集。
- 独立 access predicate 只接受确切 true；未知、false 明确不采用。其他未知条件、无对应 cache binding、非均匀/有限/persistent 外部次数暂不回灌，保留原因供后续步骤处理。

同一个完整次数同时用于两个地方：

```text
分配权重 = 模型每次访问字节 × 完整 kernel 中该访问的执行次数
回灌每次访问字节 = 分配给该访问的 kernel 字节 / 同一执行次数
```

结果记录原缓存请求数、CTA 基数、时间倍数、完整次数、缓存绑定及循环/分支证明。原始 NCU 计数和失败实验不覆盖。

## 验证和审阅

CPU 测试检查 inner 与 epilogue 不同次数、混合读集合权重、Work 不重复、错误绑定/范围拒绝、独立访问谓词，以及真实线程/槽位结构；新 GEMM 联合调用检查 actual TileSight memory 输入与解释一致。GQA/Sum/GELU 同时回归。未采用的观测不能标成已修正模型。

独立 session `runtime_periodic_occurrence_design_review` 审阅方案并核对真实 GEMM 结构；代码初审指出独立 access predicate 遗漏，现已增加明确检查及反例。最终验收记录单独发布。

## 采集入口的相关修正

GQA 的 buffer shape 保留符号长度，driver 必须通过现有 source dimension resolver 和显式 factory 参数取得确切分配形状；不应改变原始 IR。只接受能解析为正整数的 buffer 参数，未知 scalar ABI 明确失败。

测例显式声明 `runtime_compile_options`（`pass_configs` 和有序 `compile_flags`）。driver 在编译前核验规格/选项，request 与 receipt 对齐实际输入 shape/dtype、编译选项及其文件摘要。若 PrimFunc 另含隐藏编译属性，当前 driver 拒绝，不声称已还原有效配置。数值正确性验证仍是独立事项，零输入性能采集不冒充正确性测试。

该入口合同已经独立 `runtime_cross_process_identity_review` 设计和代码审阅通过。跨进程源身份规则见[单独说明](runtime-source-identity-v2-20260914-cn.md)。
