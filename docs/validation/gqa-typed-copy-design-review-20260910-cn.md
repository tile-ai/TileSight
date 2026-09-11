# Typed copy 数值转换补齐：独立设计审阅

日期：2026-09-10。独立 session：`review_gqa_stage1_design`。

审阅对象：[修改方案](../gqa-underestimate-typed-copy-correction-plan-cn.md)，并交叉检查
[成本与 grid 诊断](gqa-cost-grid-diagnostic-audit-20260910-cn.md)、当前 `lowering/work.py`、
`backends/tilesight_h200/operation_costs.py` 及本地固定版本 `TileSight_author` 的官方 ops 接口。
本次只读代码，不修改产品实现，不运行 CUPTI，不调整 grid 或驻留策略。

## 结论

**DESIGN PASS：本轮修订已明确三个核心合同及最终边界，可进入实施。**

首轮要求保留在下文，作为修订依据，不表示仍有阻断项。复审已核对：

| 要求 | 最终方案 | 状态 |
|---|---|---|
| issue dtype 与 proxy | 固定目标 dtype；官方 generic CUDA proxy；phase confidence 明确 low；原 pointwise semantic FLOP 历史口径暂不扩大修改 | 关闭 |
| 中心属性与乘数 | transfer_contracts 的版本化 tl.work.copy_conversion；base_elements×execution_multiplier 派生最终数；_with_execution_count 唯一乘入；禁止再乘 official_repetitions | 关闭 |
| typed-copy 与访问证明 | 两端 access IDs、真实逻辑元素关系、独立字节数验证；不借 peer shape 补值伪证明；仅纯 dtype 别名 | 关闭 |
| 零轮与实际接线 | 零轮不生成空资源 complete Timing；既有多资源 owner 保持；公开入口和冻结输入验证 | 关闭 |

本次验收不要求改 grid/residency、改变模型频率或达到10%误差；实现审阅只需验证本方案承诺的
转换语义、元素量、唯一成本归属、官方绑定证据和回归结果。

不同 dtype 的 typed copy 确实存在计算成本遗漏：当前 transfer 的 Work.flops=0，
compute binder 对 transfer 一律返回 None。访存端正常保留两侧 dtype 和字节数，
所以应该新增同一语义操作的 conversion 工作，不应按 GQA 类型或总耗时补一个常数。

不需要建立新的 cost model；官方 ScalarWorkSpec 已能分离 semantic FLOPs 与 issue-equivalent work。
不需要改 graph 拓扑、拆影子 phase 或改变当前 OpGroup 组合规则。

## 1. 必须明确：选择哪个 issue dtype，如何表达 proxy

方案目前写“与现有表达式 cast 一致”，但没有冻结选择，且诊断探针用的是源 FP32。
实际现有流程是：

- `lowering/work.py` 的表达式统计记录 cast **结果表达式 dtype**；
- `operation_costs.py` pointwise 分支以这个 dtype 创建 ScalarWorkSpec；
- 官方 `ops/throughput.py` 实际按 engine/dtype 选 capacity，不按 dtype pair 或 cast opcode 标定。

最小建议：**typed-copy cast 的 issue dtype 采用目标 dtype，再走现有集中 dtype projection**。
这样无需更改所有既有 pointwise 时序模型。可以采用其他政策，但必须在实施前明文确定，
不能将源 dtype 和目标 dtype 两种写法都称为“沿用相同政策”。

FP32→FP16 时，若采用此建议，capacity 来源应为官方 `arch.fp16_cuda_core_flops`，
而不是诊断示例的 `arch.fp32_cuda_core_flops`。两者当前数值接近，但政策与证据必须准确。
`operand.storage_dtype=FP32`、`result.storage_dtype=FP16` 仍分别保留，不随 issue dtype 改写。

同时冻结：

- typed cast 的 semantic FLOPs=0，issue weight=1；Work 的 transfer flops 保持0。
- `generic_cuda_cast_proxy`（或等价集中政策标识）进入结构化证据。
- `fallback=none` 原样记录为官方选表结果，但不能让现有 `_phase_timing` 因 fallback=none
  自动输出高置信。proxy 适用性应显式反映在 confidence/provenance 中。
- 现有 pointwise cast 的 semantic FLOPs 目前按1计，与这个新政策并不完全一致。
  本轮可以只保持 issue dtype/issue count 一致而不扩大修改数学 FLOP 报告，
  但须明确这一范围，不能声称两条路径所有语义字段已统一。

## 2. 必须明确：转换数量在哪一步乘，以及中心属性合同

已有乘数链的实际代码不是自动乘所有 attrs：

- `_with_execution_count` 对 transfer 目前只乘 Work.flops、Work.bytes 和 access footprint。
- pointwise 有专门的 logical_elements 乘法；contraction/reduction 使用 official_repetitions。
- 官方 `_bind_operation` 又会消费 official_repetitions。

因此“沿用已有 Work 乘数”还不足以保证转换数正确。否则容易出现整体CTA路径只计一次，
或者有限实例路径又重复乘循环次数。

最小建议合同：

1. 在一个集中定义/验证的 conversion 属性中记录 source_dtype、destination_dtype、
   logical_elements、source_access_id、destination_access_id；可采用一个小型 helper，
   不必扩展顶层 WorkFamily 或 graph schema。
2. `_transfer` 产生单次 typed copy 的基础元素数；`_with_execution_count` 对这个
   logical_elements 按实际 Work-owned axes **恰好乘一次**。
3. 官方 binder 直接消费最终 logical_elements，transfer conversion 不再乘第二份
   official_repetitions。外部已展开的循环轴仍由现有 domain ownership 排除。
4. WorkEvidence 保留基础元素数和乘数依据，来源 access byte counts 独立保留。
5. 零轮对应0次 conversion，不能被构造成含零服务但 status complete 的空 resource Timing；
   继续使用已有零工作处理，而不是调用 max(empty resources)。

验证至少包含：8192个元素单次cast、63轮整体Work、相同63个外部实例逐次Work、0轮，
前两种总计与逐实例汇总应一致。不能额外乘consumer数或128线程。

中心属性的名字可以由作者选，但必须只有一个定义/读取/验证入口，且 JSON 冻结与回读后
不能丢失或重复应用其乘数状态。

## 3. 必须明确：cast 证明不能来自 footprint 的补值

`_access_footprint` 会对不明确的 copy/memory footprint 使用 domain 或 peer tile witness，
甚至把未求出的源/目的元素量补成另一侧的已知值。这是现有访问估计策略，
不能直接用这个已经补齐的结果反过来证明“源、目的元素天然一一对应”。

最小规则：

- 只有已登记的 typed numeric-copy 语义才产生 conversion descriptor。
  任意 `memory` 操作、reinterpret 或仅仅不同 dtype 的两个 access，不能自动成为数值转换。
- 源和目的使用各自的逻辑区域及 typed copy/domain 合同证明相同元素数和复制对应关系；
  不要求解析所有复杂别名或物理访存冲突。
- 两侧 rank 不同但已有 logical reshape/copy 对应合同可以支持；仅元素总数相等、
  而 broadcast/多源对应关系未知时不应据此断言转换映射完整。
- 量或对应关系无法证明时，compute incomplete，同时保留已有 access facet；
  不把 peer footprint witness 或 max(bytes)/目标字节宽度当成转换计数证明。
- **纯 dtype 别名规范化不能复用 issue-equivalent projection。**
  例如 float32/fp32 可作为拼写别名；int8/int32、BF16/FP16不能因为后端共享某个 issue class
  就被认定为同 dtype copy。storage 语义与 capacity alias 分层。

补测试覆盖：同dtype及纯别名不新增cost、真正不同dtype产生cast、相同字节宽度但类型不同、
未知对应关系保留access且拒绝complete compute。无需扩展到全仓 dtype 分类学。

## 已认可、不必扩大本轮的部分

- conversion 与原始访存在同一个 semantic operation / phase 上组合，源事实不会被拆散。
- fragment→fragment 只有CUDA proxy；fragment→shared 同时保留CUDA转换与SMEM服务，
  原始访问字节数不能再次被compute binder收费。
- 同资源唯一 owner，不新增硬件常数，不根据 CUPTI 选择 issue dtype 或吞吐折扣。
- 官方 ElementwiseOpSpec 可用一维 `(logical_elements,)` 表达本次标量转换工作，
  原始rank和访问形状继续保留在semantic/access证据中，不必为后端虚构broadcast。
- 使用官方 throughput 算出的 service，再按既有 per-SM 比例和 OpGroup 规则组合；
  不把generic throughput当作独立转换指令 latency 的实测值。
- 不以10%误差作为typed-copy修复成功的要求。当前resource_bound与构造性驻留排程、
  频率及occupancy属于后续独立问题，本轮不捆绑修改。
- 三个GQA冻结输入、至少8192公开入口以及已有GEMM/Attention/elementwise/reduction回归足够。
  无需重复全仓扫描或同条件CUPTI采样。

## 复审条件

issue dtype/证据政策、中心 conversion 数量与唯一乘数owner、typed-copy证明边界均已补齐，
复审通过，可以进入实现。以上都是现有路径上的小型合同补充，不要求重构整套 cost 架构。
