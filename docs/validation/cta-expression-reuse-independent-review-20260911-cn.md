# CTA 与表达式复用独立审查

2026-09-11。审查对象为 `experiment/cta-dependency-composition`、基线 `2357b769` 之上的实验改动，包括审查期间修复的索引副作用闭包及新增六个测试。只修改本报告；未修改主/refactor/官方仓库，未 commit/push，未重跑 GPU、全仓或昂贵 GQA。

结论：**修复后的 operation-local 表达式复用可以接受为本实验的通用、显式理想复用投影；当前无未解决的实现阻断。多 CTA 文档可以作为下一项独立正式接线变更的设计输入，但本轮不能据此宣布多 CTA 已接入或调度可达性、全仓精度已通过。**

## 实现阻断：发现一项，已修复并复验

初版 `compute_expression_graph.py` 用 `values.value_dependencies(root)` 判断整个表达式是否含未知/副作用。该遍历沿 `operand_ids`，但提取器 `semantic_extractor.py:822` 将 BufferLoad 的索引保存在 `BufferAccessFact.index_root_ids`，load 本身不带这些 operands。因而纯度判定遗漏了地址求值。

独立 CPU 反例的结构为：

```text
((F[1] + 1) + F[effect_idx]) * (F[1] + 1)
F.scope = fragment
effect_idx.expression_class = unknown
effect_idx 对应 opaque call，可能改变 F 后返回索引
```

三个 load 各有独立 access，两个普通读取索引均为同一常量；未知调用只出现在第三个 access 的 index roots。初版实际输出：

```text
value closure contains effect_idx: False
fragment reads merged despite effectful index: True
dependent adds merged despite effectful index: True
```

即映射含 `l2 -> l1`、`add2 -> add`。这违反“同一无副作用求值范围内的稳定 fragment 读取”前提，并非要求扩展复杂别名分析。反例使用的是提取器实际保存索引的形式；没有在本地 TVM 环境重建完整 TIR/profile，因此不将它夸大为已运行真实 GPU 的误差案例。

主代理随后修改 `compute_expression_graph.py:77`：纯度闭包递归访问 `values.children`，并沿每个 access 的 index/predicate roots 继续遍历；间接索引 load 也覆盖。该遍历仅用于禁止复用，**没有把地址计算加入 owned workload**。我独立复跑新增 index/predicate/indirect_index × opaque/atomic 六个反例及已有相关测试，通过。原阻断关闭。

其余已审查边界：

- 去重是每个 operation 的局部 intern 表；不按 kernel 名称、打印文本或 CUPTI 值分支，不改变源 semantic tree。
- `owned_compute_nodes` 仍先决定计费所有权；definition references 不重新计费，独立 call owner 不被绕过。definition ID 与 dtype、词法 axis ID 分别进入键；不靠变量显示名合并。
- compute 键保留 opcode、class、dtype 与操作数顺序；literal 保留 dtype 与值；不做浮点交换、重结合或 FMA 推导。
- 只允许 fragment read 以 buffer、结构化 index、predicate、region shape、enclosing axes 等事实共享；global/shared load 保留 occurrence 身份。未知/有副作用求值使整个 operation 不复用。
- 没有发现当前受支持事实中另一项可复现的错误合并。这里批准的是理想纯计算复用假设，不是证明编译器一定采用同一指令图或寄存器分配。

## 工作量与结果证据

`lowering/work.py:1083` 的正式 `_expression_histogram` 已消费 graph representatives；`_pointwise` 在实际 workload attrs 保存 policy/map/assumption。不是只在独立图展示里减少数字。正式官方成本代码仍按现有 H200 吞吐、SM 换算和默认 0.9 利用率处理，驻留修改只在诊断工具的进程内发生。

对五个 GELU JSON 的独立核对结果：

| 配置 | 完整 kernel-body µs | 计算 phase ns/CTA |
|---|---:|---:|
| occurrence，原 1 CTA | 301.0395525293619 | 922.924346 |
| occurrence，resource_bound 4 | 230.09423189444126 | 922.924346 |
| reuse，原 1 CTA | 122.63710094254161 | 206.448636 |
| reuse，resource_bound 4 | 71.43783911260152 | 206.448636 |
| reuse，resource_bound 6 | 71.23139047619047 | 206.448636 |

五份 TIR SHA256 相同，语义字段比较只有 445 个 `stable_id` 因独立进程重建而不同，其余字段相同；因此原始 bundle digest 并非逐字一致，不宜写成跨进程所有 JSON 完全相等。phase 数仍为 3、依赖为 2；load/store 各为 143.034921 ns/CTA，资源 service 的复用前后变化与文档相符。

还用保存的 GELU semantic facts 在本地当前修复版本重新构造全部 operation 图，并调用生产 `_expression_histogram`：映射逐项等于归档，最大图仍为 282 occurrences → 53 representatives；正式 histogram 为 add 11、max 2、min 2、mul 16、sub 1、两种 cast 各 1，总数 **34**。归档 occurrence 图可解释旧总数 **152**。53 包含不计 CUDA 运算的 literal/load 等节点，不能把它当成运算数。该项是 CPU facts 重算，不是再次完整 source-profile/GPU 重放。

首轮证据存在一个不足：`profile_source_primfunc` 的 payload 不直接导出完整 workload；原归档只在顶层额外保存 `semantic` 与 `expression_graphs`，另保存正式 profile timing/latency。审查期间已补齐两份小范围 `gelu-work-off-r1-review-r2.json`、`gelu-work-on-r4-review-r2.json`，追加归档为 `docs/manifests/expression-reuse-review-r2-20260911.tar.gz`，首轮归档保留。

我已检查修订脚本和新 JSON：脚本在同一 CSE 策略仍生效时，按 GELU 的 finite-region 上下文调用实际 `project_source_work`；新增 `workload` 包含 accounting dispositions、domain ownership、interpreted operations、multiplicity、phases。原/新 `expression_signature` 分别为 152/34，workload attrs 保存完整 282 项映射与 occurrence_baseline / operation_local_pure_reuse_v1 政策。两份正式 profile 时间仍为 301.0395525293619 / 71.43783911260152 µs。因而本实验的 workload 工件证据缺口已关闭；这是针对 GELU 的派生 workload 导出，不能扩大为所有可能 profile 上下文均已自动导出的保证。

CPU 测试与历史记录：

- 本次初版相关测试：`python -m pytest tests/test_compute_expression_graph.py tests/test_semantic_values.py -q`，30 passed / 9 skipped。
- 修复后同一命令：**36 passed / 9 skipped**；跳过项受本地可选 TVM/环境条件限制，不计为通过。
- 归档 `tests.log` 确实记录远端 75 passed / 7 skipped；这是历史目标集合结果，不是本次独立重跑或全仓结果。
- 修订后的 `tests-review-r2.log` 记录远端同一目标集合加六个反例为 **81 passed / 7 skipped**。本次独立本地结果仍是上列 36/9，不将远端日志误列为独立重跑。
- `regression.json` 中 GEMM、softcap Attention、elementwise+reduction、GQA 的 before/after 字典逐项相同，状态均 complete；对应时间为 2615.295347、1176.696156、2.941681、339.491146 µs。比较涵盖保存的 DAG assessment（含 digest）、semantic summary、latency、phase timings，不是保存所有 raw workload 的字节级比较。
- 回归工具确实用抛错替换 `JITImpl.compile`，以 `get_tir` 构建源。这里只审计脚本和已保存记录，未重新运行 GQA。单个 compile 入口拦截也不应表述成对系统任何潜在编译 API 的全局监控。

CUPTI 84.623 µs 是先前冻结结果，本次未独立重新采集。文档对 +44.92% 与组合后约 −15.6% 的计算正确，没有声称达到 10%。4/6 是敏感性参数，不能借 Sum 的 NCU 6 CTA 当作 GELU 实际驻留事实；更接近测量也不能证明 resource_bound 可达。

## 多 CTA 设计待办：可进入独立接线开发，未达到实现验收

补充的“系统化落点”章节已明确输入、输出和消费者，没有把待实施部分包装为现有实现。读取本地 `TileSight_author/tilesight/tilesight_new_api/native_executor.py` 的结果也支持文档的核心区别：

- `_resident_group_bound` 没有 4 的上限，计算 `max(单 CTA 完成时间, 各资源 service × residency)`；故 resource_bound 应接收统一源层容量估计，不应无条件截为 4。
- `_constructive_resident_group` 显式拒绝超过 4，且要求 `periodic_witness`、一个适用的 flat periodic macro、零 iteration offsets、匹配的 ResidentScheduleConfig 和完整资源作用域。DDR/L2 还要求 external-priced/context-bound 成本合同。**单纯 min(capacity, 4) 或换 policy 不构成可用的调度方案**；GELU 当前 serialized region 路径不能据这几行配置自动变成 constructive。
- 官方 grid 已分别处理 full waves、尾波 active slots 与 tail residency。GELU r4 保存值为 62 个 full waves、32 个尾部 CTA、tail 492.518478 ns；不是忽略尾波。但当前静态 phase Timing 不会因官方 WaveCostContext 而自动重新定价，尾波仍消费名义 per-SM service。新文档披露了这一限制，不能把它描述成已完成尾波带宽重算。

下一项接线变更必须完成的具体内容：

1. 更新并共享源层 residency context。现有 `source_pipeline_grid.py:18` 的容量计算仍用 declared shared 总和，尚未加入文档要求的每 CTA 1 KiB 保留；有限区域 `native.py:3108` 仍固定 1。两者是待接线工作的明确目标，不是本次文档声称已解决的问题。
2. 保存 source capacity 与 modeled residency 两个值，以及 threads/warps/shared/blocks、staging/carveout/固定保留假设。源层估计不是含寄存器约束的实际 occupancy；不能把 Sum NCU 6 直接回填为通用答案。
3. 复用现有官方成本与 grid 路由，明确 service 的 per-CTA/per-SM 与外部共享资源范围，防止二次乘除 SM/CTA；保证工作总量不随驻留数消失。
4. 验证单 CTA、full wave、underfilled/tail 与容量超过 4 的 resource_bound；若选择 constructive，单独满足其结构与 oracle 合同。完成限定代表案例回归后再评价精度，不凭本次诊断提前验收。

## 非阻断 open questions

- 诊断 r4/r6 JSON 的 `native_calls` 正确记了实际参数，但嵌套 adapter assumptions 仍含旧的 “one resident CTA per H200 SM”。新证据已增加 `diagnostic_context`，明确实际选项以 native_calls 为准、内层旧 assumptions 来自单 CTA 组装。诊断歧义已显式隔离；下一次正式接线仍须一起更新生产标签。这不改变已核对的数值，也不代表生产多 CTA 已实现。
- public profile payload 尚不直接带 workload reuse attrs；本实验已补独立完整 workload 工件。若未来产品需要用户直接追踪为何变化，再考虑统一 public payload 的展示归属，无需因此阻止本次实验接受。
- 外部符号缺少可用身份时采取 occurrence 保守策略，可能漏掉可复用项；跨 operation、global/shared 值共享、复杂别名、浮点变换与实际寄存器压力均属后续能力，不是继续扩大本轮硬化的理由。
- 官方 resource bound 与可构造流水的差距、源层 staging/lifetime 与尾波带宽精化仍待研究。当前残差没有形成调整官方系数或按案例打补丁的依据。

最终接受意见：接受已修复的表达式投影；接受多 CTA 系统化设计进入独立实现与限定验收，**不接受把诊断 monkeypatch、容量估计或 resource bound 称为已部署的真实多 CTA 调度**。
