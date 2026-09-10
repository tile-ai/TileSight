# 第 4 步官方成本与正式入口：独立设计审阅

日期：2026-09-10。独立 session：`review_gqa_stage4_design`。

审阅对象：[第 4 步设计 v0.1](../gqa-pipeline-stage4-cost-entry-plan-cn.md)。

结论：**DESIGN PASS，可以按计划实施。** 未发现需要改变总体方案的阻断项。
这不是代码验收，也不是新 GQA 的延迟验收；第 4 步实现与正式成本尚未在本审阅中运行。

## 1. 审阅范围

阅读第 4 步完整设计、第 3 步独立代码审阅；核对当前 `project_source_work`、
`_combine_phase_timing`、既有 native 装配方式，以及固定官方 TileSight
`48e4158459bee5df830ae4ab7dda541edaa3dc4d` 的以下实现：

- `tilesight_new_api/native_executor.py`：`_evaluate_phase`、`_resident_group_bound`、
  `model_native`、资源服务合计、完整 wave 与 tail 的处理。
- 官方 frontend 和 `PhaseRegion` 静态 Timing 入口。
- 现有 adapter 的每资源 owner 检查与官方 `OpGroup` 合并。

未修改产品代码，未运行 kernel、CUPTI、定标或全仓扫描，未读取 kernel CUDA/PTX/SASS/二进制。

## 2. CTA 完成摘要可以直接交给官方 grid 模型

独立 Python 进程实际调用固定官方接口，构造如下合成输入：

| 输入 | 数值 |
|---|---:|
| 单个有限 CTA 的完成时间 | 10 µs |
| 该 CTA 的 tensor 服务总量 | 6 µs |
| 该 CTA 的 CUDA 服务总量 | 3 µs |
| SM 数 | 2 |
| 配置驻留 CTA/SM | 2 |
| 总 CTA 数 | 9 |
| launch / host dispatch | 0 / 0 |

通过 `frontend.Kernel.launch` 建立 grid，在 `iterations=1` 的 frontend 容器中登记一个
`Work.opaque("finite_cta_summary")`、明确静态 `Timing` 的摘要 phase。
交给 native 的 region 是 `PhaseRegion(summary)`，不带 `PeriodicAxisIR`，因此不会再运行
一次周期搜索。`Work.opaque` 在这里只表示已经计算完毕的层级摘要，不是未知语义成本的猜测。

官方实际返回：

- 完整 resident group：12 µs。
- 两个完整 wave，加一个单 CTA tail；tail 为 10 µs。
- kernel body：34 µs。
- 资源服务总量仍为 tensor 6 µs、CUDA 3 µs。
- `spatial_scope = resident_group_resource_bound_nonconstructive`。

该结果与官方实现 `max(单 CTA 完成时间, residency × 各资源服务总量的最大值)` 及 wave 组合一致。
因此设计第 5.2 节是可执行的层级组合，不需要复制官方公式，也不是把原有限 DAG 串行求和。

这些数字仅是验证接口的合成示例，不是 H200/GQA 预测结果。

## 3. 设计边界核对

### 工作量与 Timing

同一 `SourceWork` 交给计算与访存 binder，外部展开时间轴只排除一次，空间元素数仍在 workload 中，
是正确的所有权边界。一次异步调用的 start/done 只能引用同一成本，不能分别收费。
`_combine_phase_timing` 已检查重复资源 owner，并通过官方 `OpGroup` 组合；本步无需新建成本公式。

但是，能传入 `externally_iterated_axis_ids` 不等于已经证明计数正确：实施 gate 必须保留单次
workload、实例次数、合计 workload 三者的核对记录，并覆盖 prologue/mainloop/epilogue
不同静态操作。不能仅用最终延迟接近作为计数证明。

### 16 个元数据项

设计没有预先把它们判为零成本，明确要求无遗漏 workload、成本投影完成且最终 Timing 严格为零，
这是合理的闭合条件。若实际官方绑定发现某项有非零工作量，应回到它的源事实/实例归属修正，
不能加针对这 16 个 ID 的过滤器。这个风险属于实施时应真实暴露的问题，不阻塞当前设计。

### 周期与有限边界

沿用已审阅的官方周期与 finite helper，保留所有真实入口和尾部实例，符合第 3 步的证明范围。
最优/最差 II witness 的有限时间需要分别计算和排序；搜索不完整时不能把所见最大值称为全部
合法流水的严格最坏界。首个完整重复窗口的完成锚点明确不等同于首个输出 tile，表述正确。

### 空间组合

统一使用源层 threads/warps/shared 容量和设备上限推得驻留界，无需分类 kernel。
唯一 shared 声明容量求和的含义已清楚限定为源配置估计，不伪称等于 lowering 后的实际占用。
寄存器限制未计入、尾波未重绑定带宽、非均匀 CTA 首轮不支持均须与数值一起报告。
旧 native 的 1 CTA/SM 不在本步静默迁移，符合冻结回归约束。

## 4. 实施时必须保留的明确约束

以下是通过设计的具体落地条件，不要求另加一个扩大范围的阶段：

1. 摘要装配显式设置 `wave_policy="native"`、`cost_source="phase_timing"`、
   `multi_cta_policy="resource_bound"`、launch/host 均为零。不要依赖默认值未来不变。
   特别是 `legacy_calibrated` 会使用 region.first_s 的额外 head penalty，不适用于此摘要。
2. 官方单摘要 region 会称自身为 `bound_phase` / `exact_static_or_oracle`，也会产生摘要级
   resource trace 和 liveness 结果。这些只说明摘要的绑定及登记情况，不能冒充原有限流水的
   phase 时间线、真实 shared liveness 或原始 cache 证明。正式输出以原始流水证明、原 Timing、
   源驻留估计为依据，摘要记录仅用于 grid；不要把其“未连接 cache”字段覆盖已有 binder 证据。
3. 对每个候选单独核对：摘要 latency 等于其官方 finite makespan，摘要资源总量等于全部实际
   工作实例的原 Timing 合计，owner 没有重复；摘要引用完整有限图、witness 和 Timing 身份。
   增加上述 9 CTA 合成场景或等价测试，覆盖 tail 与资源服务不丢失。
4. 周期同源实例除了 Timing 数值一致，还要比较源 workload、次数归属和官方成本上下文。
   选择 CTA0 的过程也必须记录；未知次数/工作量是否跨 CTA 不变时，不得假设 uniform。
5. 正式入口的反例测试应覆盖：成本不完整、metadata 非零、输入/投影身份失配、非均匀 CTA。
   它们不能绕到旧 serial 路径或专用 FA3 完整模型返回一个看似成功的数值。
6. 本步真实 8192/16384 与五例冻结回归执行后，再由新的独立 session 审查代码和发布结果。
   本审阅的合成接口探针不能替代这些验收。

## 5. 结论

同意采用“原有限 DAG 的官方结果 → 可追溯 CTA 摘要 → 官方 native grid”方式。
它保留既有 DAG 计算，避免重复周期搜索，职责和资源粒度也与官方 resident resource bound 一致。
关键限制已经在设计中公开：单 CTA 有限构造与跨 CTA 非构造资源界不能混为同一精度承诺。
无需为进入实施增加自建 cost model、机器指令解析或全仓性能测试。

## 6. 实施中补充：源拓扑候选顺序（独立复核通过）

补充结论：**DESIGN PASS**。允许把源有限图导出的确定性资源顺序作为
`ResourceOrderCandidate` 传给官方 `schedule_periodic_dag(extra_orderings=...)`。
这不是将候选写成 `fixed_resource_orders`，也不是在搜索失败后自行返回串行时间。

独立阅读 `tools/inspect_source_pipeline_orders.py` 与固定官方 `periodic_schedule.py`。
官方 `ResourceOrderCandidate` 的公开说明本身就允许 source template / projected topological order；
`extra_orderings` 在内部搜索之后解析资源用户、合并固定顺序、去重，再调用同一个
`_evaluate_ordering`，依赖、token、资源约束均未跳过。

独立使用 `stage4-cost-no-trace/costs.json` 重跑该只读候选探针，得到：

- 组合周期 II：`1.8811257964115952e-6 s`，每组合周期仍为 2 个逻辑轮。
- 资源用户：CUDA 24、tensor 8、SFU 8、SMEM 12、DDR/L2/L1.5 各 4。
- 输出：`artifacts/gqa-dense-ws-20260910/stage4-source-order-review.json`。

随后独立重建同一个官方 DAG，直接调用 `schedule_periodic_dag`，配置
`strategy="beam", beam_width=4, max_orders_per_resource=8`，并传入上述候选。
实际返回 best/worst 均为上述 II，`search_complete=False`，`orderings_explored=9`，
`infeasible_orderings=8`。证明该候选能通过正式搜索扩展入口，而不仅能由单独 evaluator 返回数值。
这是当前官方成本快照的周期接口复核，不是完整 GQA 正式入口或 kernel latency gate。

正式实现应满足：

1. 候选仅由已验证的有限 projection 和同一内部窗口的代表实例形成；统一确定性拓扑 tie-break，
   校验每个周期节点唯一代表、每资源用户恰好一次。不得用 kernel 名称、phase ID 常数或成本阈值选顺序。
2. 生成候选时对事件端点的简化只影响候选排序，不得修改正式 DAG 的 start/done、距离、token 或 Timing。
   拓扑排序只产生建议，不能作为周期可行性证明；可行性仍完全交给官方检查。
3. 总是把它作为显式候选集合的一部分，保留原搜索配置、资源顺序、生成方法、代表窗口及输入身份。
   官方 envelope 未携带候选的完整 source/label，因此 adapter 必须自己保存提交记录，不能假定这些字段
   会自动出现在输出中。候选全部失败时仍明确失败。
4. 该例只有一个可行候选，因此 best=worst 仅表示“本次已找到的候选端点相同”，绝不是所有合法流水
   必须有相同 II，也不是硬件可达性的证明。报告保留有限搜索范围。
5. 周期可行后仍必须通过第 3 步的有限资源顺序提升和首尾完成验证；不得将这一 II 直接乘次数充当完整时间。

加入无合法候选、重复/遗漏资源用户、确定性生成与不修改 DAG/Timing 的合同测试即可；
无需因此增加另一个算法或模型阶段。带 faulthandler 的 Windows 探针提前退出不作为通过证据，
本复核只消费正常进程留下的完整成本快照。

## 7. 实施中补充：正式文件入口的包导入根目录（独立复核通过）

补充结论：**DESIGN PASS**。在 `profile_source_file` 新增可选关键字 `source_root`，
原样传给已有 `KernelEntry.source_root`，默认 `None` 保持不变。

独立核对发现当前正式 source profile 入口确实漏传此字段。已有 `entry._load_module`
根据文件父目录相对 `source_root` 的路径生成包名，再由 importlib 设置模块的 package；
仅向 `sys.path` 加目录不能替代这一过程。已有 `resolve_kernel_entry` 负责根目录的
expanduser/resolve 和统一加载错误边界，本步应直接复用，不增设另一套 TileOps 专用加载器。

独立执行既有合同测试 `tests/test_entry.py::...source_root_supports_package_relative_imports`：
**1 passed**。这证明底层加载器已具有包相对导入能力；不代表新的公开参数已经实施或真实 GQA
入口已经通过。

落地要求：

- 参数说明明确这是 kernel Python 包的导入根，示例为 `TileOPs/src`；
  `tilesight_source_root` 是官方后端 checkout，两者不能混用。
- 只转发显式输入，不查文件名、kernel family 或自动猜测 repo 目录；旧默认加载行为不变。
- 增加公开入口 forwarding 测试，使用不同的 kernel source root 和 TileSight source root，
  检查两者到达各自接口；继续复用底层相对导入合同测试。
- 183 真实测例必须调用原始 Python 文件和 `get_tir`，记录所用 source root 与输入身份；
  不用复制删除 import 的临时 kernel 来替代这个入口验收。

跨不同 checkout 的 Python package 缓存隔离属于已知加载器扩展问题，不在本次最小转发中
顺便重写；真实验收使用独立进程，不能宣称该参数提供了通用沙箱或完整导入隔离。

## 8. 实施中补充：通过已注册身份提供符号 shape 值（独立复核通过）

补充结论：**DESIGN PASS**。允许 `input_values` 为已经注册的唯一外部 shape 身份提供
非负 exact int，不需要把这种符号伪装成 PrimFunc scalar parameter。

独立检查 `external_scalar_registry`、`parse_input_values` 和 `WorkloadValueResolver`：
registry 已统一登记 `("parameter", index)` 与 `("shape", parameter_index, dimension)`，
resolver 也已经按此身份查询值；但 parser 的 scalar 分支只接受 root `scalar_parameters` 中的名字。
独立最小复现得到 registry `extent → {("shape", 0, 0)}`，resolver 使用现有 parameter 字典可解析
`8192`，公开 `input_values={"extent": 8192}` 却被 parser 拒绝为 `SOURCE_INPUT_INVALID`。
因此这是同一个外部身份注册表在公开输入边界没有完整使用，不是 GQA 特有的语义解释需求。

实施约束：

1. 仅在不存在同名 tensor 参数、registry 中恰好一个身份且身份种类为 `shape` 时走新增分支。
   值要求 `type(value) is int` 且非负；bool、float、负值和与已有绑定冲突的值都拒绝。
   0 可以进入 shape 绑定，后续 workload/launch 合法性仍由原流程检查，不假装一定能产生有效 kernel。
2. 显式输入的同名多身份检查应在 scalar/shape 分支之前执行。特别是 scalar parameter 与 shape
   共用同一名字时，不能先被已有 `scalar_names` 分支接受而绕过 registry 歧义检查。
3. 保留后面的 tensor shape 与 scalar binding 一致性检查。显式 shape 数字不覆盖另一个已提供
   tensor 的真实 shape；同名 shape/tensor、不同已注册身份的同名变量、未知名字仍明确报错。
4. 解释记录包含原始名字、canonical external identity 和值，后续复用同一 resolver 与 quantity
   analysis。不得直接修改循环次数、按 `seq_len` 名字猜测或绕过需求解析。
5. 定向测试覆盖合法 shape 值、不合法类型/负值、scalar-shape 歧义、shape-tensor 名称冲突、
   输入值与 tensor shape/已有绑定冲突、未知名，以及 resolver 实际读到同一身份的值。
   正式 183 原文件场景通过后才算该入口链路闭合。

此改动不要求新的输入数据语言，也不扩大为任意内部变量赋值；仅补齐现有外部身份合同的公开入口。
