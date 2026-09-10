# GQADenseWsKernel 完整流水接入计划

## 目标与范围

从官方 TileOps 的 Python kernel 文件取得高层 TIR，经过通用 semantic 与依赖解释，
把真实源码表达的异步流水送入 TileSight DAG，取得可追溯的 II、首轮/收尾时间和完整 kernel-body latency。

不按 Attention/GQA 名称分类，不调用 FA3 完整模型代替本例 DAG。
不读取 generated CUDA、PTX、SASS、二进制；不增加自建定标、吞吐折扣或新的硬件 cost model。
计算和访存服务时间继续来自 TileSight 官方 H200 数据与接口。
这里的“完整流水”指 Python/TIR 表达的调度约束，不声称恢复所有机器指令执行细节。

本计划使用 goal 模式推进。每一步均先形成明确的输入、输出、规则与验收检查，
由独立 session 审阅设计；实现后再独立审阅代码和证据。修复明确阻断问题后复审，
通过才进入下一步。刚完成的分支修复先补独立审计。
不重复全仓扫描，不把未来语言覆盖的所有反例都变成本轮阻断项。

## 固定输入

- TileOps：`7435f7411ec797075a9f08c3b6d08f41feb01071`。
- Python 文件：`src/tileops/kernels/attention/gqa_dense.py`。
- 类：`GQADenseWsKernel`；直接 builder：`_gqa_dense_ws_kernel`，单一 PrimFunc `main`。
- 首例：B=1、Hq=16、Hkv=4、D=64、float16、Sq=Sk=8192、noncausal、softcap=0、sm_scale=0.125。
- 排除 forward 的可选 RoPE 预处理，不将其计时或工作量混入本 kernel。
- TileLang：183 现有 0.1.12 源码环境；GPU 测试优先 183，必要时 101。
- TileSight：当前接入源码 `48e4158459bee5df830ae4ab7dda541edaa3dc4d`，不在本任务中隐式更新。
- 所有测试固定源码版本、特化值、动态 shape 绑定、设备假设和分析入口。

## 当前已知状态

原始 TIR 包含三个线程域、显式 TMA、异步 WGMMA、ready/free/parity、named barrier 及双缓冲索引。
分支修复后识别一个 producer、两个 consumer，phase 归属为 11/71/72，另有 18 个 generic phase。
静态图共 172 phases、260 dependencies、38 carries；periodic region 为 0，buffer capacity 未绑定，
source assessment 为 partial / unresolved_dependency_order。不能据此计算并宣称完整流水已对齐。

前置证据：

- [真实 TIR 核对](validation/gqa-dense-ws-ir-inspection-20260910-cn.md)。
- [分支修复记录](validation/sibling-thread-partition-fix-20260910-cn.md)。
- `artifacts/gqa-dense-ws-20260910/branch-fixed-final`。

## 分步实施与验收

### 第 0 步：独立审计分支修复

审阅线程集合、词法作用域、共享切片、logical actor、校验器与下游的一致性。
与修改前 src 快照对比本轮改动，避免把既有 dirty worktree 中的其他工作混入审计。

验收：

- 并列三个线程域和旧 if/else 都有定向测试，不依赖 kernel/变量显示名。
- 真实 TIR 中 producer/consumer 分区可追溯；不得凭角色名构造物理事实。
- 既有 5 个冻结测例的 TileSight 周期与完整时间输出不退化。
- 独立 session 对明确发现的阻断问题复审通过；非阻断问题记为后续项。

### 第 1 步：工作量绑定、访问范围与 phase 归属

先输出一份“原始事实 → 解释结果”台账，再设计最小通用修改。

输入：semantic variable/expression 表、buffer access 的基址/区域形状、线程域、控制条件及参数。
输出：8192 场景下启用的阶段、循环次数、访问区域关系、线程局部状态归属，以及尚未证明的依赖。

重点：

- `eff` 与两组 `nu` 来自共同的变量求值流程，不按名称绑定。
- 区分不同 actor 的 thread-local 状态、共享 buffer 的不同切片和真正共享数据。
- 解释当前 18 个 generic phase 是否属于全线程初始化、分支求值或未正确归属的控制；
  不要求所有 phase 都必须划进三个 actor。
- 不用全 buffer 名称重合代替访问区域重合，也不将无数据交换当成跨组依赖。

验收：每个 consumer 的首轮 QK/softmax、63 轮主循环、0 轮尾部循环、最后一轮 PV 都有可复算计数；
QK/PV 各总计 64 次/consumer。不存在凭变量名补值；必要的静态输入和无法证明的情况明确报告。
既有 GEMM/Attention、elementwise/reduction 的值与工作量回归保持。
台账与实现分别独立审阅。

### 第 2 步：同步与异步 completion 的通用解释

输入：TIR 控制调用身份、参数表达式、barrier 初始化、actor 参与线程、buffer 槽位和操作读写。
输出：可审计的依赖关系与缓冲复用约束。采用统一事实记录，不在 TileSight 调用前临时补特殊边。

必须分别说明：

- Q ready、K/V ready：哪些搬运完成使哪些数据可读。
- K/V free：两个 consumer 的使用均完成后，哪个槽位才可覆盖。
- modulo/parity：第几轮生产与第几轮消费、释放对应；不只按 barrier 名称匹配。
- named barrier：两组 consumer 的提交交接，以及启动通知的意义。
- WGMMA wait：提交和结果可用不是同一时刻；依据 TileLang 高层 API 语义解释待完成组，
  不把 wait 参数理解为循环距离，不按源码次序把全部完成时间串行化。

验收：原始同步调用逐项有解释去向；`paired_control_ids` 或等价的统一证据能追溯端点、距离和来源。
K/V 的 2 槽来自索引和生命周期证明；Q 的两个行切片不被误当作 2-stage pipeline。
跨 actor 的源码先后不能单独证明依赖；缺失证明不能静默变成假边。
小规模有限展开可检查前几轮的等待、释放与覆盖关系。
不要求精确建模硬件 barrier 指令耗时，任何采用的零成本同步假设明确披露。
独立审阅后继续。

### 第 3 步：周期区域与有限边界

输入：已绑定工作量、actor 局部序列、异步 completion/数据依赖、槽位复用和跨轮状态。
输出：送往 TileSight 的周期 DAG 与首轮/收尾区域，保留来源映射。

规则根据 serial 循环中的显式异步关系建立周期，不把 serial 标记本身当成串行完成顺序。
`QK[k]` 与 `PV[k−1]` 的偏移来自访问/值关系；不同 actor 局部循环对齐通过生产消费关系证明。
源码显式次序保留为约束，TileSight 只在剩余自由度中求解，而不是搜索一个违反源码的最短 II。

验收：首轮、稳态、末轮不重复计工作量；online softmax 和输出累加器 carry 归属正确；
周期 DAG 在小规模展开时与第 2 步的依赖一致；buffer credit 与跨组交接未丢失。
输入输出 JSON 可复现，独立审阅通过。

### 第 4 步：TileSight cost、完整时间与正式入口

输入：通用 semantic workload、官方 H200 capability/cache service、周期和有限区域。
输出：每 phase 的 workload / 官方 cost 来源 / Timing、DAG 排程、II、首轮和收尾、grid/wave 组合后的完整时间。

沿用正式 Python 文件入口，不能只写一份手工 GQA DAG 作为交付。
线程与 shared-memory 驻留假设使用已有统一 source-level 策略，不新增寄存器或机器码输入。
若官方接口表达力有缺口，先列明缺口和设计供独立审阅，不用专用模型输出替换通用 DAG。

验收：

- 固定 8192 首例从 Python/TIR 出发得到有限、正值、可解释的 II 和 kernel-body latency。
- 报告中的 Timing 与实际送入 TileSight 的数据一致；没有整块串行相加伪装流水分析。
- 增加 16384 长度验证工作量和周期次数；causal/softcap 变体检查语义及适用范围，
  若不支持必须明确报告，不冒充已经支持。
- 既有 GEMM、Attention/GQA、elementwise/reduction 回归不退化。
- 本 goal 不设 CUPTI 误差门槛、不进行全仓 CUPTI 扫描、不反向拟合实测。

### 第 5 步：最终独立审计和文档

独立审计所有阶段的证据链、通用性、正式入口、成本来源、流水边界、回归和局限。
审计通过后更新设计说明及使用示例，记录新 GQA 实际输出和精确测试条件。
保留修复前后证据，不覆盖旧测例结果；未经用户授权不 commit/push。

## 记录纪律

每步只跑与改动相关的检查，加必要的冻结回归；不重复扫描全仓。
不改 expected counts / 摘要来掩盖回退。图发生合理变化时说明语义原因，不把图数量固定不变作为正确性的唯一依据。
既有三个 Phase 0 失败保持单独记录；除非阻碍本目标，不在这里扩展修复范围。
独立审阅发现的未来覆盖、性能加固和非必要形式化证明进入 open questions。

## 进度

| 步骤 | 状态 |
|---|---|
| 0 分支独立审计 | PASS；见独立审阅记录 |
| 1 工作量/访问/归属 | CODE PASS；109 tests，真实 TIR/Work 检查与五例冻结数值回归通过 |
| 2 同步与 completion | CODE PASS；源事件关系闭合，120 tests 与五例冻结回归通过 |
| 3 周期与有限边界 | CODE PASS；3734 访问、2564 读取版本；132 节点/168 边两轮周期；官方合成 Timing 接口通过 |
| 4 TileSight 正式入口 | CODE PASS；8192/16384/softcap 正式文件入口通过，causal 明确范围外，五旧完整结果不变 |
| 5 最终审计 | CODE PASS；独立 34 项合同抽验、三例官方重放零差、167 源文件及 24 归档文件闭合 |

第 0 步独立审阅：[审阅结论](validation/gqa-thread-partition-independent-review-20260910-cn.md)。
审阅者独立验证 55 项测试、2 项子测试、真实 TIR 分区及冻结回归，无本阶段阻断项。

第 1 步：[实现记录](validation/gqa-stage1-access-implementation-20260910-cn.md)、
[独立代码审阅](validation/gqa-stage1-access-code-review-20260910-cn.md)。
初版区域查询的性能问题已按审阅收紧；旧结果的结构差异保留，时间与 phase 成本不退化。

第 2 步：[实现记录](validation/gqa-stage2-sync-implementation-20260910-cn.md)、
[独立代码审阅](validation/gqa-stage2-sync-code-review-20260910-cn.md)。
有限源事件关系闭合不等于 TileSight 周期与完整时间已接线；后者由第 3、4 步完成。

第 4 步：[实施记录](validation/gqa-stage4-cost-entry-implementation-20260910-cn.md)、
[独立代码审阅](validation/gqa-stage4-cost-entry-code-review-20260910-cn.md)。
完整调用及流水解读见[使用说明](gqa-source-pipeline-guide-cn.md)。

第 5 步：[最终独立审计](validation/gqa-pipeline-final-independent-review-20260910-cn.md)。
本 goal 按约定范围完成，causal 明确不支持；没有进行 CUPTI 比对，未 commit/push。
