# 源码工作量与循环次数统一修正方案

版本：v0.2，2026-09-10。状态：已实施，独立设计与代码审阅均通过。

结果见[实施与验证报告](validation/source-work-count-correction-20260910-cn.md)。
审阅记录：[设计](validation/source-work-count-design-review-20260910-cn.md)、
[代码](validation/source-work-count-code-review-20260910-cn.md)。
本轮关闭选定测例中已确认的计数问题，不表示全仓工作量或预测误差已全部正确。

## 1. 本轮要解决什么

全仓扫描完成后，122 个有效模型/CUPTI 比较中有 101 个超过 10%。
这不意味着全部是工作量错误。本轮只修复已能从 Python/TIR 证明的重复计数和遗漏，
不调官方 H200 吞吐、0.9 利用率、cache 参数或完成时间常数，不以误差达标作为修改数量的依据。

沿用正式流程：Python/TIR → 语义事实和执行区域 → 单次 phase 工作量 →
TileSight 官方计算/缓存/带宽模型 → Timing → TileSight DAG/有限区域 → kernel latency。
不读取 CUDA、PTX、SASS、二进制；不新增 GEMM、Attention、Pool 等 kernel 类别路由。
示例名称仅用于选择测试。

## 2. 已有证据与代码边界

证据来源为 [全仓报告](validation/tileops-large-only-final-report-20260910-cn.md)
及 [逐项记录](validation/tileops-large-only-early-diagnosis-20260909-cn.md) 第 10、12、17–19、27、33 节。

| 问题 | 源码事实与当前结果 | 修改位置 |
| --- | --- | --- |
| 有限循环在访存中重复 | Delta FP32 64、GroupConv 31、Pool 3/9、Engram 512：memory Timing 已包含次数，region 再重复 | source_work 与 cache_projection 的次数合同 |
| transfer 漏次数 | Delta/GLA FP16：串行组合将外层 4 次留给 Work，但 copy 只计一次 tile | lowering/work 的 typed 操作计数 |
| 显式线程域遗漏 | GEMV 每线程 8 个 FP16，256 线程应为 4096 bytes；当前 shared service 只含 16 bytes；collective copy 已正确包含整 tile | 按操作语义区分线程标量执行与 collective tile |
| TopK 有多项问题 | 线程读取、轮次、可变状态与零 Timing，尚不能归为一个计数错误 | 本轮验证同类数量修正；独立状态/调度缺口另记，不宣称整体修好 |

当前 `source_work` 已有 WorkDomainOwnership 和 MultiplicityLedger；不新建第二份变量表。
`native` 在串行/递归入口已传 finite_region_axis_ids 给 Work，
但 `memory_costs` 构造 CacheProjectionRequest 没有传同一份 multiplicity。
cache 无 ledger 时会自行推 periodic ownership，与实际执行方案可能不同。
此外 `_transfer`、`_contraction` 没有接收 lifted axes，只有 pointwise/reduction 接收。
这些是代码中确认的接口缺口；每条测例具体受哪些缺口影响，由实施时中间结果核验。

## 3. 统一规则

### 3.1 一次 phase 的含义

对每个操作/访问，分别记录：操作自身的逻辑 tile 或标量数量、Work 内重复次数、
外部 finite/periodic/persistent/grid 次数。线程参与范围属于操作级信息，
不能把整个 threadIdx 轴全局改成 Work，也不能给所有 phase 统一乘 block size。

公式为：

```text
单次 phase 工作量 = 单次语义操作数量 × Work 内重复次数 × 必要的线程标量执行次数
程序总工作量 = 按执行区域遍历累计单次 phase 工作量
```

collective copy、MMA、tile reduction 的形状已表示逻辑 tile，不再乘线程数；
显式 threadIdx 内的标量 load/store/算术计入其参与线程域。
T.parallel 的逻辑 tile 也不可因所在 CTA 有 threads 而再乘一次。
绑定轴、逻辑迭代轴、操作域必须通过稳定 fact ID 区分，不能靠变量名或 kernel 名称。
不能证明线程域是否已由逻辑 tile 覆盖时，保留明确的未完成说明，不猜一个倍数。

### 3.2 共用次数决定

执行区域决定一个时间轴交给 Work 还是外层区域。
正式 cost 路径的 compute、direct access、cache 请求和 shared bytes 必须消费同一个决定。
CacheProjectionRequest 使用现有 multiplicity 字段，不能在收到 source Work 后重新猜 periodic axes。
默认无 ledger 的独立 cache 接口暂保留兼容，但正式 source cost 入口不得走该分支。
其行为不作为重新引入旧成本路径的理由。

代码核查发现两种 ledger 视图并不直接兼容：source 使用 whole_axis，原 cache
查找 operation/domain/dimension。不能只补一个参数。正式 source 路径将 Work 已算出的
逐 access 数量作为 cache 请求的显式可选输入（access ID、phase ID、bytes_per_phase_occurrence、
来源 operation ID），与 multiplicity 一起纳入请求摘要；cache 使用该数量，不再重算另一份。
输入由已完成的 AccessProjectionSet 按语义 access 对应关系生成，校验 ID、顺序和条数，
不能按 buffer 名称合并后分摊。缺失或矛盾的数量不能静默切回旧推导。
独立 cache 调用继续使用原合同；source 正式入口明确使用新数量输入。两者是输入层兼容，
不是两套成本模型。disabled/zero operation 要显式排除，未知与 0 不混同。

cache 的坐标/覆盖范围用于复用分析，phase payload 用于一次执行成本；二者单位不同。
明确外层轴并不意味着删除地址中的该轴，更不能按次数随意除 cache 总流量。
应检查 cache 投影的 per-access payload、层级流量到 phase Timing 的转换。
若现有 ledger 不能表达所需归属，扩充现有合同，而非另起后端专用轴表。
当前 generic cache 主要保留 block 轴坐标，并非完整模拟 finite 循环的地址推进。
本轮不新增这个复用模型：保留原始索引事实，并在结果中披露有限循环访问序列的近似。
纠正单次 payload 后 hit rate 可能随官方容量模型改变，这是输入变化，不是调参。

### 3.3 操作固有大小和外层次数

对 typed copy/MMA/reduction：固有 tile 维度不是外层循环次数。
只乘语义树中实际包围该操作、由 Work 拥有且未包含在固有域中的执行轴。
必须保留操作域/轴来源，避免把 reduction axis、T.parallel 维度和外部重复混同。
对 scalar/pointwise：继续从表达式与访问事实统计，确保外部 lifted 轴排除一次。
未知或数据依赖数量不能静默变成 0、1 或同名参数。
可变状态求值继续使用已有 SemanticValueIndex；复杂状态递推不在本轮扩展为通用解释器。

实现采用统一操作次数投影：在基础操作解释之外计算外部 Work 因子，
同步更新 FLOPs、histogram、逻辑数量及逐 access bytes，记录固有数量和额外因子。
MMA/reduction 的固有 shape/axis 保持原义，不通过扩大 M/N/K 伪装重复。
官方 operation binder 对该 Work 内重复按相同官方 workload 的绑定次数累计，
在证据中同时记录单次官方 service、重复次数与最终 service；不只修改 flops 字段，
因为当前官方 make_gemm/make_reduction 从 shape 构造工作量。
一般 pointwise 的 histogram 本身已包含逻辑域次数，不得再在 binder 乘同一个因子。

线程域从语义 region 的 loop_axis_id/父子关系读取：当前 access.enclosing_axis_ids
只保留逻辑轴，不能将它误称为完整线程祖先。显式线程域下无 T.parallel 逻辑分配的
标量表达式按线程执行；有 parallel tile 分配或 collective 固有域时不重复乘线程。
不能仅用“缺少 parallel”覆盖含复杂 predicate/分区的全部情形；未证明的参与域需披露。
实际提取时在循环变量表达式来源中记录 `bound_axis_fact_id`，由 TVM Var 身份建立，
交给已有 SemanticValueIndex 统一解引用；不按显示名称匹配线程轴。
线程标量复制需要线程变量依赖或每线程 local 存储事实；uniform 标量不因外面存在
threadIdx 就全部复制。复杂线程谓词暂使用显式注明的全活跃服务上界，不声称真实活跃线程数。

### 3.4 可解释性和不做的工作

优先扩展现有 WorkEvidence/attrs 和 ownership 记录，暴露基数、因子、轴 fact ID、
计数所在层与最终 bytes/FLOPs。实际交给官方模型的数值要与记录一致。
一个诊断工具导出修改前后 phase 数量及 Timing，不能另算一套展示数值。

本轮不改变互斥分支模型、expression 前缀成本、erf/pow 类别表、cache reuse 模型、
GQA 流水策略、少 CTA 完成时间、桥接入口及 CUPTI 采集协议。
这些留在全仓问题清单；发现新问题先记录，避免以这一轮名义无限加固。

## 4. 实施顺序与验收

| 阶段 | 修改与产物 | 验收要求 |
| --- | --- | --- |
| A | 固定现有源码身份与代表测例；统一 Work/cache 的执行次数传递 | 同一访问在 cache 自动路径与 no-reuse 路径使用相同单次逻辑 bytes；finite 次数 1/3/9/64/512 不重复；地址坐标不丢失 |
| B | typed 操作重复与标量线程域规则；沿用已有语义变量/轴表 | copy/MMA/reduction 的 Work 外循环计数；GEMV 线程标量 4096 bytes、collective tile 仍 4096；T.parallel 不额外乘 block；存在无法支持的情况必须明确报告 |
| C | 真实代表测例通过公开 Python/TIR→TileSight 路径重算，并复用冻结 CUPTI | Delta FP16/FP32、GroupConv、Max/AdaptivePool、Engram、GEMV；另覆盖 GEMM 方形/非方形、Attention/GQA、ReLU、Sum 防退化；逐项列修改前后工作量、Timing、latency、误差和剩余问题 |
| D | 一次独立代码审阅与说明更新 | 审阅 ownership、公开路径、测试及问题边界；修复审阅阻断项，输出实施报告 |

不为每一步重复开审阅或重复全仓 GPU 扫描。设计审阅一次；实施结束审阅一次。
如方案需扩大到可变状态或重构调度，先更新方案并征求意见，不偷偷扩大本轮。

测试组织：先加小型事实/表达式/真实 TIR 合同测试，再跑受影响模块回归一次。
用可手算的数量作为断言，不能只断言 latency 为正。
对循环改名、嵌套/展开和操作种类混合做等价数量测试；不按 kernel 名称选择公式。
对受影响反例允许 latency 改变；未受影响控制样例的 Work、Timing、II、latency 应保持一致
（整数数量严格一致，浮点比较 rel_tol=1e-9，时间秒 abs_tol=1e-15，忽略时间戳/来源路径摘要）。
若正常 Attention/GEMM 因同一确定数量错误需改变，必须给出独立算式与记录，不能修改 expected 值掩盖退化。

优先复用保存的语义包、测例与 CUPTI。若原记录仅有文本 TIR 而不能恢复语义包，
在 183 原固定环境仅重新构造目标 kernel 并运行 source-only profile；不重跑整个 CUPTI 扫描。
运行前核对版本和输入参数；模型不消费编译产物。发布前做一次 wheel 构建与隔离安装验证。
不承诺修改后全部误差小于 10%，不拟合 CUPTI；完成标准是数量合同修正、原有能力不退化、剩余问题透明。

## 5. 文件与交付

预计涉及 `source_work.py`、`lowering/work.py`、`lowering/cache.py`、`lowering/cache_projection.py`、
`backends/tilesight_h200/memory_costs.py`、`operation_costs.py` 与必要的 native 调用点。
如果发现语义树缺少必要的操作执行域，允许最小补充已有事实，必须在审阅/报告中注明。
不修改历史扫描归档，保存独立的修改前后结果和源码 SHA；当前工作树已有其他修改必须保留。
本轮不自动 commit 或 push。

最终交付：独立设计审阅结论、计数修正及测试、代表测例对照表、未解决事项、代码复审结论。
