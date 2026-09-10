# TileOps 大参数扫描记录（进行中）

首批三进程有效比较及源码证据见[首批误差分析](tileops-large-only-early-diagnosis-20260909-cn.md)。
该文是进行中的快照，不代表全仓完成。离线汇总器另补充了一个检查：进程间漂移超过 5% 时，
保留实测分布但不生成预测误差字段，避免 CSV 把无效比较显示为正式误差。桥接及 CUPTI 合同测试共 52 项通过；
未修改正在运行的采集器，也未修改任何模型或 kernel。

本轮使用 183 的 H200，GPU UUID 为 `GPU-3a3112ff-837c-3b87-38d1-cb203d656589`，
SM 1500 MHz、显存 3201 MHz。这里只记录观察结果，不修改解析器、模型或 kernel。

## 1. 继承的全仓基线

上轮 [source-only 全仓结果](../manifests/tileops-source-only-latency-stage6-summary.json)
覆盖 191 个有官方代表测试入口的 kernel：172 个取得预测时间，19 个未取得唯一 PrimFunc。
全仓静态清单为 226 个类，另 35 个没有该轮实际分派记录，包含基类和未触达的具体实现。
上轮未执行目标 kernel，不含 CUPTI 时间，不能据此判断预测误差。

本轮的新表保留 `historical_source_only`，与当前大参数模型结果、CUPTI 测量分开。
测例筛选没有选中，不等于 kernel 没有入口，也不等于模型不支持。

## 2. 首批 106 个大参数测例

| 观察状态 | 测例数 |
| --- | ---: |
| 返回预测时间 | 92 |
| 入口没有提供唯一 PrimFunc | 8 |
| 依赖顺序未闭合 | 3 |
| 有限循环次数无法具体化 | 1 |
| 到达 kernel 捕获点前失败 | 2 |

实际触达 101 种 kernel，其中 89 种返回预测时间。92 是成功测例数，不是不同 kernel 数。
原始结果位于服务器 `large-only-scan/reviewed-model/`；后续统一归档时保留完整日志、TIR 和 profile。

## 3. 已确认需要调查的差异

| kernel / 测例 | 上轮 | 本轮现象 | 当前结论 |
| --- | --- | --- | --- |
| `MLADecodeWsKernel` / `3fa057b5aaf3dc9e` | 返回预测时间 | `unresolved_dependency_order` | 测试入口和参数未改，不能归因于扩容；需要比较两轮模型入口及依赖解释变化 |
| `SparseMlaKernel` / `6298aece6ce54e87` | 返回预测时间 | 同上 | KV 长度扩到 8192；需分别检查参数变化与当前依赖规则 |
| `BmmFp8Kernel` / `0da827b99fd6fcc9` | 返回预测时间 | 同上 | 当前选择了不同官方参数并扩大 M/N/K，暂不认定为同测例回退 |
| `MHADecodePagedWsKernel` / `10b418a920fe9e02` | 返回预测时间 | finite region 无具体 trip count | 语义树完整；问题在循环实例化，不是未知调用语义 |
| NSA、varlen GQA、部分 paged/FP8 GQA、RMSNorm 的 8 个入口 | 入口不可用 | 仍未得到唯一 PrimFunc | 与旧入口限制一致，不计为新语义失败 |
| Sigmoid / SiLU FP16 | — | TileLang 编译阶段 `hexp(cutlass::half_t)` 报错，未到 kernel 捕获点 | 属于执行/编译失败；不记成 adapter 提取失败，不修改外部实现 |

这里的“依赖顺序未闭合”是模型公开结果给出的阻塞原因，不表示已经找到了根因。
尤其是 MLA 的相同参数对照，应明确保留为可能的模型入口或结构解释回退，不能用“扩参失败”掩盖。

## 4. 测例与原始数据

- [首批清单](../manifests/tileops-large-only-reviewed-cases-20260909.json)保持不变。
- [扩展清单](../manifests/tileops-large-only-extended-cases-20260909.json)保留首批 ID，并添加官方测例的大参数绑定。
- CUPTI 按三个独立进程测量；每次进程内使用独立地址的输入副本，5 次预热，最多 20 次捕获，副本总预算 16 GiB。
- 模型记录和实测记录必须核对实际 JIT PrimFunc SHA-256；范围内必须只有一个目标 kernel 的重复 launch。
- Pytest 在模型捕获后提前结束，仅表示成功观察入口；实测测试继续执行数值断言，二者的通过状态不混用。
- 三次测量都有效且进程间中位数漂移不超过 5% 才给出正式误差。超过 10% 只标记调查，不调整模型以求通过。

当前新增测例仍在执行，CUPTI 批次排在模型批次结束后，同一 GPU 不并行执行两者。
本文件不是全仓完成报告。

## 5. 扩展批次与 CUPTI 观察

扩展模型批次共 173 个测例，其中 106 个直接复用首批记录，没有重跑。
实际触达 153 种 kernel，134 种得到预测时间；按测例计为 146 个返回时间、
12 个入口不可用、7 个语义/依赖未闭合、5 个未到捕获点、2 个投影不支持、1 个异常。

另外已准备 [补充清单](../manifests/tileops-large-only-supplemented-cases-20260909.json)，
共保留 200 个测例，新增 27 个排在当前 CUPTI 批次之后。
新增测试源码在 `tools/fixtures/`，部署到固定 TileOps checkout 的两个未跟踪测试文件；
未修改 TileOps 已有测试、kernel、adapter 或 TileSight 实现。
这些测试补充了原测试只有固定小输入的布尔比较、tensor bounds、pool indices 等情况。
五个剩余的历史可预测入口也分别有明确的大参数构造，而不是重新探索模型入口。

首批 CUPTI 活动揭示了另一项必须分清的粒度：

| TileOps kernel 类 | 20 次调用对应的活动 | 本轮处理 |
| --- | --- | --- |
| `MLADecodeWsKernel` | `main_split_kernel` 20 次 + `main_split_kernel_1` 20 次 | 多 GPU kernel，不输出单 kernel 比较误差 |
| `GQADecodeKernel` | Torch Fill 20 次 + 两个 `gqa_decode_split_kernel` 各 20 次 | 同时含准备工作和多个目标 kernel，不将其相加冒充单 kernel 时间 |
| `MHADecodeKernel` | Torch Fill 20 次 + 两个 `mha_decode_split_kernel` 各 20 次 | 同上 |

这几项虽然数值断言通过、JIT PrimFunc 身份一致，但不满足单 GPU kernel 计时条件。
一个 TileOps `Kernel` 对象或一次 JIT 调用，仍可能执行多个 CUDA kernel；不能以 Python 对象数量代替
CUPTI 活动核对。当前捕获器拒绝形成混合时间，而不是按名称过滤后宣称已完成单 kernel 验证。
后续若要覆盖这些路径，应单独设计 GPU kernel 拆分和对应关系，本轮先保留原始证据。

## 6. 补充未被首个调用触达的 attention kernel

另增[205 项清单](../manifests/tileops-large-only-leaf-cases-20260909.json)，保留原 200 项不变，
新增 5 项测试源码在 `tools/fixtures/test_tileops_large_leaf_attention.py`，已完成无 GPU 的 pytest 收集，
尚未完成模型和运行时验证。新增对象为 backward preprocess/body、dense/packed sliding attention，
以及通用 paged MHA。序列长度均为 8192。

源码核查发现，官方 `GroupedQueryAttentionBwdWorkload.gen_inputs()` 先运行 forward 来准备输出，
再执行 backward。原桥接器在第一次 `Kernel.__call__` 停止，因此测试函数名含 backward
并不能证明捕获到了 backward。新测例只用 Torch 准备数据和参考值，直接调用目标 TileOps kernel，
继续使用原桥接器；这是一项测例入口修正，不是模型修改。

当前 173 项结果与 205 项计划按全仓 226 类清单对照，还有 34 类既没有实际观察、也没有独立候选测例。
其中 20 类是源码中的公共/私有基类或共享构造层（不等于全部都是 Python 抽象类），
其余 14 类是具体实现。具体实现包括 paged GQA/RoPE 的 4 类、DeltaNet/GatedDeltaNet/GLA backward
的 3 类、raw-CUDA recurrence 的 1 类、persistent grouped GEMM 的 1 类、MoE 的 5 类。
这 14 类不能记作已覆盖，也不能统一声称 adapter 不支持。

已确认的部分结构原因：GLABwdKernel.forward 顺序调用 `_g_fn`、`_dh_fn` 和 `_fused_fn`；
MoeGroupedGemmNopadKernel.forward 包含 scheduler 与 GEMM；MoeGroupedGemmSeparateActKernel
组合 `_gemm` 与 `_act`；SharedExpertMLPKernel 组合两个 GEMM 和激活。
它们的 Python Kernel 类边界本身不是单 GPU kernel 边界。
Paged RoPE forward 还先调用独立 append 对象。其余条目继续按入口和测例条件核查，
不把静态类清单、已收集测试或多 kernel wrapper 冒充单 kernel 计时覆盖。

随后补充四项 grouped GEMM，形成[209 项清单](../manifests/tileops-large-only-leaf-grouped-cases-20260909.json)。
`tools/fixtures/test_tileops_large_leaf_grouped.py` 直接使用官方 `tests/kernels/` 中的输入生成和参考函数，
两组 expert，每组 8192 行，N=K=8192，BF16，seed=42，输入服从官方测试使用的 `randn * 0.02`。
目标为 GroupedGemmPersistent3WGKernel、MoeGroupedGemmNopadKernel、
MoeGroupedGemmPersistent3WGFusedActKernel、MoeGroupedGemmSeparateActKernel。
后两项输出宽度为 8192，gate/up 权重拼接宽度为 16384。

新增九项已经通过 pytest 收集，排在原 27 项补充批次之后；不重放原 200 项。
这时未观察且未安排独立测例的具体实现从 14 类减少为 10 类，但新增九项的成功覆盖仍待执行证明。
安排顺序为：173 项模型对应的 CUPTI → 27 项补充模型/CUPTI → 9 项单独 kernel 模型/CUPTI。
GPU 上不并行执行这些批次。一次进程查询误过滤了命令行中含 `grep` 的队列，
已通过直接 PID 查询纠正并取消临时重复队列；没有重复启动测量，也没有重启原 CUPTI 进程。

## 7. 全仓去向清单闭合，执行尚未完成

[217 项测例清单](../manifests/tileops-large-only-all-concrete-cases-20260909.json)又增加 8 项：
非零 weight 的 Lerp、名为 RawCuda 但实际用 TIR 编写的 DeltaNet decode、nopad permute、shared MLP，
以及四项 paged GQA/RoPE。新文件都在 `tools/fixtures/`，8 项已成功收集，等待前面批次结束后执行。
Lerp 是同类 kernel 的另一种常量特化，因此保留两个 case，不用按类去重丢弃这项显式测试。

全仓 226 类逐项对照后：203 类已观察或有候选测例，另 23 类有明确的
[范围说明](../manifests/tileops-large-only-scope-notes-20260909.json)，没有未归档的剩余类。
23 类中，20 类是共享构造/操作基类；另外 3 类是 DeltaNetBwdKernel、GatedDeltaNetBwdKernel、GLABwdKernel。
源码分别显示多个独立程序的顺序调用，不作为单 GPU kernel 给出总时间。
这里是源码审阅，不冒充 CUPTI 观察；全仓分母仍为 226，没有删除这些条目。

“203 类已观察或有候选”不是成功数，更不是精度通过数。后续必须逐条核对实际分派、PrimFunc、
模型状态、活动数、正确性和时长稳定性。三个多程序 wrapper 的 constituent program
尚未逐个建立独立测例，这一覆盖限制保留在报告，不宣称全仓所有 GPU 程序都已测量。

扫描执行顺序增加最后的 8 项批次，且保留此前 106/173/200/205/209 项清单以便追溯。
本轮只补测试和报告工具，未改变模型或 kernel；217 项不是重新扫描 217 次，而是各批新增量的并集。

## 8. 补充测例的独立复审

独立 session 对新增测例和报告工具做了只读复审，没有运行 GPU 或改动采集批次。
确认参考/准备未先调用其他 TileOps Kernel，分页容量、FP8 参考口径、grouped 的每组行数匹配源码。
提出两项具体问题：

1. 离线合并必须区分三个独立 session，而不是只数三条记录。
   汇总器已要求 session 身份为互不相同的 1/2/3；重复或缺失身份不会产生正式误差。
   新增反例测试后，桥接/CUPTI 合同测试为 53 项通过。该修改不改变采集记录或模型值。
2. 既有 `tileops_cupti_pytest_plugin.py` 在捕获后执行 `assert result is not None`。
   合法的原地写入接口可能返回 None，例如 pinned RoPE append 的 `forward`。
   如果该测例能够走到运行时捕获，会被这条断言拒绝，且目标测例自己的数值断言尚未执行。
   此时应记录为计时桥接不支持该返回形式，而不是 kernel 数值错误，也不能形成比较误差。

第二项保留为本轮已知桥接限制和后续修复事项，没有在运行中的批次修改采集器。
它不表示已发生 RoPE append 实测失败：新增测例还在排队，也可能先因 PrimFunc 入口不可用而停止。
GQA backward 同为原地输出接口，但此次未实测其 JIT 返回值，不扩大确定影响范围。
最终报告须区别桥接失败、目标数值断言失败和模型入口失败，不以一项替代另一项。

## 9. CUPTI 中途快照与新增问题记录

`progress-report-r4` 是主批运行约一小时后的离线快照，不是最终扫描结果：

- 模型已记录 173 / 217 个测例，其中 146 个返回时间；实际类数仍为 153，134 类有模型时间。
- 69 个测例已有运行时记录，48 个满足三次独立进程的有效测量条件。
- 其中 3 个没有模型时间，不能形成误差；45 个可比较，37 个超过 10% 调查线。
- 尚有 27、9、8 项增量批次在主批之后串行等待，不能计为已执行。

本快照显式传入上一轮 `tileops-source-only-latency-stage6-summary.json`，
保留 172/19 历史状态与原测试入口。较早的本地诊断用 `progress-report-r3` 命令漏传了
`--baseline`，因此其中历史栏为空；它不代表历史记录不存在，不用于历史覆盖结论。
修正的是离线汇总调用参数，没有重跑模型或 CUPTI，也没有修改已有原始证据。

新增四项[逐项原因核对](tileops-large-only-early-diagnosis-20260909-cn.md#9-第二批逐项核对prelupow布尔取反bmm)：
PReLU 同地址权重广播、Pow 分类不一致、布尔取反的理想带宽边界、BMM 的内存计费与周期资源下界。
不能把四者合并为统一带宽参数误差。对不稳定的 Cumulative 测量，即使单次显示很大差异，
也不纳入有效比较；保留原记录及稳定性失败原因。

已再次通过 PID 检查确认主 CUPTI 和三个等待队列仍存活，没有因耗时或观察超时重启批次。

## 10. 失败分类及可复现源码

补充[未形成有效比较的原因](tileops-large-only-failure-analysis-20260909-cn.md)：
分别核实了反例测试提前返回、MeanPooling 关联参数未同步、vLLM 对 GPU UUID 的导入兼容问题、
BMM 输入副本预算、FP8 数值断言、多 GPU kernel 和样本不稳定。没有把这些归为模型精度问题。

完整模型侧问题记录另增有限循环的重复/遗漏计费实例：DeltaNet FP32/FP16 和 GroupConv1d。
只读源码检查发现 cache 请求与 source Work 没有共享完整次数决定；统一方案仍留在扫描之后，
当前实现保持冻结。

已保存带 LICENSE 的固定 TileOps 上游源码归档，包含本轮所用 tests/workloads/src 及依赖约束，
见失败分析的原始证据节。新增 fixture 继续由 `tools/fixtures/` 和每批源码摘要记录，
不混入上游 commit 的源码归档。

## 11. 第二份中途快照：新增有限循环及缓存层服务核对

[progress-report-r6](../manifests/tileops-large-only-progress-r6-20260909.json)
仍是主批运行期间的快照，不是全仓完成报告：

- 模型记录仍为 173 / 217 个测例，增量批次尚在等待。
- 122 个测例已有运行时记录，其中 76 个满足三进程有效测量条件。
- 3 个没有模型时间；其余 73 个可比较，57 个超过 10% 调查线。
- `insufficient_valid_sessions` 同时可能包含尚未测完和最终失败，须结合原始 session 判断，
  不能把这个中途状态的所有测例都算作永久失败。

问题记录第 17–19 节新增 AdaptivePool2d、EngramDecode、GatedDeltaNet 和 GLA 的实际 TIR/Timing 核对。
Engram 两个权重读取使用 L2/L1.5 服务，而非 DDR；依然发生了有限循环次数重复，
该段占完整预测约 99.98%。这说明不能把数量级误差全部归为缓存未接入或带宽取值问题。
相应原始证据包已保存，预测及 kernel 实现没有修改。

主批和三个后续队列通过实际 PID 检查确认存活，继续按既定次序执行；没有重放已经完成的测量。

## 12. 目标 GPU 被其他任务占用，扫描已停止

上述“仍在运行”是 r6 快照时的状态。当前最新状态见
[设备占用中断记录](tileops-large-only-device-interruption-20260909-cn.md)：
主批已触达 147 / 156 个运行时入口、保存 399 个 session，随后检测到其他用户占用目标 GPU 并退出。
三个后续队列也已退出，27、9、8 个补充 case 尚未执行；没有重新启动它们或操作其他用户进程。

Log 最后两次和 Neg 第一次测量的窗口无法证明设备独占，已增加独立排除清单；
原始记录不改写，最终正式误差必须应用这项复核。完整扫描尚未完成。

本轮新增了[证据索引](tileops-large-only-evidence-index-20260909-cn.md)，
保存实际 adapter 源码、官方 TileSight 模型源码、固定 TileOps 源码和完整 173 项模型记录。
已从 adapter 归档解出并核对 156 个 src Python 文件，均与环境记录 SHA 一致。
源码快照不是只保存一个不能代表未提交工作树的 commit。

## 13. 同一台 H200 已恢复续跑

外部任务结束后，实际查询确认目标 GPU 空闲，UUID 及 1500/3201 MHz 频率不变。
续跑工具增量经独立审阅 PASS、62 项测试通过后启动。
新主批只运行 11 case、32 次明确列出的 session；模型不重跑，原 399 条记录不改写。
后续顺序仍是 27、9、8 个增量 case 的模型和 CUPTI 批次。

续跑链主 shell PID 为 960227，当前 CUPTI runner PID 为 960228，
输出目录 `extended-cupti-resumed`；已观察到 Log session 2 的真实新记录。
后续增量批次仍须等待实际结果，不能计为完成。
现已支持在最终汇总中合并原始和续跑目录，并强制精确应用三项排除记录。

## 14. r7 汇总：续跑新增结果及第二次中断

第 13 节所述进程已因其他用户再次占用目标 GPU 而退出，详见设备中断记录第 5 节。
原批 399 条和续跑 15 条记录均保留；两份排除清单共排除 4 条，原始文件不改写。

截至 r7：173 / 217 个模型测例有记录，146 个返回模型时间；
151 个测例已触达运行时，101 个满足三进程有效测量条件。
其中 3 个没有模型时间，因此可比较的是 98 个，79 个超过 10% 调查线、19 个在 10% 以内。
另有 50 个模型测例运行时证据不足，22 个尚无运行时记录；
44 个补充模型测例尚未运行，不能包含在上述 173 的统计里。
以上“个”均按 case 计，不是唯一 kernel 类数量。

新增有效 Log、Neg、Reciprocal、Round、Rsqrt 的逐项分析见问题记录第 25 节。
全仓未完成，剩余主批 18 个 session 和 44 个补充模型测例及其可测 CUPTI 仍需继续。
已向用户询问设备独占安排；没有重试已有效测量或通过改模型消除误差。

## 15. 9 月 10 日主批运行时完成，补充批次开始

用户恢复 goal 后，设备空闲和环境一致性检查通过，主批余下 6 case / 18 session 已全部完成。
合并三份运行时目录及两份排除清单的 r8 汇总得到：

- 173 个主批模型测例，146 个返回模型时间。
- 156 个可测入口均已尝试；107 个有三进程有效测量，其中 3 个无模型时间。
- 104 个有效误差对比，84 个超过 10%，20 个不超过 10%。
- 49 个运行时证据不足，原因包括之前记录的编译、数值、多 Activity、预算和稳定性等，未重试做绿。
- 17 个模型侧未提供可测入口，因此没有 CUPTI 记录；不是遗漏队列。

新增六例的 TIR/成本对照见问题记录第 28 节。新包的 SHA 见证据索引。
此时队列已真正启动 27 个补充模型测例，随后仍有 9、8 个补充批次；全仓尚未完成。
保持 217 测例、226 kernel 类的全量范围，不以主批结束替代最终验收。

## 16. 第一批补充模型和 CUPTI 全部尝试完成

r9 合并结果为 200 / 217 个测例已尝试建模，171 个得到模型时间；
实际触达 176 个不同 kernel 类，其中 156 类至少一个测例返回预测。

- 181 个测例已尝试 CUPTI；124 个通过现有三进程测量协议。
- 其中 3 个没有模型时间，因此正式可比较 121 个：100 个超过 10%，21 个不超过 10%。
- 57 个测例的运行时证据不足，19 个没有可测入口；分项原因和原始记录均保留。
- 此处 test_passed 指实际测试断言通过，不扩大成比原测试更强的正确性保证，参见失败记录第 11 节及 TopK 分析。

第一批补充 27 个 case 已完成全部模型尝试及其 25 个可测入口的运行时尝试。
新的 9 个 Attention/分组矩阵乘模型批次已经启动，之后还有 8 个补充 case；未宣称全仓结束。
读取次数、表达式所有权、间接地址缓存与调用内额外 GPU 工作均只记录，没有热修复。
