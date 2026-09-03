# TileOps 全仓模型时间与 CUPTI 实测对比计划

> 日期：2026-09-03
> 状态：执行中
> 设备：锁频 NVIDIA H200
> 误差门槛：每个保留的可比测例绝对相对误差不超过 25%

## 0. 实验底座试跑状态

2026-09-03 已在锁频 H200 上完成通用采集入口试跑。试跑直接执行 TileOps 官方 pytest 节点，通过统一的 `Kernel.__call__` 边界捕获实际 kernel；没有使用针对 GEMM、Attention 或逐元素算子的专用计时脚本。

试跑覆盖：

| 工作 | CUPTI launch | CUPTI 中唯一 kernel | 采集合同 |
|---|---:|---|---|
| `ReluFwdKernel` | 20 | `main_kernel` | 通过 |
| `GemmKernel` | 20 | `main_kernel` | 通过 |
| `GQAPrefillDenseFwdKernel` | 20 | `main_kernel` | 通过 |

三项采集均满足：编译与 5 次预热位于 capture range 外；capture range 内只有一种 kernel 名；CUPTI trace 的实例数与元数据一致；每次被测调用使用独立复制的 tensor 输入；GPU SM 频率在采集前后均为 1500 MHz。

采集器把 GPU 占用视为整轮实验环境状态，而不是某个 kernel 的失败。上一个采集进程退出后的 CUDA context 清理允许有限等待；若 GPU 仍被外部进程占用，整轮扫描停止并保留 checkpoint，不能把余下 kernel 批量写成失败，也不能在共享负载下继续计时。

试跑发现的误差不在此阶段修改。它们只说明后续全仓扫描确有必要，不能用于反向调整采集协议。正式结果必须来自当前代码重新运行的全仓模型输出与随后进行的 CUPTI 扫描，不能把本节旧模型快照上的试跑数值当成最终结果。

## 1. 目标

本轮验证回答一个直接问题：对 TileOps 官方测试实际选中的单个 TileLang kernel，正式通用分析入口给出的完整
kernel 模型时间，与 CUPTI Activity 记录的 GPU kernel 时间相差多少。

扫描先收集事实，不在看到单个失败后修改生产分析代码。第一轮全仓结果冻结后，才按共同原因形成修改方案、独立
审阅、实施和复测。

## 2. 扫描范围

冻结的 TileOps 清单包含 191 个 kernel class。当前模型状态为：

| 状态 | 数量 | 本轮处理 |
|---|---:|---|
| 有 `full_native` 完整 kernel 模型时间 | 134 | 运行 CUPTI，计算同口径误差 |
| 只有 `periodic_dag` 稳态周期，或没有选为完整 kernel 结果 | 3 | 保留模型结果，不与完整 kernel CUPTI 时间直接相除 |
| 已取得 TIR、但当前模型信息不完整 | 35 | 记录阻断原因，不虚构 latency |
| TileOps 分析入口不可用 | 19 | 记录入口问题，不归咎于 TileSight 数值模型 |

以上数量来自 commit `7737cfb` 在 2026-09-03 的重新扫描：191/191 独立 worker 返回 0，无硬超时、无缓存目录清理失败。137 个 kernel class 的模型状态为完整，其中 134 个满足本轮完整 kernel CUPTI 可比合同。

多-kernel Op、一个 PrimFunc 中多个独立 GPU launch domain、`call_extern` kernel 和 TileLang 自身编译失败不进入
单-kernel 误差门槛。排除必须由已有结构事实或本轮执行证据产生，不能按 kernel 名称临时过滤。

## 3. 唯一可比口径

每个可比 case 使用：

```text
model_s    = native.full_kernel.whole_kernel.kernel_body_s
measured_s = CUPTI Activity 中目标 kernel 多次 launch 的 median duration
error      = (model_s - measured_s) / measured_s
abs_error  = abs(error)
```

不使用模型 `total_s`，因为它可能含模型启动项；不使用 CUDA event；不把周期 II 与完整 kernel duration 比较；
不把 pytest、Python、Torch 数据准备或 host dispatch 时间计入 measured time。

## 4. 如何保证测到的是目标 kernel

每个官方 pytest case 在独立进程中运行。通用采集插件在第一次真实 `Kernel.__call__` 边界取得：

- test node id、Op、kernel class 和 kernel config；
- 位置参数与关键字参数中的 tensor shape、dtype、stride、device 和字节数；
- TileOps entry provider 给出的 PrimFunc、specialization 和结构摘要；
- 实际被调用的同一个 kernel object。

插件先在 CUPTI capture range 外完成编译和预热，再直接调用该 kernel object。capture range 内只允许目标 kernel
launch；输入 tensor 在 capture 前复制为多组独立地址，避免前一次 launch 的相同地址复用改变下一次结果。若内存
预算不允许达到默认重复次数，就减少重复次数但不得少于 5；连 5 组都无法构造时记录
`RESOURCE_EXHAUSTED`，不能退回 CUDA event。

Nsight Systems 仅作为 CUPTI Activity 的采集和导出工具：

```text
nsys profile --trace=cuda --capture-range=cudaProfilerApi ...
nsys stats --report cuda_gpu_kern_sum --format csv ...
nsys stats --report cuda_gpu_trace --format csv ...
```

每个 capture 必须恰好出现一种目标 kernel 名称，实例数必须等于元数据中记录的 capture 数；否则该 case 不可比。

## 5. 大、中、小测例

主扫描不擅自修改 kernel 参数。它使用 191-class 清单中绑定的官方代表 test case，并按所有可比 case 的
`logical_tensor_argument_bytes` 排序后固定分为三等份：

- small：最低三分之一；
- medium：中间三分之一；
- large：最高三分之一。

阈值写入本轮环境清单，扫描后不得移动 case。报告同时按 CUPTI median duration 给出 `<10 us`、`10–100 us`、
`>=100 us` 三个时长档位。参数规模组用于证明输入范围覆盖，时长组用于识别短 kernel 固定成本与大 kernel 稳态
成本，两者不能混为一谈。

如果 GEMM、Attention、逐元素、归约、卷积等主要语义工作在官方代表 case 中缺少某个规模组，再从该 kernel
已有的官方 pytest 参数化中补充最小、中位和最大 case；补充项单独标记 `supplemental_official_case`，不改变
191-class 主扫描分母。

## 6. 每个 case 保存什么

每个 case 目录至少包含：

- `case.json`：test id、Op、kernel、输入、config、specialization 和规模组；
- `model-report.json`：当前 commit 正式入口产生的完整模型报告；
- `capture-metadata.json`：预热、重复、独立地址、目标 kernel 和设备；
- `capture.nsys-rep`：原始 CUPTI Activity 证据；
- `kernel-summary.csv` 与 `kernel-trace.csv`：可人工重算的汇总和逐 launch 时间；
- `stdout.log`、`stderr.log` 和退出状态；
- `comparison.json`：模型值、median、mean、p10、p90、min、max、标准差、误差和所有文件 SHA-256。

全局环境清单记录 adapter、TileOps、TileLang、TVM、TileSight、CUDA、driver、Nsight Systems 的版本或摘要，H200
UUID、SM/显存频率、功耗上限、锁频状态、可见设备映射、编译缓存策略、随机种子、默认 warmup/capture 数和内存
预算。设备在每个 case 前后都检查，发现频率漂移或并发进程则停止，不产生可比结果。

## 7. 第一轮扫描纪律

第一轮按下面顺序执行：

1. 用当前 commit 重新跑 191-class 模型扫描；
2. 用少量 GEMM、Attention、逐元素和归约 case 验证通用采集与匹配；
3. 串行运行 136 个可比 case 的 CUPTI capture；
4. 汇总所有成功、失败、排除和不可比 case；
5. 冻结结果摘要和原始 artifact 索引；
6. 对 `abs_error > 25%` 的 case 逐项检查，但不修改生产代码。

扫描期间禁止：按 family 名称增加修正系数、删除不利 case、改定标表、改 phase cost、改 TileSight graph、改误差
定义或用目标 kernel 的实测值回填自身预测。

## 8. 超过 25% 的逐项分析

每个超线 case 使用同一张分析表：

| 项目 | 内容 |
|---|---|
| 身份 | model 与 CUPTI 是否为同一 test、kernel、config、PrimFunc、launch 和设备 |
| 计时 | target 实例数、分布、异常值、CUPTI range 与是否混入其他 kernel |
| 网格 | grid、block、驻留 CTA、waves、tail 与模型是否一致 |
| 工作量 | tensor/CUDA/SFU/reduction/transfer 次数和 multiplicity 是否完整 |
| 访存 | TMA/普通 LDST、逻辑字节、cache 初态与模型假设是否一致 |
| 流水 | periodic region、依赖、资源顺序、边界成本和 overlap 是否合理 |
| 定标 | 使用的 workload key、适用条件、是否 fallback、是否缺对应 microbenchmark |
| 结论 | measurement、extraction、assembly、cost、grid、cache、calibration 或模型能力边界 |

不能确认的原因写成 open question，不用猜测补齐。

## 9. 系统修改与验收

逐项分析后，把共同原因合并为少量系统修改项。每项方案必须写清：依据的事实、影响的接口、适用范围、fallback、
拒绝条件、需要的新定标、受影响 case 和回归 gate。方案先由独立 session 审阅，意见一致后才实施。

实施按问题组推进。每组完成时必须：

- 重跑该组全部 case，而不是只重跑最初的失败样例；
- 每个仍声明受支持且可比的 case 都满足 `abs_error <= 25%`；
- 新排除必须是审阅方案中预先定义的能力边界，不能为通过门槛临时改变分母；
- 未受影响组的模型结果和完整 CPU/H200 gate 不回退；
- 目标 kernel 实测只用于验证，不进入定标或预测输入。

所有组通过后，独立 session 审计代码、原始 CUPTI 证据、case 分母、误差重算、排除理由和文档。审计未通过则
继续修正和复审，直到给出明确的 CODE PASS。

## 10. 阶段 Gate

| 阶段 | Gate |
|---|---|
| V0 合同与 harness | 保存夹具能证明模型/CUPTI 口径、目标选择、实例数、摘要和误差计算 fail closed |
| V1 pilot | 四类工作至少各一例；small/medium/large 均出现；无 CUDA event；trace 可重算 summary |
| V2 模型全仓 | 191/191 有明确状态；当前可比集合与原因冻结 |
| V3 CUPTI 全仓 | 所有可比 case 均有成功 observation 或明确 typed failure；无遗漏、无重复 |
| V4 初始报告 | 所有超 25% case 有逐项分析；扫描期间生产模型 commit 未变化 |
| V5 方案审阅 | 独立 session 对问题归并、修改边界和 gate 达成一致 |
| V6 分组实施 | 每组所有受支持可比 case 均不超过 25%，完整回归不退化 |
| V7 最终审计 | 独立 session 重算结果并给出 CODE PASS |
