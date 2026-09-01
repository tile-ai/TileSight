# TileOps 全仓 kernel 扫描观察记录

> 状态：全仓静态/dispatch/IR-only 扫描已完成；只登记事实与问题，尚未接受或实施修复。

## 1. 冻结范围

本轮 profiling 单位是 concrete kernel specialization。`Op` 仅用于发现来源；多-kernel Op 不计算总延迟。
全仓扫描期间不修改 semantic decoder、topology、Work、cost/calibration 或 TileSight assembly。扫描结束后
将问题并集按共同根因分族，形成单独的系统修改方案并评审。

## 2. 环境身份

- TileOps revision：`95ba6cae78856ec2f610535fde3d44df198d39e8`，clean checkout；
- 静态根：`src/tileops/kernels` 与 `src/tileops/ops`；
- 官方 fixture 来源：`tests/`、`benchmarks/`、`workloads/`；
- 动态环境：183 服务器、H200，GPU 1 映射为逻辑 device 0；
- 数值对照只接受 CUPTI activity，不使用 CUDA event；当前 3 个 numeric-complete specialization 已有同 scope evidence。
- 扫描期 production source freeze digest：`e713de414ed5d617d9a50d83908bf083e1b180cdaf921483bfda1769f433cef4`。

## 3. 静态 inventory 观察

| 观察项 | 数量 |
|---|---:|
| kernel class | 226 |
| Op class | 204 |
| 静态关联到至少一个 Op 的 kernel | 192 |
| 暂未关联的 kernel | 34 |
| unresolved Op→kernel 引用 | 16 |
| 源码层 `call_extern` 候选 | 2 |
| 官方构造调用点 | 1099 |
| 官方构造点覆盖的 Op class | 182 / 204 |
| 这些 Op 静态可达的 kernel class | 190 / 192 mapped |
| 直接出现 kernel constructor 的 class | 42 / 226 |

`call_extern` 命中和“未关联”都不是最终 disposition：前者要看 concrete TIR，后者可能是 base/private class、
动态导入或静态扫描遗漏。两类都保留为待核对问题。

## 4. 首批 concrete specialization

首批 5 个 fixture 不调用 `Op.forward()`，而是通过 TileOps 自身私有选择入口建立实际 kernel，再由
`Op.iter_kernels()` 枚举。结果只反映当前 adapter，不改任何规则。

| kernel | workload | config | IR-only 结果 | 首个 diagnostic |
|---|---|---|---|---|
| `GemmKernel` | M=N=K=1024, fp16, NT | 128×128×64, stages=3 | partial | `DAG_STRUCTURAL_POLICY_UNREGISTERED` |
| `GQAFwdWsPersistentCausalKernel` | B=1,H=Hkv=32,S=2048,D=128, causal fp16 | 128×128 | complete | — |
| `ReduceKernel` | 4096×1024, fp16, last dim sum | block_m=8, threads=128 | complete | — |
| `Conv2d1x1Kernel` | B=1, IC=128, 64×64, OC=256, fp16 | 64×128×128, stages=2 | complete | — |
| `FFTC2CKernel` | batch=1024, N=1024, complex64 | block=1024, threads=512 | partial | `DAG_WORK_POINTWISE_ADDRESS_NONINJECTIVE` 等 |

这里的 complete 只是 semantic/topology/readiness 的 IR-only 结果，不代表 cost、TileSight latency 或 CUPTI
误差已经完成。

## 5. 官方 dispatch observation

外部 pytest 插件在第一个真实 `Kernel.__call__` 边界停止，因此不会执行 TileLang kernel。GEMM smoke 的
试运行 17 项通过、捕捉 13 次 dispatch，实际覆盖：

- `GemmKernel`（fp16/bf16）；
- `GemmFp8EpilogueKernel`；
- `GemmFp8BlockScaledKernel`；
- `GemmW4A16Kernel`；
- `GemmW4A16DecodeKernel`；
- `GemvKernel`。

每条 observation 保存 pytest node ID、实际 kernel class/config 和调用 tensor shape/dtype。该机制只证明
“首个 kernel 边界”，不能自动证明测试后续没有第二个 kernel；因此必须经过单-kernel disposition 核对后
才能成为 numeric fixture。

全量 `tests/ops -m smoke` 的最终结果为：2684 passed、14 skipped、5 failed、1097 deselected；1901 条
真实 dispatch observation 覆盖 202 个 class，其中 191 个属于 production static inventory，另 11 个是
测试 stand-in/fake class。5 个失败集中在 SiLU/Sigmoid 的直接编译路径，未被误归类为 adapter 缺陷。

## 6. 全仓 IR-only 结果

从 191 个 production dispatch class 中各选第一个确定性官方 case，使用真实 kernel object/config 运行 public
adapter IR-only 链。另保留 5 个此前明确配置的 GEMM/attention/reduce/conv/FFT specialization，因此最终矩阵
为 231 行。

| 状态 | 行数 | 解释 |
|---|---:|---|
| `numeric_complete` | 3 | attention periodic II、reduce full-native、conv full-native 已完成现有 cost/TileSight 链 |
| `ir_only_complete` | 1 | 官方 dispatch 的 Conv1x1 重复 specialization；尚未在该行重复 numeric |
| `ir_only_partial` | 141 | semantic 可返回，但 Work/topology/readiness 不完整 |
| `ir_only_failed` | 23 | entry/semantic contract fail-closed |
| `entry_unavailable` | 28 | kernel object 没有统一 `.kernel.get_tir` 或 `.prim_func` surface |
| `not_evaluated` | 35 | 全量 smoke 未实际 dispatch 到该 static class |

partial 的 class-level diagnostic incidence（同一 class 同一 code 只计一次）：

| code | class 数 |
|---|---:|
| `DAG_PHASE_WORK_INCOMPLETE` | 133 |
| `DAG_WORK_POINTWISE_ADDRESS_NONINJECTIVE` | 81 |
| `DAG_STRUCTURAL_POLICY_UNREGISTERED` | 78 |
| `VNEXT_UNKNOWN_EXPRESSION_CALL_EFFECT` | 59 |
| `DAG_STRUCTURAL_SEMANTIC_INCOMPLETE` | 59 |
| `DAG_WORK_OPAQUE` | 59 |
| `DAG_WORK_EXPRESSION_UNSUPPORTED` | 57 |

23 个 fail-closed case 可归成五类事实问题：非有限 literal 11、未绑定 `threads_arg` 7、semantic contract
invalid 2、错误传递 `tile_n` 2、contraction warp tile 维度不满足 1。这里仍只记录，不在扫描期修改。

## 7. 当前数值/CUPTI 对照

| specialization | bound | model | CUPTI 同 scope | error |
|---|---|---:|---:|---:|
| persistent GQA, S=2048 | periodic steady II | 1.973775 µs | 2.123468 µs | -7.05% |
| sum 4096×1024 | full kernel | 5.305449 µs | median 4.768 µs | +11.27% |
| Conv1x1 | full kernel | 2.442778 µs | median 3.600 µs | -32.15% |

Reduce/Conv 复用相同 TileOps revision、shape/config、fresh compile 和锁频 H200 下的 100-launch CUPTI evidence。
Attention 使用 20-launch 完整 kernel CUPTI body，经保留 prologue/epilogue 与 critical-SM steady iteration 数推导
steady II；它不是 CUPTI 直接 phase 计时，矩阵中显式保存该 caveat。

## 8. 当前问题并集（不修）

### OBS-001：TileOps 当前 GEMM dispatch 与既有官方 GEMM anchor 结构不同

当前 `GemmOp` 选择手写 warp-specialized `GemmKernel`。semantic 完整，但 topology readiness 返回
`DAG_STRUCTURAL_POLICY_UNREGISTERED`。这只登记为新结构覆盖缺口；扫描结束前不新增 GEMM 特例或修改
结构策略。

### OBS-002：FFT 仍为多-region/Work 不完整

FFT concrete specialization 返回 partial，包含非单射 pointwise 地址、Work incomplete、multi-launch FFT
topology/workload 未注册等 diagnostic。它与既有问题台账一致，本轮不做 FFT hotfix。

### OBS-003：静态 Op→kernel 关系仍有 unresolved

34 个 kernel 未关联、16 个 Op 只有 unresolved kernelish reference。需在动态 dispatch 结束后区分
base/private class、动态选择和扫描器漏报；不能直接从支持率分母删除。

### OBS-004：源码 extern 候选不能直接排除

`GQAFwdFP8Fa3ContractPtxAccBN224WsTmaVKernel` 与
`GQAFwdWsPersistentCausalKernel` 在源码可达 helper 中出现 `call_extern`。后者的首批 concrete case 却能
形成 complete IR-only report，说明排除必须使用 concrete TIR evidence，不能使用源码 grep。

### OBS-005：dispatch observation 只截获第一个 kernel

这是有意的安全边界，不是完整多-kernel profiler。无法证明为 single-kernel 的 case 标记
`multi_kernel_or_unresolved`，不把首个 kernel 时间冒充 Op 时间。

### OBS-006：TileOps kernel 对象没有统一 PrimFunc surface

83 个 observed class 的真实执行入口是带 `.prim_func` 的 `_compiled_fn`，80 个使用原始 `.kernel.get_tir`，
28 个两者都不具备。需要在扫描后设计通用 kernel-entry protocol；不得为 attention/MoE/linear-attention 等
family 写名称分支。

### OBS-007：非有限 literal 不能进入当前 ValueExpression

pool、`isinf`、`nan_to_num`、cumsum 等 11 个 class 在 semantic extraction 时遇到 `inf/-inf/nan` sentinel，
当前严格 JSON/finite literal contract fail-closed。需要统一定义特殊浮点 literal 的事实表达和 codec 边界。

### OBS-008：JIT specialization key 与实际 builder signature 未统一

Dropout/Rope 的 `threads_arg` 以及 Softmax/LogSumExp 的 `tile_n` 显示 TileOps config、已绑定 compiled object 与
原始 JIT signature 之间缺少统一投影。扫描器不得靠反复试参做绿；后续应由 kernel-entry protocol 给出真实
materialization call 或 materialized PrimFunc。

### OBS-009：Work 与结构缺口是跨 family 的共同问题

133 个 class 有 phase Work incomplete，81 个出现非单射 pointwise address，78 个没有 structural policy，
59 个含未知 expression call/opaque Work。这是基础 value/access/control/domain 解释能力的问题，不应拆成
133 个 kernel hotfix。

## 9. 尚未执行

- 扫描结束后按共同根因形成系统修改设计。
- 对系统修改设计做独立审查；通过后才解冻 production source；
- 修改后重跑同一 231 行矩阵，新增数值支持时再扩充 CUPTI 同 scope evidence。
