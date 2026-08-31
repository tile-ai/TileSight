# DAG lowering Stage 4 验证记录

> 实现提交链：`672076c..ee70026`
> 验证设备：NVIDIA H200，沿用 Stage 0–3 固定环境  
> TileSight revision：`48e4158459bee5df830ae4ab7dda541edaa3dc4d`  
> 状态：Stage 4 clean-checkout gate 与独立 CODE review 均已通过

## 1. 本阶段完成的边界

Stage 4 将 Stage 3 的 cost-free structural projection 解释为 TileSight 可消费、但仍不含数值 Timing 的静态程序：

```text
SemanticProgramTree
  -> LogicalWorkSpec
  -> modeling actor / resource order / pipeline release binding
  -> official TileSight KernelIR / RegionIR
  -> StructuralProbeOracle
  -> TileSightReadinessReport(complete_except_cost | not_ready)
```

实现保持以下职责分离：

- `TileLangSemanticInterpreter` 只依据 semantic facts 计算 transfer bytes、contraction FLOPs、pointwise operation histogram 和 reduction work；
- cost-free component registry 只声明可接受的 Work schema、logical resource、context 与 calibration-key skeleton，不读取 calibration payload；
- actor assigner、resource-order binder 和 deferred pipeline-release resolver 分别形成可审计的数据合同；
- assembler 是唯一同时接触 private structural projection 与 official TileSight object 的边界；
- production `Phase` 始终使用 `timing=None`，probe 结果只证明结构可被 official API 接受，不作为性能结果发布。

## 2. 本轮加固

### 2.1 纯外部表达式

TileOps softcap 在固定 TileLang 版本中把 tanh 表达为：

```text
(tirx.call_extern, tl::tileops_tanh_approx_f32, v1)
```

新增的版本化 registry 只对该精确三元组赋予 `sfu.tanh.approx.f32` 语义。它只作用于表达式位置；未知 expression extern 和所有未注册 statement extern 仍保存 typed payload、产生 opaque operation 与稳定 diagnostic，不会被当作零成本计算。

softcap=50 的真实 persistent GQA 重新达到 semantic/work/topology 三项 complete，并通过 14 个 steady-middle descriptor 的 official periodic probe。相对 softcap=0 基线，所有非 pointwise Work 完全相同。pointwise 差分也被独立约束：移除 4 个原先融合 causal-mask 的 work，新增 8 个 tanh work、4 个独立 scale/write work 和 6 个标量准备 work；不再只检查“出现了 tanh”。

### 2.2 Work footprint 与 multiplicity proof

pointwise unique-byte projection 只接受对 Work-owned axes 可证明注入的地址映射。当前证明子集覆盖满列秩仿射映射和可证明无损的整数 widening cast；`mod`、`floordiv`、乘零、同名嵌套轴、非 point access region 和 narrowing cast 均返回 `DAG_WORK_POINTWISE_ADDRESS_NONINJECTIVE`，不以 axis-name presence 猜测唯一地址数。

`WorkDomainOwnership` 以 `(axis_fact_id, slice_spec)` 为所有权单位。同一 axis 的不同 slice 可以被合同表达；Stage 4 尚未实现 partial-slice 数值投影，因此任何与 operation domain 相交的非 whole-axis slice 都稳定返回 `DAG_WORK_DOMAIN_SLICE_UNSUPPORTED`，不会静默按整轴计算。

每个 multiplicity mirror 同时绑定：target path、实际值、axis fact、applied owner 和必要的 slice fields。`required` 直接由同一份 expected-binding 表产生，覆盖 Work domain/identity、periodic/region、persistent first/middle/last/finalize、blockIdx 与 threadIdx。gate 已覆盖 extent mutation、mirror deletion、mirror reparent、owner flip 和跨 schema 搬移；路径存在但归属错误同样拒绝。

### 2.3 semantic-storage SSA

TileSight v0 的一个 logical `Buffer` 只允许一个 semantic writer。Assembler 因此先完成 semantic-storage SSA：

- pipeline slot-family 成员先归一到同一 semantic storage identity；
- 每个 reaching definition 生成一个 versioned TileSight `Buffer`；
- 每个 version 共享 `alias_group`，但最多只有一个 writer；
- read 绑定当前 phase 之前最近的 reaching version；没有先前 writer 时绑定 input version；
- pipeline acquire 使用 producer 写出的 version，`slots` 和 `PipelineBuffer.capacity` 均来自 Stage 3 的证明；
- RAW/WAR/WAW 与 loop carry 仍由 Stage 3 的显式 dependency/carry 合同表达，不从 official API 反推。

H200 gate 的 periodic assembly 观测如下：

| case | descriptor 数 | versioned buffer 总数 | 最大 writer/buffer | pipeline capacity |
|---|---:|---:|---:|---|
| GEMM | 1 | 6 | 1 | 3, 3 |
| persistent Attention | 14 | 728（14 个同构实例合计） | 1 | 每实例 2, 2 |

## 3. 五类 anchor readiness

[Stage 4 readiness gate](../../artifacts/dag-lowering-stage4-readiness-gate-h200.json) 状态为 `pass`：

| anchor | analysis | request | official probe |
|---|---|---|---|
| GEMM | complete / complete / complete | periodic + full-native | 两者通过 |
| persistent GQA | complete / complete / complete | 14 个 steady-middle region 组成一个 periodic request | 通过 |
| Reduce | complete / complete / complete | full-native | 通过 |
| Conv1x1 | complete / complete / complete | full-native | 通过 |
| FFT C2C | semantic complete / Work opaque / topology partial | `fft.unresolved` | 不运行，稳定 `not_ready` |

因此 Stage 4 的五个可执行 request 均为 `complete_except_cost`。这表示 semantic、Work、topology、actor、resource order、release、launch 与 official static assembly 已闭合；它不表示已经存在数值性能预测。FFT 没有注册 aggregate multi-launch Work/topology，所以不会触发 probe、cost 或 model。

## 4. H200 门禁

[Stage 0–4 联合测试](../../artifacts/dag-lowering-stage4-tests-h200.txt)：

```text
100 passed, 1 skipped, 165 subtests passed
```

[全量非回归](../../artifacts/dag-lowering-stage4-full-suite-h200.txt)：

```text
519 passed, 2 failed, 7 skipped, 278 subtests passed
```

两项失败与 Stage 1–3 冻结基线相同：

1. Python 3.12 的 `unittest.TestCase` 没有测试所调用的 `assertEndsWith`；
2. vNext Phase-0 fixture 的 byte digest 因 Windows/Linux 换行差异失配。

没有新增 Stage 4 回归。

## 5. Stage 5 的进入条件

Stage 4 已通过独立审查，Stage 5 可以开始。它可以为已冻结的 component descriptor/key projector 绑定 calibration payload 并返回数值 cost，但不得改变：

- phase partition、Work attrs 与 multiplicity ownership；
- component selection 与 logical-resource 声明；
- actor/resource order、SSA buffer、dependency/carry 和 pipeline release；
- request scope、launch provenance 或 production `timing=None` 规则。

如果数值 calibration 暴露静态合同错误，必须回退 Stage 3/4 修正并重跑 readiness gate，不能在 CostOracle 中增加结构性 hotfix。
