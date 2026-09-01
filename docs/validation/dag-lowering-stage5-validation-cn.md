# DAG lowering Stage 5 验证记录

> 日期：2026-09-01  
> 设备：锁频 1500 MHz 的 NVIDIA H200（132 SM）  
> TileLang：0.1.12，目标 `sm_90a`  
> 状态：三轮独立审查完成，最终 `STAGE PASS`；Stage 5 已通过实施验收

## 1. 本阶段交付边界

Stage 5 在 Stage 4 已冻结的 `CalibrationRequirement` 之上增加数值 cost，数据流是：

```text
official Phase.work
  + Stage-4 CalibrationRequirement
  + versioned WorkCostProfile
  + optional official WaveCostContext
  -> TileLangWorkloadCostOracle
  -> Timing(latency, ResourceTiming...)
  + PhaseCostEvidence
```

`costs.py` 不读取 TileLang TIR、generated CUDA、binary metadata、旧 graph/backend 或 private structural projection。它也不能改变 phase、actor、dependency、carry、pipeline、resource order、component selection 和 calibration-key skeleton。所有 production `Phase` 仍保持 `timing=None`；Timing 只由 oracle 在调用时返回。

每条完成的 evidence 记录 phase、component、calibration、profile/source/payload digest、完整 key digest、wave-context digest、completion latency 和逐 logical-resource service time。匹配规则要求 Stage 4 key 的每个字段恰好属于以下一类：

- exact selector；
- 数值变量；
- 带明确 claim 的可审计 invariant。

缺模型返回 `partial`；多个模型同时匹配、official Work 与冻结 key 不一致或 composition 失败均返回 `failed`。readiness 不因缺 calibration 而被改写，仍保持 Stage 4 的 `complete_except_cost`。

## 2. Calibration pack

首个 pack 为 `h200-sm90a-1500mhz-work-v1`，profile digest：

```text
018e96466bda4d1b73e33e02fcd0a7953bfc16431bcbf3027bdc6990c0eec88a
```

它包含 18 个带 SHA-256 的 source payload、16 个 workload model 和一份完整 wave-context contract。其中 6 个 source 是明确排除在参数拟合之外的 held-out CUPTI workload；loader 禁止 model 或 composite calibration 依赖这些验证源。来源按真实性明确区分：

| 工作 | 来源 | 模型方式 |
|---|---|---|
| pointwise arithmetic | 本轮锁频 H200、CUPTI activity | dependent-chain slope |
| compare/conversion | 本轮锁频 H200、CUPTI activity | dependent-chain slope |
| `exp2` / `tanh` SFU | 本轮锁频 H200、CUPTI activity | dependent-chain slope |
| sum/max reduction | 本轮锁频 H200、CUPTI activity | 按 reduction-axis extent 选择 repeated workload slope；输出行数可外推 |
| tensor contraction | 已有 H200 CUPTI workload calibration + TileSight capacity | workload latency 与 device service 的最大值 |
| transfer | 已有 H200 TMA calibration + TileSight H200 capacity | bytes / device bandwidth；local path 使用对应 capacity |

本轮 harness 不创建 CUDA event。每次 capture 使用不同输入 slab；setup load 和最终 store 位于拟合 serial loop 之外；Nsight Systems 的 CUPTI kernel activity timestamp 是计时来源。扫描 `chain_iterations={4,8,16,32,64,128}`，每点 20 次 capture，并保存代表性 generated CUDA 及其 digest。

主要拟合结果：

| workload | domain | slope / repetition | R² |
|---|---:|---:|---:|
| arithmetic | 64×128 | 46.658 ns | 0.999694 |
| compare/conversion | 64×128 | 190.666 ns | 0.999995 |
| exp2 chain | 64×128 | 373.798 ns | 1.000000 |
| tanh chain | 64×128 | 4533.324 ns | 0.999998 |
| reduce sum | 64×128 | 274.700 ns | 0.999996 |
| reduce max | 64×128 | 274.264 ns | 0.999986 |
| reduce sum | 8×1024 | 912.451 ns | 0.999860 |

`clear=True` reduction 没有被静默视为 `clear=False`。reduction 主体使用实测 slope，clear 部分显式组合本轮实测 pointwise assignment 系数；模型 validity 记录这一组合来源。Conv 的 `transpose_b=False` generic contraction 使用同一 achievable tensor-capacity/profile，并明确标成 operand-orientation migration assumption，而不是声称它是独立实测 workload。

原始 profile、拟合 summary 和 generated CUDA 位于 `artifacts/h200-work-calibration-20260901/`；可安装 payload 位于 `calibration_packs/h200-sm90a-1500mhz-work-v1/`。loader 同时验证 manifest digest、全部 source payload digest、composite source 的输入 digest，以及每个 model parameter 到 source JSON pointer 的逐字段投影。

### 2.1 真正未参与拟合的 shape 验证

[held-out gate](../../artifacts/dag-lowering-stage5-heldout-validation-h200.json) 使用独立测得的 32×128 CUPTI slope 验证只由 64×128（reduction 另含 8×1024 轴宽）建立的模型。验证数据不进入 parameter source，也不能被 composite source 引用：

| workload | measured | predicted | relative error | gate |
|---|---:|---:|---:|---:|
| arithmetic | 23.445 ns | 23.329 ns | 0.49% | ≤3% |
| compare/conversion | 105.327 ns | 95.333 ns | 9.49% | ≤12% |
| exp2 chain | 243.957 ns | 186.899 ns | 23.39% | ≤25% |
| tanh chain | 2224.862 ns | 2266.662 ns | 1.88% | ≤3% |
| reduce sum | 166.842 ns | 137.350 ns | 17.68% | ≤21% |
| reduce max | 170.201 ns | 137.132 ns | 19.43% | ≤21% |

这些门限记录的是当前 workload-level 模型经独立数据验证后的适用误差，不把 held-out 结果反向用于调参。未定标的 reduction-axis extent 会 fail closed，不按总操作数盲目外推。

## 3. 五类 anchor cost gate

[Stage 5 H200 gate](../../artifacts/dag-lowering-stage5-cost-gate-h200.json) 从 frozen manifest 重新构造五个真实 PrimFunc，再走 Stage 1–5 全链路。结果：

| anchor / request | phase 数 | cost |
|---|---:|---|
| GEMM periodic | 3 | complete |
| GEMM full-native | 6 | complete |
| persistent Attention steady-middle periodic | 34 | complete |
| Reduce full-native | 5 | complete |
| Conv1x1 full-native | 8 | complete |
| FFT | 0 | 不请求模型；保持 not-ready |

gate 另外验证：

- evidence 与 selected phase 一一对应；
- evidence logical resources 与 Stage 4 component declaration 完全相等；
- profile/key/context digest 全部存在且一致；
- production phases 全部仍为 `timing=None`；
- FFT 不会因为 profile 存在而被伪造为可建模。

Stage 0–5 联合回归为 `118 tests passed, 1 skipped, 196 subtests passed`。纯 cost tests 还覆盖 source/composite tamper rejection、parameter/validity projection、完整 key/context partition、真实 held-out pointwise/reduction shape、环境 target/version/clock、dtype validity、transfer completion floor、wave context binding、missing/ambiguous/malformed model 与 official Work kind/FLOPs/bytes mismatch。日志见 [Stage 5 tests](../../artifacts/dag-lowering-stage5-tests-h200.txt)。

全量回归共运行 547 tests，结果为 538 passed、2 failed、7 skipped、309 subtests；仅剩 Stage 0 已冻结的两个既有失败：Python 3.12 缺少测试所调用的 `assertEndsWith`，以及跨平台 fixture 换行导致 byte digest 不同。第一次全量运行曾发现旧 calibration registry 会把共享目录中的新 Work profile 误读为旧 `entries` schema；现已在旧 registry 的发现边界按其支持的 `schema_version=0.3` 隔离，并新增回归测试。修复后没有 Stage 5 新增失败。日志见 [full suite](../../artifacts/dag-lowering-stage5-full-suite-h200.txt)。

[wheel gate](../../artifacts/dag-lowering-stage5-wheel-gate.json) 使用 `pip wheel --no-deps` 构建，并在 fresh `--target` 目录安装。安装后只从 wheel data 的 `share/tilesight-for-tilelang/calibration_packs/` 自动定位并完整验证 16 models / 18 sources（含 6 个 held-out sources），不依赖 checkout 路径。

## 3.1 首轮独立审查后的合同修正

首轮 reviewer 指出的五项 blocker 均没有通过局部特判处理：

1. official `Work.kind/flops/bytes` 现在和 Stage-4 key 一起逐字段验证，不再只核对 attrs；
2. profile 与真实 target、GPU、锁频、SM 数、TileLang version 必须匹配，wave context 由 versioned contract 完整划分为 variable/invariant 字段；
3. 只有“没有匹配模型”是 `partial`，歧义或已匹配模型内部缺字段一律是 `failed`；
4. pointwise completion latency 按 `ceil(elements / phase_threads)` 的 lane span 计算，并以真实 32×128 CUPTI slope做 held-out gate；
5. manifest 参数必须是 digest-bound source 的精确 JSON-pointer 投影，pointwise/reduction composite source 的输入依赖也逐 digest 验证。

第二轮复审另发现 capacity service 不能直接等同于 transfer completion latency：小型 fragment copy 的设备容量份额可低于一个时钟周期，但 phase 不可能亚周期完成。transfer source 与 parameter projection 现已增加 H200 clock period，公式为 `latency=max(capacity_service, clock_period)`，`ResourceTiming.service_time` 仍保留原 capacity service。H200 gate 对所有 transfer phase 检查该下限；最小 completion 从 0.273 ns 收紧为 0.667 ns。

所有影响行为的 model validity 也已改为 source projection。pointwise source 明确记录：float32 为实测域，bool/float16/int32 复用 operation-category coefficient 是尚未独立测量的迁移假设；因此未来扩大到 float64 不能只修改 manifest envelope。tensor orientation 与 reduction axis/row-scaling validity 同样由 digest-bound payload 投影。

calibration 还暴露了一个 Stage-4 key 合同缺口：phase-local parallel width 不能总是等于物理 CTA threads。当前由 actor assignment 统一推导——CTA actor 使用 semantic launch threads，Hopper warpgroup actor 使用 128 threads；因此 256-thread warp-specialized attention 的 consumer phase key 为 128，而不是在 cost oracle 中按 kernel 名称修补。这个 key skeleton 修正后，Stage 2 contract、Stage 3 topology 与 Stage 4 readiness gate 已全部重跑并通过，证据分别为 `dag-lowering-stage5-stage2-contract-rerun-h200.json`、`dag-lowering-stage5-stage3-topology-rerun-h200.json` 和 `dag-lowering-stage5-stage4-readiness-rerun-h200.json`。

## 4. 尚未由 Stage 5 声称的能力

Stage 5 只证明每个 requested phase 都能得到可审计 Timing，并未执行 TileSight 的 periodic/native scheduler，也没有发布 kernel-duration estimate。以下属于 Stage 6：

- 把同一 oracle 绑定到 TileSight 提供的每个 official wave context；
- 调用 `KernelIR.lower_periodic` 和 `model_native`；
- 发布 GEMM periodic II 与 full-native duration；
- 发布 Attention 14 个 steady-middle descriptor 的 II；
- 发布 Reduce/Conv full-native duration；
- 用 CUPTI 只比较相同口径的完整 kernel duration，不反推 phase ground truth。

因此当前 `complete` 的准确含义是“冻结结构下 cost coverage 完整”，不是“Stage 6 最终延迟已经验收”。

## 5. 最终独立审查

第三轮独立审查给出 `STAGE PASS`，无阻断项。审查者独立验证了 source payload 重建后逐文件零差异、profile/held-out/wheel digest 一致、fresh wheel 数据定位、CUPTI-only harness、transfer completion floor、官方 Work identity、环境/context 合同、failure classification、production `timing=None` 以及 Stage 2–4 重跑证据。

审查留下两项非阻断扩展 guard：未来开放非默认 actor assigner 时，为新增 actor scope 建立显式 phase-width 映射并对未知 scope fail-closed；未来增加 reduction calibration 时，显式断言 supported axis extent 集与 axis model key 集一致。当前默认 assigner 只有 CTA/warpgroup，发布 pack 的 reduction 两集合也已一致，因此二者不影响 Stage 5 验收。
