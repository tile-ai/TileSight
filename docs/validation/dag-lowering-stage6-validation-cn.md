# DAG lowering Stage 6 验证记录

> 日期：2026-09-01
> 设备：锁频 1500 MHz 的 NVIDIA H200（132 SM）
> TileLang：0.1.12，目标 `sm_90a`
> TileSight revision：`48e4158459bee5df830ae4ab7dda541edaa3dc4d`
> 状态：实现、H200/CUPTI gate 与独立代码复验均已完成（`CODE PASS`）

## 1. 本阶段解决的缺口

Stage 4 已经能够从 semantic facts 私有组装 official `KernelIR/RegionIR`，Stage 5 已经能够为每个 official `Phase.work` 返回带来源的 `Timing`。Stage 6 不再解释 TileLang，也不修改 phase、dependency、actor、resource order 或 calibration key；它只完成以下链路：

```text
SemanticAnalysisReport
  + TileSightReadinessReport
  + WorkCostProfile / WorkCostEnvironment
  -> private official IR assembly
  -> TileLangWorkloadCostOracle
  -> KernelIR.lower_periodic / model_native
  -> TileSightLoweringResult
```

`build_stage6_lowering_results(...)` 是本阶段的低层 numeric entry。Stage 7 才把它接入用户的 file/function Python API 与 CLI。

## 2. 结果与对象边界

现有 `lowering/contracts.py` 和 JSON codec 继续保持 data-only，不允许 TileSight runtime object 进入。新增 `lowering/results.py` 单独拥有运行时结果：

- `PeriodicArtifact` 只公开 official `PeriodicDAG`、constructive schedule 和不可执行 summary；为调用 official API 而创建的 projected `KernelIR/RegionIR` 不可见；
- `FullNativeArtifact` 保存真正传给 `model_native` 的 `KernelIR/RegionIR`、`NativeExecutionBinding` 与 `NativeModelResult`；
- `TileSightLoweringResult` 的六个状态轴、overall、artifact kind、error code 全部必须与唯一的 `derive_result_state(...)` 决策相等；
- incomplete cost 禁止 cost-bearing official call；外部 scheduler/executor 异常转成 adapter-owned `EXTERNAL_COMPONENT_FAILED` result，不从日志文本推断错误类型；
- live numeric result 被 data-only codec 显式拒绝。

periodic 采用 TileSight `schedule_periodic_dag(SearchConfig(strategy="auto"))`，发布 best constructive witness，同时保存 best/worst、三个 lower bound、search completeness、phase starts 和 resource orders。本轮所有 anchor 的 resource order 已冻结，因此搜索均为 exhaustive，best=worst；这不是对未来任意 graph 的默认断言。

full-native 使用 request 中冻结的 `NativeExecutionBinding`；`kernel_launch_s=host_dispatch_s=0`，所以数值口径是 kernel duration，不含 host dispatch。Stage 5 的 `coverage()` 只作 readiness preflight；每次 Stage 6 official call 前都会开启新的 call-scoped audit session。`model_native` 创建的所有 wave-bound view 只共享该 session，且后置条件要求其实际消费的 phase ID 集合与 request 选中的 phase 集合完全相等。因此结果中的 cost evidence 是 official executor 实际消费的 evidence，既不是 preflight 残留，也不是调用后重新估算。

## 3. Official API 数值结果

[H200 official gate](../../artifacts/dag-lowering-stage6-official-gate-h200.json) 从 manifest 中的五个 direct JIT factory fresh 重建 PrimFunc，再顺序执行 Stage 1–6。profile digest 为：

```text
018e96466bda4d1b73e33e02fcd0a7953bfc16431bcbf3027bdc6990c0eec88a
```

| case / request | official API | 数值结果 | scope |
|---|---|---:|---|
| GEMM periodic | `KernelIR.lower_periodic` + scheduler | 0.381954 µs II | K mainloop steady II |
| GEMM full-native | `model_native` | 7.496063 µs | kernel duration，1 wave |
| Attention 14 regions | `KernelIR.lower_periodic` + scheduler | 每个均 1.973775 µs II | homogeneous KV middle only |
| Reduce full-native | `model_native` | 5.305449 µs | kernel duration，4 waves |
| Conv1x1 full-native | `model_native` | 2.442778 µs | kernel duration，1 wave |
| FFT | 不调用 | 无 | `fft.unresolved` not-ready |

Attention 的 14 个 descriptor 分别调用 official API，均有独立 DAG/artifact；它们在冻结 anchor 下给出相同 II。该结果不包含 first/last/repeated-finalize、persistent work assignment、waves 或整 kernel latency。

实际 context binding 也闭合：GEMM/Conv 分别产生一个 official underfilled-wave context；Reduce 的 512 个 work units 在 132 SM 上产生 full 与 underfilled 两种 context，因此 5 个 phase 共留下 10 条、两个 context digest 的 official-wave evidence。periodic 结果明确使用 `calibration_reference` context，因为 official periodic scheduler 不执行 grid wave binding。tracked gate 不只保存 context 数量或 digest，还逐项发布 `wave_kind`、physical/logical slots、active SM/slots、residency、work units、topology 与 estimate scope；manifest 冻结同一组字段并作无序精确比较。

所有 Stage 6 数值 reference 都与固定 TileSight revision 和 profile digest 绑定。manifest 分别冻结 GEMM periodic II、GEMM full-native duration、Attention 14 个 middle-II、Reduce full-native duration 与 Conv full-native duration，并统一使用 `relative_tolerance=1e-7`、`absolute_tolerance_s=1e-12`。official gate 对每个结果执行 `math.isclose`；CUPTI 相对误差仍只报告，不参与这一确定性模型回归 gate。

## 4. CUPTI 同口径比较

正式计时只来自 Nsight Systems 的 CUPTI kernel activity timestamp。每个 case：

- 使用一个此前不存在且初始 entry count 为 0 的 `TILELANG_CACHE_DIR`；编译后各产生 12 个 cache entries；
- 直接实例化 manifest 对应的 JIT factory 与 specialization，不经过 TileOps `op.forward()`；
- 5 次 warmup，100 次 captured launch；每次读取不同的预分配输入 slab；
- `cudaProfilerStart/Stop` 只界定 capture range；代码没有创建 CUDA event；
- GPU capture 前后均为 P0、1500 MHz，证据见 [before](../../artifacts/dag-lowering-stage6-gpu-state-before.csv) 与 [after](../../artifacts/dag-lowering-stage6-gpu-state-after.csv)。

| case | model | CUPTI p10 | CUPTI median | CUPTI p90 | relative error |
|---|---:|---:|---:|---:|---:|
| GEMM 1024³ | 7.496 µs | 13.408 µs | 13.536 µs | 14.179 µs | -44.62% |
| Reduce 4096×1024 | 5.305 µs | 4.736 µs | 4.768 µs | 5.216 µs | +11.27% |
| Conv1x1 | 2.443 µs | 3.552 µs | 3.600 µs | 3.776 µs | -32.15% |

按冻结计划，误差只报告、不作为 structural gate，也不使用完整 kernel duration 反向拟合 calibration。这里证明的是 adapter 已经把同一 semantic graph、Work cost 和 official TileSight executor 接成可运行闭环；结果同时显示 achievable-bound 风格模型对不同 kernel 的现实误差仍有明显差异。

原始 `.nsys-rep`、SQLite、trace CSV、metadata 和 fresh compile cache 保留在 H200 工作目录，不进入 Git；tracked gate 保存 100 条样本统计、generated CUDA SHA-256、fresh-cache counts、环境、模型结果和误差。复现实验入口为：

- `experiments/drivers/dag_stage6_anchor_cupti.py`
- `experiments/harnesses/run_dag_stage6_anchor_cupti.sh`
- `experiments/reproducers/gate_dag_lowering_stage6_official.py`

## 5. 测试与打包

- Stage 0–6 联合回归：`130 passed, 1 skipped, 206 subtests passed`，详见 [stage tests](../../artifacts/dag-lowering-stage6-tests-h200.txt)；
- 全量回归：`550 passed, 2 failed, 7 skipped, 319 subtests passed`，详见 [full suite](../../artifacts/dag-lowering-stage6-full-suite-h200.txt)；
- 两个失败仍是 Stage 0 已冻结的既有环境基线：Python 3.12 没有测试调用的 `assertEndsWith`，以及跨平台 fixture 换行 byte digest 不同；没有 Stage 6 新增失败；
- fresh wheel 安装检查通过：`results.py`、numeric entry 和 calibration pack 均从 install root 加载，16 models / 18 sources / 6 held-out sources，详见 [wheel gate](../../artifacts/dag-lowering-stage6-wheel-gate.json)。

## 6. 本阶段没有声称的能力

- 不合成 persistent Attention 的 full-grid/kernel latency；
- 不为 FFT opaque extern 伪造 Work 或 cost；
- 不根据 CUPTI kernel duration 修改 phase latency；
- 不把 projected periodic container 暴露给 `model_native`；
- 尚未把 numeric entry 接入公共 file/function API 和 CLI，也尚未删除 legacy graph/backend；这些属于 Stage 7。

## 7. 独立复验

独立审查先后用数值漂移、context 字段漂移、缺失单个 `(context, phase)` pair、重复 context、重复 resolution identity，以及 `NaN`/`Inf` reference/tolerance 做突变。最终实现全部 fail closed：official consumption 必须精确等于 `selected_phase_ids × concrete_context_digests`，manifest 数值字段必须有限，external scheduler/executor 异常始终返回 typed result。审查结论为 `CODE PASS`；最终 tracked artifacts 均在该冻结实现之后重新生成。
