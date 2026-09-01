# Semantic DAG lowering Stage 7 实施计划

> 状态：实施中
> 基线：`0cd00f9`

## 1. 目标

Stage 7 只完成切换与收口：三层 Python API 和 CLI 改为调用已经验收的
Semantic Fact IR → readiness → official TileSight numeric 路径；发布 TileOps
kernel-level coverage；在生产 caller 为零后删除旧 graph/backend。

它不增加新的 workload 特例，不为 multi-kernel Op 建模，也不以 legacy fallback
填补 calibration 缺口。

## 2. 公共调用契约

函数名和入口层级保持：

1. `profile(file=..., function=...)`；
2. `profile_tilelang_kernel(kernel, ...)`；
3. `profile_primfunc(prim_func, ...)`。

CLI 仍只是 `profile(...)` 的隔离 worker 入口，`report.json` 是唯一数据通道。
v0.3 删除 `fallback_policy`：新路径只有严格、证据完备的数值结果，不存在
capacity/legacy fallback。旧 request protocol 和旧 report schema 必须显式拒绝。

报告升级为 data-only vNext schema，包含：

- census 与完整、带类型标签的 Semantic Fact IR；
- semantic analysis 与 TileSight readiness；
- official TileSight numeric summary；
- calibration、entry、compilation、device 与 stage provenance；
- typed diagnostics。

live `KernelIR`、`RegionIR`、`PeriodicDAG` 和 TileSight native result 只存在于低层
Stage-6 API，不进入 Python public report、CLI、cache 或 JSON。

## 3. 数值边界

`numeric_scope` 是 `LoweringRequestTemplate/LoweringRequest` 的 typed 字段，来源于
结构事实：普通 periodic mainloop、persistent homogeneous steady-middle、full-native
kernel duration。不得根据 request 名或 case 名推断。

`ir_only=True` 返回 semantic/readiness，model stage 为 unrequested/skipped。
正常模式要求 compilation、H200 device identity、work-cost profile 三个环境边界可审计；
失败时不调用 numeric，但保留已经产生的事实与 readiness。

## 4. TileOps 全库盘点

这里必须区分“发现容器”和“分析对象”：

- `Op` 只是发现容器（discovery container），用于提供可复现的构造参数并暴露
  `iter_kernels()`；
- `Kernel` 才是唯一的 profile unit。每个 kernel 独立 materialize TIR、建立事实树、
  判定 readiness，并产生独立的数值结果与诊断；
- `Op -> kernel` 只是一条 provenance relation，不能成为 profile 的主键，也不能把
  任一 kernel 的状态提升为 Op 的状态；
- 同一 Op 发现多个 kernel 时必须形成多条并列的 `KernelProfileRecord`。Stage 7 不推断
  它们的运行顺序，不求和，也不报告 Op 总延迟。

全库盘点是 observation-only 阶段：期间冻结 decoder、topology、Work、cost 与 assembly
生产逻辑。失败只登记事实、诊断、复现和候选共同根因；完成问题并集并另行评审系统方案
之前，不得为单个 kernel 增加分支或 matcher。

扫描分两层：

1. 静态 inventory 枚举 `src/tileops/ops` 的 `Op` 子类，每项必须得到稳定 disposition；
2. 动态 fixture registry 只实例化已登记入口，并以 `Op.iter_kernels()` 发现 kernel；
3. 每个能 materialize TIR 的 kernel 独立形成 kernel ID、事实树、readiness 与 profile；
4. coverage 的主体是扁平的 `kernel_profiles`；每一项保存稳定的 kernel class/config
   身份、TIR structural hash、独立状态和独立数值结果。另设 `discovery_relations`
   保存 `Op -> kernel profile IDs`，只用于追溯发现来源；
5. 汇总计数以 `discovered_kernel_count`、`profiled_kernel_count`、
   `complete_kernel_count` 为验收指标。`discovery_container_count` 只是 inventory 数字，
   不是功能覆盖率。

不得经过 `op.forward()`，不得把 torch 数据准备或 autotune helper 当作被分析 kernel。
多 kernel Op 的各 kernel 可以分别分析，但 Stage 7 不把它们组合成 Op 总延迟；缺少可复现
constructor fixture、kernel 无法 materialize、extern opaque 与环境不满足分别报告，不能静默丢弃。

## 5. Legacy 退出

先生成 source/test/docs 三类引用清单。公共切换后，以下生产模块必须 caller 为零并删除：

- legacy semantic projector/decoder registry；
- primitive graph 与 GEMM schedule producer；
- old TileSight bridge/model backend/outcome；
- 只服务上述路径的 actor/dependency/phase/region/periodic/state projector。

历史文档和 artifact 只能作为 migration inventory，不能拥有 adapter、codec 或 fallback。

## 6. Gate

1. request/numeric scope 不依赖 case ID 或 request-name parsing；
2. public Python report 与 CLI JSON payload 完全相等；
3. 旧 worker/report schema 显式拒绝；
4. 全库 inventory 每个候选 Op 有 disposition，每个 discovered kernel 有独立 coverage；
5. `rg`/AST caller gate 证明被删 legacy production caller 为零；
6. fresh wheel install、CPU full suite、五类 structural gate 通过；
7. H200 fresh compile 的 GEMM/Attention/reduce/conv numeric 与 FFT opaque gate 通过；
8. 独立 session 审查达到 CODE PASS。
