# Thin DAG Stage P/C 实施报告

> 日期：2026-09-02  
> 目标：不用 kernel family 分类，把 TileLang semantic tree 直接投影成 Work/DAG，并调用 TileSight official new API。

## 1. 本轮完成的链路

```text
TileLang PrimFunc
  → SemanticProgramTree
  → call/effect/access facts
  → phase Work + dependency/periodic region
  → WorkComponentRegistry
  → calibration-bound TileSight DAG
  → official periodic II / full-native latency
```

Stage B 的 67 个 call descriptor 已成为 production semantic extractor 的唯一事实来源。fresh H200 capture 中 1334 个 call occurrence 全部直接为 exact；不存在另一条离线 opaque→exact 改写路径。

普通 pointwise access 采用 achievable-bound 语义：

- 显式 TMA 继续绑定 TMA/transfer component；
- 普通 global LD/ST 按理想 coalesced service 计算；
- 普通 shared LD/ST 按理想无 bank conflict service 计算；
- 不再要求静态证明地址 injective，也不在这一层模拟冲突或 cache hit；
- logical request bytes 与 unique/cache traffic 明确不是同一事实。

Pointwise phase 可以同时携带 CUDA/SFU compute 与 memory service，phase latency 由这些资源 service 的可重叠上界组合，不需要拆成 kernel-family 特例。

## 2. H200 全仓结果（calibration 补齐前基线）

环境为 183 服务器锁频 H200，SM clock 1500 MHz。对冻结 reconciliation 中 191 个真实 TileOps kernel class 各运行一个官方 pytest specialization，停在第一个 kernel launch 边界，不执行被测 kernel。

| 项目 | 数量 |
|---|---:|
| 扫描 kernel class | 191 |
| 成功 materialize 并进入 adapter | 172 |
| TileOps entry 暂不可用 | 19 |
| 数值 complete kernel class | 81 |
| partial kernel class | 91 |
| 数值 complete request | 92 |
| 仅缺 calibration 的 request | 59 |
| official numeric failed | 0 |

两个多 periodic-region 的 recurrence kernel 初次暴露了通用装配错误：assembler 只把第一个 periodic region 的 phase 放入 cost-consumption 后置条件，TileSight 实际消费了全部 region。修复为按 request 中全部 periodic region 展平 phase 后，`DeltaNetDecodeKernel` 与 `GLADecodeKernel` 均 complete；该修复没有按 kernel 名称或 family 分支。

代表结果：

| kernel | scope | TileSight estimate |
|---|---|---:|
| `GemmKernel` | full native body | 12.470326 µs |
| `GemmKernel` | periodic selected II | 1.140059 µs |
| `GQAFwdWsPersistentCausalKernel` | periodic selected II | 1.973775 µs |
| `DeltaNetDecodeKernel` | two periodic regions | 0.062325 / 0.064366 µs |
| `GLADecodeKernel` | two periodic regions | 0.052765 / 0.069458 µs |

机器可读汇总为 [tileops-thin-dag-numeric-summary.json](../manifests/tileops-thin-dag-numeric-summary.json)。它绑定一次 191-class full capture 和一次两反例修复后的 override capture，并保存每个 kernel 的 request scope、latency/II 与 diagnostic。

## 3. Calibration 闭环后的状态

锁频 H200 workload microbenchmark 补齐后，对原有 calibration-only kernel 做 fresh compile/CUPTI-bound
重放，并按 kernel class 覆盖回全量扫描。结果为：

| 项目 | 数量 |
|---|---:|
| 静态发现 kernel class | 226 |
| 有官方 concrete fixture | 191 |
| 成功进入 adapter | 172 |
| 完整产出 latency | 137 |
| 仍为 readiness partial | 35 |
| `DAG_COST_CALIBRATION_MISSING` | 0 |

补齐内容包括 SFU operation、缺失 reduction thread/axis workload、shared→fragment transfer，以及最后一个
`transpose_A=True, transpose_B=False` contraction orientation。最后一项在 H200 1500 MHz 上的 CUPTI
dependency-chain slope 为 `206.082489 ns`，`R²=0.99999914`，没有复用另一 orientation 的系数冒充实测。

完整实验、pack digest 与证据路径见
[H200 calibration 闭环报告 (frozen history)](https://aisw.aigcic.com/aisw/infra/kt-tilelang/kt-tilesight/-/blob/5fe53208f260e3da1734a34519745f552832474b/docs/validation/h200-work-calibration-closure-cn.md)，机器可读结果见
[tileops-calibration-closure-summary.json](../manifests/tileops-calibration-closure-summary.json)。

## 4. 剩余非 calibration 缺口

剩余项已不再混成“通用 DAG 不工作”：

1. 35 个 concrete kernel 仍为 readiness partial，主要是 symbolic Work/shape、structural proof、multi-launch
   scope，以及少量尚未注册的 semantic component。
2. 19 个 builder unavailable 属于 TileOps entry 接入边界，不是 adapter semantic/DAG 失败；其中含 opaque
   或 multi-kernel entry。
3. 静态 inventory 中另有 35 个 class 没有当前官方 fixture，不能据此判定 adapter 支持或不支持。

下一步只需按剩余事实缺口成组加强 readiness；无需再把 calibration miss 与 semantic/topology 问题混在一起。

## 5. Gate

- 本地全量（修复多-region bug前）：647 passed，72 skipped，252 subtests passed；
- 多-region 修复后相关 gate：31 passed，11 skipped，4 subtests passed；
- H200 全仓：191 passed；
- H200 两个多-region 反例：2 passed，两个 kernel 的全部 request 均 complete；
- Stage B fresh capture：两次 163 passed，closure 1334/1334 call exact；
- Stage B manifest rebuild 与 contract projection：通过；
- wheel 构建通过，包含 production call registry、Stage-B closure decoder 与 thin lowering/capability 模块。
- calibration-only H200 重放：56/56 official pytest 通过，其中 55 个 class 首轮 complete；补测最后一个
  tensor orientation 后，`SSDChunkStateFwdKernel` 的 full-native 与 periodic request 均 complete；
- 四层 capture 合并后：137 个 kernel class complete，calibration-missing diagnostic 为 0。
