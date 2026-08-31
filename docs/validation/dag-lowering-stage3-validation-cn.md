# DAG lowering Stage 3 验证记录

> 验证对象：`2bb0f19`（实现链：`44d8c34..2bb0f19`）  
> 验证设备：NVIDIA H200，沿用 Stage 0–2 固定环境  
> Python：3.12.13  
> 状态：独立代码审查 `CODE PASS`

## 1. 本阶段的职责边界

Stage 3 从 semantic `KernelPlan` 推导不含 Timing 的结构拓扑：phase、region、dependency、carry、pipeline buffer、periodic descriptor、full-native root，以及 persistent attention 的 work-unit class。它不解释 Work、不分配 modeling actor、不选择 resource order，也不构造 TileSight runtime 对象。

核心 fail-closed 约束如下：

- phase 恰好守恒全部 semantic operation；只有经过完整等价证明的 runtime guarded alternatives 才能合并；
- runtime branch 必须被证明为 guarded-equivalent、iteration boundary、actor partition、persistent scheduler 或 non-executable，否则 topology 为 partial；
- dependency 使用结构顺序与 reaching-definition frontier，不使用词法 `last_writer`；无序 reaching writers 会产生阻断诊断；
- 显式 `loop_carried` 生成 `CarryProjection`，不伪装成普通 dependency；
- staged loop 的唯一 last consumer 可直接成为 release；多 consumer 只能保存完整 frontier 和正式 `PipelineReleaseRequirement`，不能伪造 join event；
- 后续 `resolve_pipeline_releases` 必须依据 component 声明的共同 logical resource 全序选出唯一 release；缺少共同 resource、候选覆盖不全或多个 resource 结论冲突都会拒绝 assembly；
- symbolic extent 必须由 request binding 具体化；attention 的 symbolic KV loop 由已证明的 persistent work class 逐类具体化；
- GEMM、attention、reduce、conv 与 FFT 使用严格 semantic motif；near miss 返回 partial，不使用宽泛启发式分类。

## 2. Attention 可执行证明

固定 GQA anchor 的 16 个 work class 和 512 个 sub-work-item 来自 semantic expression 的实际求值：

```text
(w, bx) + persistent exit predicate
  -> 256 个连续 assignment
  -> 每个 assignment 的 sub_idx = 0, 1
  -> 求值真实 loop_range 表达式
  -> classes = 1..16，每类 multiplicity = 32
  -> 总计 512 个 sub-work-item
```

三条 actor 路径必须具有相同 assignment domain、sub-loop 和 KV-loop expression，并具有同步 control 与跨 actor shared-slot surface。每个 class 的 first/middle/last 通过具体求值 `n_idx` predicate 得到；所有 middle iteration 必须同构，14 个具有 middle 的 class 必须得到完全相同的 steady body。

K/V 双缓冲仅在以下事实同时成立时生成：

- buffer family 恰好为 `_0/_1`，第三个 slot 或重复 slot number 均拒绝；
- selector 严格为 scalar-state load 的 `% 2 == 0`；
- 两支 operation 的 payload、value/expression DAG、access/index/value/predicate、state/carry、loop、actor domain 与 reconvergence 全部等价；
- producer phase 唯一，并保留两个 consumer actor 的完整 completion frontier；
- 两个 release candidate 都被证明属于 contraction Work family，等待 Stage 4 resource order 唯一化。

该 anchor 的 11 对 guarded alternatives 从 129 个 semantic operations 合并为 118 个 phase；每个 operation 仍被恰好覆盖一次。

## 3. H200 专项 gate

[Stage 0–3 联合测试](../../artifacts/dag-lowering-stage3-tests-h200.txt) 在 clean checkout 上得到：

```text
68 passed, 1 skipped, 122 subtests passed
```

[五类 topology gate](../../artifacts/dag-lowering-stage3-topology-gate-h200.json) 状态为 `pass`：

| anchor | status | phase | model region |
|---|---|---:|---|
| GEMM | complete | 6 | 1 periodic + 1 shared native root |
| persistent attention | complete | 118 | 14 steady-middle periodic descriptors |
| reduce | complete | 5 | 1 full-native root，无伪 periodic axis |
| conv1x1 | complete | 8 | 1 full-native root，无伪 periodic axis |
| FFT C2C | partial | 191 | 无；稳定返回 multi-launch typed diagnostic |

failure-first gate 覆盖 guarded work payload、access index/predicate、state/carry、branch reconvergence、第三 slot、persistent assignment/loop-range、符号 extent 缺失/绑定、near-miss motif、显式 dependency、无序 reaching writers，以及 multi-resource release order 冲突。

## 4. 全量非回归

[H200 full suite](../../artifacts/dag-lowering-stage3-full-suite-h200.txt) 在同一 clean checkout 上得到：

```text
485 passed, 2 failed, 9 skipped, 235 subtests passed
```

两项失败与 Stage 1–2 冻结基线相同：

1. Python 3.12 的 `unittest.TestCase` 没有测试使用的 `assertEndsWith`；
2. vNext Phase-0 fixture 的 byte digest 因跨平台换行不同而失配。

不存在新的 Stage 3 回归。

## 5. 独立审查

第一轮审查对初始提交 `44d8c34` 给出 `CODE FAIL`，指出 runtime branch 等价证明、attention partition、reaching definition、multi-consumer、motif 与 symbolic extent 不够严格。

修复链 `18ee60f..2bb0f19` 对这些问题进行了系统重构，并追加三项正式边界：

- `PipelineReleaseRequirement -> resource total order -> PipelineReleaseBinding`；
- `ExplicitDependencyFact(kind="loop_carried") -> CarryProjection`。
- carry identity 包含 `loop_id`；完全重复的 semantic/explicit carry 合并为一个 recurrence，同时保留双方 evidence。

第二轮独立审查对 `18ee60f..2bb0f19` 给出 `CODE PASS`，确认 guarded merge、exact motif、persistent partition、dependency/carry、deferred release、GEMM periodic/native 共用事实、trip-count-one native policy、FFT stable partial 与 private/public 边界均无剩余 blocking 问题。Stage 3 获准结束并进入 Stage 4。
