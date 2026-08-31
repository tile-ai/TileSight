# DAG lowering Stage 2 验证记录

> 验证对象：`9287b34bfe94e19db010c7050a25bf626c59d2e4`  
> 验证设备：NVIDIA H200，GPU 7，SM 1980 MHz，显存 3201 MHz  
> Python：3.12.13  
> 结论：Stage 2 `CODE PASS`

## 1. 本阶段完成的边界

Stage 2 冻结了 semantic facts 到 TileSight DAG lowering 之间的数据合同和状态机，
但尚不推导五类 anchor 的具体 phase/region 拓扑，也不计算 Timing。主要交付为：

- data-only 的 Work、actor、resource-order、multiplicity、launch、native execution
  与 calibration binding 合同；
- 仅供 lowering 内部使用、不可序列化的 structural projection；
- 不携带 Timing 的 Work component selector；
- `complete_except_cost`、`not_ready`、`failed` 的完备 readiness 判定；
- public static-closure receipt 的规范化、digest 重算和防篡改校验；
- adapter-owned TileSight mirror，并对固定的官方 TileSight revision 做字段和值域校验；
- probe 与 numeric result 隔离，以及 public result artifact 的后置条件。

本阶段明确不声称完成：GEMM/attention/reduce/conv/FFT 的 phase partition、
periodic region、Work 数值、calibration payload、TileSight 数值调用或 kernel latency。
这些分别属于 Stage 3–6。

## 2. 合同状态机验证

[Stage 2 machine gate](../../artifacts/dag-lowering-stage2-contract-gate-h200.json)
遍历 18,000 组 readiness/result 状态组合，结果为 `pass`：

- `complete_without_artifact = 0`；
- private projection 不可通过 public codec 序列化；
- lowering 合同模块不导入 TileLang、TVM 或 TileSight runtime；
- 9,360 个内部 scope/不完整 closure 组合被 fail-closed 拒绝；
- `complete_except_cost` 只容许 calibration payload 与 Timing 尚未绑定。

[Stage 0–2 contract tests](../../artifacts/dag-lowering-stage2-tests-h200.txt)
在 H200 clean checkout 上得到：

```text
51 passed, 1 skipped, 90 subtests passed
```

## 3. 上游事实与官方接口非回归

[五类 semantic anchor gate](../../artifacts/dag-lowering-stage2-semantic-gate-h200.json)
全部通过 occurrence conservation 与 round-trip：

| anchor | census occurrences | coverage |
|---|---:|---|
| GEMM | 139 | complete |
| persistent attention | 2203 | complete |
| reduce | 89 | complete |
| conv1x1 | 162 | complete |
| FFT | 948 | complete |

[identity/environment checker](../../artifacts/dag-lowering-stage2-anchor-check-h200.json)
为 `pass`，确认 adapter checkout clean，并绑定：

- TileOps `95ba6cae78856ec2f610535fde3d44df198d39e8`；
- TileLang `2d63708c8ad57196051c4636a1167c5453c73a48`；
- TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`；
- CUDA toolkit 13.2、目标 `sm_90a` 与 NVIDIA H200。

[official TileSight contract checker](../../artifacts/dag-lowering-stage2-contract-check-h200.json)
同样为 `pass`。adapter-owned mirror 与该固定 revision 的 `lower_periodic`、
`model_native`、IR dataclass、native options 和 policy 值保持一致。

## 4. 全量非回归

[H200 full suite](../../artifacts/dag-lowering-stage2-full-suite-h200.txt) 结果为：

```text
470 passed, 2 failed, 7 skipped, 203 subtests passed
```

两项失败均与 Stage 1 基线相同，并非本阶段新增：

1. Python 3.12 的 `unittest.TestCase` 没有测试中使用的 `assertEndsWith`；
2. vNext Phase-0 fixture 的 byte digest 因跨平台换行不同而失配。

## 5. 独立审查

Stage 2 在独立 session 中经历逐项 fail-closed 审查。审查覆盖 public/private
serialization 边界、readiness 的真实 closure、selector/receipt stale-state、
官方 TileSight mirror、per-scope provenance、codec tamper、确定性与 machine gate
自包含性。修正后审查者对 `b81ba23` 给出 `CODE PASS`；随后对仅修复 gate
自包含路径的 `9287b34` 重新确认 `CODE PASS`。

因此 Stage 2 可以关闭，Stage 3 可在不改变这些 public contracts 的前提下实现
五类 anchor 的结构推导。
