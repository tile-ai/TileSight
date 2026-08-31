# DAG Lowering Stage 0 验证记录

> 日期：2026-08-31
>
> 环境：183 H200，GPU 7，Python 3.12.13
>
> 状态：Stage 0 clean-checkout gate 与独立 CODE review 均已通过

## 1. 本阶段冻结的合同

Stage 0 没有实现 workload lowering，而是把后续实现必须遵守的输入、输出与依赖版本冻结成可执行合同：

- 五个真实 TileOps/TileLang anchor 及其 `PrimFunc` identity；
- 两个合法 lowering scope：`periodic_dag` 与 `full_native`；
- GEMM 的双 request：`gemm.periodic` 与 `gemm.full_native`；
- attention periodic、reduce full-native、conv full-native，以及 FFT not-ready；
- `complete_except_cost` readiness、生产路径 `Phase.timing=None` 与 probe 结果不可发布规则；
- adapter-owned error code 集与开放的 diagnostic code namespace；
- pinned TileSight 的 public function、method、nested IR dataclass、default 和 exception 合同。

adapter revision 采用 `descendant_of_anchor`：manifest 记录创建 anchor 时的 commit，后续实现 commit
必须是其后代。TileOps、TileLang、TileLang TVM gitlink 与 TileSight 则要求 exact revision。

## 2. 候选 gate 结果

| Gate | 结果 | 证据 |
|---|---:|---|
| Stage 0 contract/mutation tests | 11 passed，9 subtests passed | [H200 test output](../../artifacts/dag-lowering-stage0-contract-tests-h200.txt) |
| pinned TileSight API/dataclass contract | pass，0 errors | [contract report](../../artifacts/dag-lowering-stage0-contract-h200.json) |
| 五个 PrimFunc identity/environment | pass，0 errors | [anchor report](../../artifacts/dag-lowering-stage0-anchor-h200.json) |
| public TileOps routing | pass，0 errors | [routing report](../../artifacts/dag-lowering-stage0-routing-h200.json) |
| syntax/format | pass | `compileall`、Ruff、`git diff --check` |

三个 checker 的标准调用分别为：

```text
python experiments/reproducers/check_dag_lowering_contract.py \
  --contract docs/manifests/dag-lowering-contract-v1.json \
  --adapter-root <adapter> --tilesight-root <tilesight>

python experiments/reproducers/check_dag_plan_anchor_manifest.py \
  --manifest docs/manifests/dag-lowering-anchor-manifest-v1.json \
  --contract docs/manifests/dag-lowering-contract-v1.json \
  --adapter-root <adapter> --tileops-root <tileops> \
  --tilesight-root <tilesight> --tilelang-root <tilelang> \
  --cuda-device 0 --nvcc <nvcc>

python experiments/reproducers/check_dag_plan_public_selection.py \
  --manifest docs/manifests/dag-lowering-anchor-manifest-v1.json \
  --tileops-root <tileops> --cuda-device 0
```

`--allow-dirty-adapter` 只允许在提交前候选审阅时使用。发布 gate 必须在 clean checkout 上运行；
anchor report 会记录每个源码仓库的 revision、tracked-clean、watched runtime-source clean 状态和
实际 import path。它拒绝任何 tracked external drift，也拒绝 adapter 审计输入或外部 imported package
tree 下可能参与执行的 untracked 文件；TileOps 根目录下与 runtime 无关的研究笔记不会造成误报。

## 3. 完整 suite 非回归说明

H200 clean candidate `0c0a3cebb7698547966f84aeb6e41741f12107cb` 的完整 suite 为
`435 passed / 3 failed / 122 subtests passed`；clean base
checkout 为 `418 passed / 3 failed / 6 skipped / 113 subtests passed`。两边 failure node ID 集合完全相等，
没有新增或被掩盖的失败。命令、revision、clean 状态和集合差分见
[机器可读 comparison](../../artifacts/dag-lowering-stage0-regression-comparison-h200.json)，原始输出见
[candidate full suite](../../artifacts/dag-lowering-stage0-regression-h200.txt) 与
[base full suite](../../artifacts/dag-lowering-stage0-baseline-full-h200.txt)。

三个共同的既有失败为：

1. Python 3.12 的 `unittest.TestCase` 没有测试中使用的 `assertEndsWith`；
2. vNext Phase 0 fixture digest 固化了跨平台换行字节；
3. pinned TileOps revision 的 `tileops.ops.dropout` 没有测试所导入的 `DropoutFwdOp`。

本阶段不为这些既有问题添加无关 hotfix。

## 4. 尚未声称完成的内容

manifest 中的 `static_assembly="passed"` 和 `official_probe=...` 是 Stage 4 runner 必须验证的验收预言，
不是 Stage 0 已经观察到的结果。Stage 0 只冻结这些预言并验证它们内部一致；本文不声称 readiness、
cost 或 latency 已经实现。
