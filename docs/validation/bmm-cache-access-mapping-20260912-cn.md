# BMM 缓存访问映射修复结果

## 结论

按[设计 v0.2](../design/bmm-cache-access-mapping-20260912-cn.md)完成实现；设计经[独立 session 审阅通过](../design/bmm-cache-access-mapping-review-20260912-cn.md)后才开始改代码。

8192³、batch=1 的 BMM 已接入官方缓存分析，不再因全局访问多一维而退回无复用估计。预测从 **10.607 ms 降至 4.681 ms**；101 原 CUPTI 为 **3.748 ms**，误差从 **+183.0% 降至 +24.9%**。未重新采集 CUPTI、未调整带宽或驻留数，也未声称已达到 10% 精度。

## 改了什么

- `model/lowering/cache_access_mapping.py`：集中维护不可变的 `LocalMatrixView` / `CopyOperandMapping`，从 typed copy 的 source、destination 与 contraction operand 分别证明局部矩阵视图。
- `model/lowering/cache_projection.py`：用上述映射替代全局 region shape 与二维 tile 的直接比较；transpose 按明确的操作参数解释。
- 原始索引和外层坐标不删除。额外变化的 launch 坐标不能被二维 regular cache grid 吞掉；需要时使用保留原始坐标的 generic cache projection。
- 相同 buffer 不等于相同访问区间；局部起点和 stage 选择分别验证。不同常量 stage 拒绝，不同符号 stage 仅在已有 pipeline buffer 明确关联两个 access 及对应 phase 时接受并注明假设。
- 没有 BMM/GEMM/Attention 名称分支，没有无条件 squeeze，没有修改 Semantic Work、DAG 依赖、cost ownership 或 TileSight 实现。

## 真实 BMM 前后明细

Case `212f9f2780424461`；FP16，batch=1，M=N=K=8192；tile=64×64×64，2 stages，128 threads。源码禁用 warp specialization。

| 项目 | 修复前 | 修复后 |
|---|---:|---:|
| cache status | fallback_streaming | approximate（官方缓存模型） |
| grid | 128×128×1 | 不变 |
| 每 CTA K 循环 | 128 | 不变 |
| 每轮 A/B payload | 各8192 bytes | 不变 |
| 每轮 tensor service | 82.884 ns | 不变 |
| A load completion | 286.070 ns | 94.176 ns |
| B load completion | 286.070 ns | 107.622 ns |
| 矩阵乘 completion（含 shared service） | 88.200 ns | 不变 |
| II | 660.340 ns | 289.998 ns |
| 每 CTA 完整时间 | 84.854 µs | 37.450 µs |
| 模型驻留数 / waves | 1 CTA/SM / 125 | 不变 |
| 完整模型时间 | 10606.708584 µs | 4681.238452 µs |
| 101 原 CUPTI | 3747.9655 µs | 沿用同一测量 |
| 183 历史 CUPTI | 3507.655 µs | 沿用同一测量 |

官方缓存结果（不是实测命中率）：L1.5 aggregate hit rate=39.929%；L1.5 miss 条件下的 L2 hit rate=90.540%；aggregate DDR miss rate=5.683%。

逐访问每次 phase 的 DDR 流量：A=832.281 bytes，B=98.808 bytes，而不是各8192 bytes。两者的 logical payload 仍各8192 bytes；不将缓存命中率误当成少执行的 workload。

注意：原始 `cache_traffic` 中输入读流量是官方匿名 inner 模型所代表的一轮 grid cohort，不是已经展开全部128轮的 kernel 总量。完整输入流量须按 binding 的 inner expansion factor=128 展开，输出仅一次；本次 phase cost 继续使用每 occurrence 流量，未增加或删除次数。

## 回归

101 使用固定依赖和新建副本，仅重跑 Python/TIR 分析；不编译、不采集GPU时间。四个正式示例：

| 示例 | 修复前预测 µs | 修复后预测 µs |
|---|---:|---:|
| WS GEMM 8192³ | 2671.755831 | 2671.755831 |
| GQA，B1/H16/KV4/S8192/D64 | 502.698637 | 502.698637 |
| Sum，8192×8192 | 36.621410 | 36.621410 |
| GELU，8192×8192 BF16 | 71.231390 | 71.231390 |

五个 case（含 BMM）的 `semantic_summary`、`execution_region_plan`、`source_binding_context`、`source_normalization` 均完全一致，计算 cost digest 不变；四个未受影响的示例，native phase Timing 完全一致。GQA periodic payload 的差异仅为 provenance digest 字段，结构、工作量和数值不变。独立副本的文件入口绝对路径不同，bundle/semantic digest 不作为数值回归断言；没有修改这些原始记录来制造相同。

新增测试33项：24项纯访问映射合同，9项真实 TIR→官方缓存接口测试。覆盖 batch=1/3、输入广播、两输入都广播但输出依赖 batch、非方形和转置，直接比较官方 `index_map.key` 是否保留 batch 身份；不只检查内部变量表。

同一101环境相关旧合同基线：**38 passed，3 failed**；实现后同组加新增测试：**71 passed，3 failed**。三项既有失败完全相同：

- `test_formal_profile_entry_passes_resolved_bundle_to_stage4`
- `test_formal_profile_keeps_numeric_path_when_optional_compilation_is_unavailable`
- `test_full_bundle_entry_adds_only_available_physical_occupancy`

前两项旧入口 mock 没有被调用，后一项缺少 `native.full_kernel`；这三项在未修改的 adapter 副本上已复现。本次没有修改这些旧测试或旧路径，不称全部测试通过。新增文件 Ruff 通过，`git diff --check` 通过。

实际测试命令（在101 run root，依赖路径通过环境变量指定）：

```bash
venv/bin/python -m pytest \
  bmm-worktree-20260912/tests/test_cache_access_mapping.py \
  bmm-worktree-20260912/tests/test_source_cache_access_views.py \
  bmm-worktree-20260912/tests/test_cache_projection_contracts.py \
  bmm-worktree-20260912/tests/test_source_work_counts.py \
  bmm-worktree-20260912/tests/test_source_pipeline_cost_entry.py -q
```

## 环境与证据

- 原始 adapter：`df0127a4967c0dcee148aed11a03b39f267cac39`；本轮仅上述两个 model 源文件改变。
- TileOps：`7435f7411ec797075a9f08c3b6d08f41feb01071`。
- 官方 TileSight：`48e4158459bee5df830ae4ab7dda541edaa3dc4d`，`H200_SXM.microbench`。
- 101：TileLang 0.1.12，Python 3.12；历史本批 CUPTI 来自 H200 NVL，未锁频，不作为锁频精度认证。
- 原始全仓数据和 adapter 未覆盖。101 run root：`/home/ang.gao/codex_runs/tileops-full-101-20260911-Hk7Av5`；修改副本 `bmm-worktree-20260912`，原副本 `adapter`。
- 结果目录 `bmm-before-20260912` / `bmm-after-20260912`，各含五个 profile JSON、BMM memory JSON、summary。测试日志 `bmm-contract-before.log` / `bmm-contract-tests.log`；保留了初次单轮测试未覆盖 periodic 投影的失败记录 `bmm-view-tests.log`，随后修正测试为2轮 K 循环，未改产品实现来回避测试。
- 本地证据：`../tilesight-scan-101-20260911/bmm-diagnosis/`。

## 留待后续

1. BMM 仍高估24.9%，尚未证明剩余误差来自 occupancy、phase overlap 或官方模型近似。此次仅闭环已确认的缓存输入问题。
2. 多 batch 三维 panel traversal 尚未精确表达；generic 路径保留批次键，但使用已披露的 traversal 近似。
3. 三项既有旧入口合同失败单独列为维护事项，不扩大本次修复。

本次交付仅包含访问映射修复、定向测试及设计/验证文档，不包含此前未提交的全仓统计表或采集工具修改。
