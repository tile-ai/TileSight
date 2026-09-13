# Lerp 无用局部加载：实施与验证

## 1. 结论

模型不再对高层 IR 中无可观察用途的局部写入及其输入加载计费。原始 IR、semantic tree、phase 和 dependency 保留。
没有 Lerp / weight 名称特判，没有改带宽、驻留数、定标或 TileSight；没有修改 TileOps kernel。

| dtype | 修复前 µs | 修复后 µs | 原 101 CUPTI µs | 修复后误差 |
|---|---:|---:|---:|---:|
| FP32 | 213.05051428571423 | 142.03367619047616 | 131.7135 | +7.8353% |
| BF16 | 106.63253333333330 | 71.08835555555555 | 67.633 | +5.1090% |

两项为 `weight=0`，N=67,108,864；FP32 128 threads × 4 elements，BF16 128 × 8。
原 CUPTI 为 101 未锁频 H200 NVL 上的三次稳定采样。本轮仅重算 source-only 模型，**没有新测 CUPTI / NCU**。
不将误差改善说成精确匹配，也不声称已经测到编译器实际删除了某条指令。

## 2. 根因和正式路径

官方测试依次使用 weight=0、0.3、0.5、0.7、1，扫描捕获首个特化。参数和 TIR 身份与 CUPTI 相符。
高层 IR 已将 `a + 0*(b-a)` 化简为 `a`，但保留了 `B → b_reg` 的 copy。
模型此前将两次加载和一次写回全部计费；实际输出不依赖 b_reg。

实现路径：

```text
IR alloc_buffers / buffer.data
  → source.details 中的存储身份和分配来源
semantic operations + accesses + value references + control/loop roots
  → SourceDAG.observable_work（只读、缓存、全 buffer 传播）
  → project_source_work 的唯一 active operation 集
  → 官方 compute / cache / streaming 成本
  → TileSight 的零或非零 Timing
```

新增合同集中在 `contracts/source/observability.py`。算法位于 `model/queries/observable_work.py`。
正式 profile 的 `work_observability` 报告每操作保留/排除、access/buffer IDs、理由与建模假设。
`SourceWorkProjection.accounting_dispositions` 和 memory access accounting 可关联 phase。
旧 `semantic_values.live` 已标明是原始纯定义引用，不是最终计费活性。

### 流量与阶段

| FP32 指标 | 前 | 后 |
|---|---:|---:|
| DDR read bytes | 536,870,912 | 268,435,456 |
| DDR write bytes | 268,435,456 | 268,435,456 |
| 总 DDR bytes | 805,306,368 | 536,870,912 |
| phase 数 | 5 | 5 |
| dependency 数 | 2 | 2 |

BF16 同比例变化：DDR read 减少 134,217,728 B，write 不变。
`operation:0001` 为未使用的 B copy，`access:0002` / `access:0003` 记为 `unused_local_work`，不拥有 memory cost。
它对应的 phase 保留，Timing 为零；原本已不计计算成本的纯 idx 定义也明确退出 active 集。

所有四项 weight=0 / 0.5 重放均保持各自 before/after TIR SHA256 一致。异常两项为：

- FP32 `daa3039a847d4958`：`07275742ac61cb1740050ee01fce9dade388004d73a26fe06e5143edb31dc3f6`
- BF16 `09574f0353c9e0c8`：`05df1b873a5483f144c9f933b1db0d120fe998a902116de20f1ad03fc7a0cf58`

weight=0.5 两输入都被使用，预测严格不变：FP32 213.05506815674717 µs，BF16 106.64165079977522 µs。未对这两个新增对照测 CUPTI。

## 3. 回归

与上一轮 PReLU 修复后的冻结证据对比，以下预测不变：

| 用例 | 预测 µs |
|---|---:|
| WS GEMM 8192³ | 2671.7558313185392 |
| GQA 8192 | 502.6986365502127 |
| Sum | 36.62140952380952 |
| GELU | 71.23139047619047 |
| BMM batch=1, 8192³ | 4681.2384524315045 |
| PReLU FP32 | 142.18775389843695 |
| PReLU FP16 / BF16 | 71.25331855225309 |
| ReLU direct FP16 | 71.01683809523808 |
| ReLU explicit FP16 | 71.08835555555555 |

核心五项的 results（包括 II）、semantic_summary、execution_region_plan 与基线逐项相等。
新存储来源字段使 bundle digest 改变是预期；不以 digest 相等代替结构或数值比较。

新增 18 项真实 TIR/官方后端测试通过，覆盖无用链、有效消费者、改名、缺失来源、alias、parameter/shared/TMA/atomic、未知效果、volatile、控制/地址/分支/carry、fill、两种 memory cost 策略和正式 JSON。
首次无用链用例包含 `c=c+2`，已有提取器将其识别为 carry；按本轮约定保留。因此普通无用链验证使用无 carry 的 `c=b+2`，没有为使测试通过改变保留 carry 的策略。

相关组合测试：**165 passed, 1 skipped, 3 failed**。三项为前轮已经披露的旧入口失败，本轮没有改 expected 或跳过来掩盖：

```text
CacheProjectionContractTests.test_formal_profile_entry_passes_resolved_bundle_to_stage4
CacheProjectionContractTests.test_formal_profile_keeps_numeric_path_when_optional_compilation_is_unavailable
CacheProjectionContractTests.test_full_bundle_entry_adds_only_available_physical_occupancy
```

命令（101 独立目录，PYTHONPATH=src，指定官方 TileSight checkout）：

```text
python -m pytest -q tests/test_source_observable_work.py tests/test_cache_read_region.py
  tests/test_source_read_broadcast.py tests/test_cache_access_mapping.py
  tests/test_source_cache_access_views.py tests/test_cache_projection_contracts.py
  tests/test_source_work_counts.py tests/test_source_pipeline_cost_entry.py
  tests/test_semantic_values.py tests/test_source_binding_work.py
  tests/test_refactor_model_boundaries.py tests/test_refactor_semantics_boundaries.py --tb=short
```

本地 semantic / model / semantic-boundary 测试 37 passed、9 dependency skips。
新文件 Ruff 通过；git diff --check 通过。没有重复 wheel、全仓扫描或 GPU 全量计时。
独立设计审阅与最终实现审阅均通过，见 [审阅记录](../design/unused-local-work-review-20260913-cn.md)。最终格式化后的组合测试仍为 165 passed、1 skipped、3 项既有失败。

## 4. 环境与证据

- 基线产品提交：`5ea36857f38646ada98ca3580d21534188c45623`。
- TileOps：`7435f7411ec797075a9f08c3b6d08f41feb01071`。
- TileSight：`48e4158459bee5df830ae4ab7dda541edaa3dc4d`，H200_SXM microbench 表。
- Python 3.12.12、TileLang 0.1.12、Torch 2.9.1+cu128，CUDA_HOME=/usr/local/cuda-12.8；本轮不调用 nvcc，不进行 GPU 计时。
- 远端独立目录：`/home/ang.gao/codex_runs/tileops-full-101-20260911-Hk7Av5/unused-work-YeIJIlqx`。
- 本地证据：仓库外 `../tilesight-scan-101-20260911/lerp-diagnosis/`，包括冻结 `.json/.profile.json/.tir.txt`、before-lerp、after-lerp、after-core、after-reads 和 `replay_lerp.py`。
- 核心基线复用 `../tilesight-scan-101-20260911/bitwise-diagnosis/final-core` / `final-reads`。

## 5. 保留边界

仅对已证明独占局部分配的普通 copy/fill/elementwise 和纯值工作进行排除。全 buffer 粒度保留所有可观察写入，不求解覆盖关系。
shared、TMA、同步、原子、未知效果、多视图、volatile、carry 保守保留；不更改它们的成本。
未来 exact call handler 的 buffer-only 参数合同，以及更精确别名/生命周期分析记为开放项，不在本轮继续加固。
