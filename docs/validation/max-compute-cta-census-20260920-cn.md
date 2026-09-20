# 最大计算量 CTA：轻量计数验证

日期：2026-09-20。实现计时起点：北京时间 16:56:44。

范围：只验证新的全 CTA 轻量 Work 计数和代表选择；单代表正式 TileSight 路径由单独批次验证。本文不宣称代码审阅已经通过。

## 实现范围

- 中央记录：`contracts/source/cta_work.py`。每个 CTA 保存坐标、Work phase 次数、计算量、逻辑读写字节；无事件图、同步代次或逐 CTA latency。
- `model/work/cta_census.py` 复用既有 `ContextualLoopBounds`、`FiniteScalarState`、值解析器和线程域解析。按语义结构选择循环、分支和退出，不调用同步建图、数据版本证明、事件投影或 TileSight。
- 单次 Work 仅投影一次，时间轴全部外置；空间倍率仍由 Work 管理。统计按照每个操作的唯一归属累加，不因一个 phase 含多个操作而重复乘整个 phase。
- 只有含实际 `Work.operations` 的 phase 进入 `phase_counts`，包括其零次情况。纯控制、同步和已排除的零 Work 不是计算量。
- 结构静态数量在准备阶段检查；动态数量使用当时的有限标量状态。未知量、单次 Work 不一致、不同线程子集或合并 phase 内操作次数不一致均明确失败。
- 按 `LogicalWorkSpec.flops` 的累计值选择代表，不按资源吞吐加权。计算量相同或全为零时选择坐标字典序第一项；全零明确注明 `zero_compute_selection`。

## CPU 验证

```text
PYTHONPATH=src;runtime/src
python -m pytest -q tests/test_cta_work_census.py tests/test_contextual_loop_execution.py tests/test_cta_execution_partition.py
40 passed in 4.79s
```

新增 14 项计数测试，覆盖禁止同步/投影调用、按计算量选择、零计算量并列选择、作用域退出、零次与零事件循环预算、嵌套循环、分支、初始化只计一次、标量状态驱动循环次数、时间轴唯一归属、重复操作归属、合并 phase 计量以及未知 compute/access 数量拒绝。

## 183 真实输入

独立目录：`/home/ang.gao/tilesight-preview-20260920-r29R3c/max-compute-checkout`。

结果：`/home/ang.gao/tilesight-preview-20260920-r29R3c/max-compute-light-01/summary.json`。

脚本：`validate_light_cta_census.py`。实际执行 `fresh get_tir`；明确禁止 `compile`、`lower`、CUDA 初始化、同步计划构建及事件投影。不是用已保存的全 CTA plan 反算数量。

源 TIR SHA256：

```text
d636eb7b89fc69285fc8f0e4589133e71d4f5d0ee6d2ef5a47d0502fd397721d
```

| 阶段 | 实测秒数 |
|---|---:|
| 源准备（含 builder/get_tir、语义抽取、值准备） | 33.3369 |
| 单次 Work 投影 | 4.9569 |
| 132 CTA 轻量计数 | 14.9769 |
| 总 wall time | 53.2707 |

以上三阶段互斥；总时间包含少量诊断脚本开销。产品记录只存计数，没有把 wall time 纳入语义摘要。未完成的旧全 CTA 建图批次不能用来计算完整加速比。

结果为 `complete`，132 个 CTA 全部取得计量结果；代表坐标为 `(axis:0000=0, axis:0001=0, axis:0002=0)`。

| 项目 | CTA 数 | 每 CTA FLOPs |
|---|---:|---:|
| 较大工作量 | 124 | 290,154,196 |
| 较小工作量 | 8 | 145,077,098 |

全域计算量合计 37,139,737,088 FLOPs；平均 281,361,644.6061 FLOPs。

CTA 0 的逻辑读写量分别为 27,700,048 / 13,316,976 字节；CTA 124 为 13,850,024 / 6,658,504 字节。这些是源 Work 的逻辑访问需求，包含原有统计口径，不是 DRAM 实际事务量。

独立计数核对：16 个 tensor 工作 phase 合计 17,408 次操作，即 4,352 次 KV 工作 × 每次四个矩阵子操作；首轮/收尾分支的对应 phase 相加为 512 次 query 子工作。CTA 0/124 计算量的 2:1 与原先独立手算的 34/17 次 KV 工作一致。遍历统计的 15,384 次循环进入涵盖多个 actor 和嵌套层级，不能把它误称为 KV 工作次数。

## 代码及脚本身份

| 文件 | SHA256 |
|---|---|
| `contracts/source/cta_work.py` | `112e526f20684aed5cfdfe313618509d3d926bf7ce192549fbe3d0b9d92b2619` |
| `model/work/cta_census.py` | `d939b15ed172b4008db105a1d684e98e45eccef8acae2bfb81c1fb2583da903c` |
| `validate_light_cta_census.py` | `ef1b64617a78bf9202ef01508f24bf428c9a59cdb21c60a522058b8f47b5fa8b` |

后续只对选中 CTA 进行同步、覆盖、数据证明、成本绑定和 TileSight 分析；对应 Work phase 次数须与本表选中行一致。本文的轻量计数通过不代替这一正式路径验收，也不证明所有 CTA 的流水结构等价；相同流水和工作量同向变化是已明确采用的模型假设。

## 单代表正式入口补证

正式批次 `max-compute-public-01` 已完成，详见[整体实施与计时记录](max-compute-cta-20260920-cn.md)。其最终 native/periodic 状态均为 `complete`，原始 TIR 摘要匹配；132 行 census 选择 CTA `(0,0,0)`，所选 CTA 的实际 Work owner 次数与计数结果通过产品入口对账。

Work 投影、全域轻量计数、代表同步证明、计算成本、访存成本、有限 DAG 及 TileSight 调度各调用一次。代表有限执行时间及最终 native kernel-body 时间均为 **89.8418014453 µs**。

本批次总 wall time 为 317.0885 秒，计时从依赖导入完成后、builder/get_tir 之前开始，到 `profile_source_primfunc` 返回且 `native.payload()` 完成为止；不包含 Python 启动、初始依赖导入、后面的报告整理和文件落盘。因此不称为完整进程启动耗时。访存成本分析 232.6060 秒；有限 DAG 构建 0.00875 秒；TileSight 调度 0.0220 秒；grid 组合 0.10469 秒。详细各阶段 inclusive/exclusive 计时存于 `summary.json`，不能把含子阶段的绑定总时间再与子阶段相加。

正式批次结束后单独运行以下五个文件，使用固定官方 TileSight 依赖：

```text
tests/test_source_pipeline_finite_costs.py
tests/test_source_pipeline_finite_candidate.py
tests/test_source_pipeline_cost_entry.py
tests/test_source_pipeline_contracts.py
tests/test_source_pipeline_periodic.py
44 passed in 2.16s
```

这些测试没有与正式计时混跑，无依赖跳过。真实输出 `native` 和 `census` 均通过 JSON 编解码往返检查；每个记录的阶段调用次数为 1。本批次未额外导出完整 source-pipeline payload，其合同由已有测试覆盖，不为额外导出再次运行产品入口。

本地只读证据副本：`C:/Users/AG/新建文件夹/contextual-loop-validation-20260920/max-compute-public-01/`，包含 `summary.json`、`progress.jsonl`、`pipeline-tests.xml`。最终 CODE PASS 以独立审阅文档为准。
