# 开发与验证工具

TileOps 测例收集、Op→kernel 桥接、模型扫描、CUPTI 计时和汇总统一放在本目录。
`experiments/` 保留特定研究实验，不再放全仓扫描基础设施。

## 当前测试入口

新的测试使用 [tileops_cases/](tileops_cases/README.md)：固定 TileOps 源码版本，集中维护 Op/测例/kernel 的对应，直接调用 builder，不依靠 Op.forward 捕获分派。支持模型分析及 NCU/联合/CUPTI 批次；具体命令和采集条件见该指南。

## 中间层 IR 实验扫描

实验分支的 `scan_middle_ir.py` 沿用固定 `tileops_cases/cases.yaml`。直接构建 kernel，
执行 TileLang 调度/布局变换，在 `LowerTileOp` 前主动停止，然后归一化线程轴并进入现有
语义、工作量和 TileSight native 路径。不调用 Op.forward、CUDA codegen、NVCC 或 GPU kernel。
这不是正式 source 入口的替换，也不是运行时精度测试。

```bash
CUDA_VISIBLE_DEVICES='' V2P_NUM_SMS=132 TILELANG_DISABLE_CACHE=1 PYTHONPATH=src \
  python -m tools.scan_middle_ir --output /absolute/new/output --workers 4 --timeout 360
```

可用 `--case <case-id>` 选择单例。需安装匹配的 TileLang，并通过 `TILESIGHT_SOURCE_ROOT`
指向本次验证的官方版本。输出目录必须不存在。每例一个隔离进程，超时记录为 timeout，
不会从分母删除。`manifest.json` 保存完整参数表、上游版本、实验实现内容摘要和环境；
`inventory.json` 保留所有声明和关联，未具备测例的条目不冒充覆盖。
`results.json/csv` 保存逐例状态和预测值，`summary.json` 只在批次完成后生成。
逐例目录保留原始/中间 IR、bundle、native（gzip）、阶段记录和进程日志。

扫描过程中不修改模型、解析器或 kernel，缺口在完成后归类讨论。

## 旧桥接与批次复现

以下保留旧 pytest 桥接和历史批次的使用背景，不代表新套件的入口或当前全仓覆盖结论。历史测试通过数与测量结论只适用于其记录版本。

已有桥接入口：

模型扫描由 `tools/scan/worker.py` 安装 source 模型回调；桥接插件单独加载不再提供旧 compiled profile。

- `tileops_scan_pytest_plugin.py`：记录 `Op.get_or_build_kernel` 归属，在真实 `Kernel.__call__` 边界捕获对象与实参。
- `tileops_cupti_pytest_plugin.py`：重放目标 kernel，核对单 JIT launch，并以 CUPTI Activity 计时。
- `src/tilesight_for_tilelang/_tileops/entry_provider.py`：产品侧 kernel→PrimFunc 的入口解析；不是测试脚本，不随工具搬迁。

保留的旧批次工具：

- `collect_large_tileops_cases.py`、`select_large_tileops_cases.py`：测试与大参数测例清单。
- `large_tileops_scan_worker.py`、`run_large_tileops_scan.py`：单测例模型接入及批次管理。
- `large_tileops_cupti_worker.py`、`run_large_tileops_cupti.py`：单测例运行时接入及批次管理。
- `summarize_large_tileops_scan.py`：逐测例和全仓 kernel 清单汇总。
- `capture_large_tileops_environment.py`：记录版本、源码摘要、GPU 和频率；不启动目标 kernel。
- `run_large_tileops_20260909.sh`：历史探索批次命令，含当时的固定服务器路径；不是通用或推荐入口。

模型与运行时 worker 已复用上述已有桥接器，独立审阅通过（48 项合同测试，H200 两点桥接验证）。
该轮扫描已完成，结果见[全仓报告](../docs/validation/tileops-large-only-final-report-20260910-cn.md)。
计划与测例记录要求见 [桥接整理与执行计划](../docs/tileops-large-scan-bridge-plan-cn.md)。

## 工作量计数修正验证

- `check_source_work_counts.py`：复用已有 kernel 桥接与导出入口，记录选定测例的参数、语义包、
  环境、源码摘要及正式模型输出，不重新采 CUPTI。
- `replay_source_count_reference.py`：从已捕获语义包调用正式模型路径，供修改后的 CPU 重算；
  不替代 Python/TIR 捕获验证，不重新实现成本公式。
- `summarize_source_count_correction.py`：连接冻结 CUPTI 表，检查 PrimFunc 一致、结果完整与对照不变，
  导出比较表和实际阶段 Timing。

结果与剩余边界见[实施报告](../docs/validation/source-work-count-correction-20260910-cn.md)。

## 补充测例

`fixtures/` 保存测试源码，而不是模型特例：

- `tileops-large-fixed-recipes.json`：官方测试内固定输入形状的来源行与版本。
- `test_tileops_large_supplement.py`：原测试只有固定小输入的 elementwise、pool 等大测例。
- `test_tileops_large_remaining.py`：paged decode、state passing、MoE、RoPE 补充测例。
- `test_tileops_large_leaf_attention.py`：单独调用 backward preprocess/body、sliding attention，以及选择通用 paged MHA 实现的测例。
- `test_tileops_large_leaf_grouped.py`：复用官方 kernel 测试的输入和参考函数，覆盖四个 grouped GEMM 实现；每个 expert 的 M/N/K 均不小于 8192。
- `test_tileops_large_remaining_leaves.py`：非零权重 Lerp、DeltaNet decode 和两个 MoE 入口。
- `test_tileops_large_paged_leaves.py`：分页 KV cache 与 RoPE append/forward，连同页容量一起扩大。

运行时将测试文件复制到固定 TileOps checkout 下新的 `tests/test_tilesight_large_*.py` 文件，
不覆盖上游已有文件。先使用 `collect_large_tileops_cases.py` 收集
（脚本本身已传入 `--collect-only`，调用者只需给输出路径与测试路径），再交给选择器。
`kernel_class` 参数仅是测例覆盖提示；是否覆盖必须以桥接器实际捕获的对象为准，不用于模型路由。

官方 backward 测试的输入生成可能先运行 TileOps forward。桥接器只捕获首个 Kernel 调用，
所以直接重放该测试不一定验证 backward。补充测试用 Torch 准备输入和参考值，
然后仍经原 `Kernel.__call__` 捕获目标，既不增加另一套拦截器，也不计入准备阶段的 Torch kernel。

扩展测例使用新清单和新输出目录。`--exclude-inventory` 可只运行此前清单之外的测例；
已运行清单、源文件和原始结果不得覆盖。模型扫描也可能因 TileOps 构造过程而触发编译，
应与 CUPTI 批次在同一 GPU 上串行执行。汇总可消费多个模型和 CUPTI 输出目录。
显式补充测例不按 Kernel 类去重，否则会丢失同一类的不同常量特化。
汇总器的 `--scope-notes` 可为未运行的共享基类和多程序 wrapper 附上源码审阅说明，
它只影响报告，不过滤测例或参与模型路由。

CUPTI 比较要求三次有效采集且进程间中位数漂移不超过 5%。不满足时保留样本和状态，
不发布正式误差；无模型时间时误差为空，不是零。还会拒绝重复 session 身份，不能用同一次采集的三份副本凑数。
当前桥接/CUPTI 合同测试为 62 项（其中 9 项覆盖设备占用中断后的续跑与排除记录）。

设备占用等外部事件导致中断后，可给 `run_large_tileops_cupti.py` 传入 `--session-plan`：
JSON 的 schema 为 `tileops-scan-session-plan/v1`，`sessions` 将 case ID 映射到要运行的 session 编号列表。
新输出目录必须不存在，旧目录不改写；不传该参数时仍按原顺序运行全部测例及编号。
计划必须明确列出缺失或有证据需要补测的编号，不自动重试失败或重跑已经有效的 session。

事后发现测量条件不成立时，给汇总器传 `--measurement-exclusions`，
使用 `tileops-scan-measurement-exclusions/v1` 的 run/case/session 和 reason 精确定位。
每条排除必须且只能命中一次；run 是唯一的运行时目录名称。
汇总保留原样本、原 `comparison_valid` 和目录来源，另附 `post_capture_exclusion`，
仅在排除之后恰有独立的 session 1/2/3 且满足稳定性条件时计算误差。
新旧替代记录全部可查，不会静默选取较好结果。该参数只作用于离线汇总，不改变采集与模型。

已知采集限制：现有捕获器要求 kernel 调用返回非 None，因此原地写入且返回 None 的合法接口
可能在写元数据前被拒绝。这是计时工具限制，不是目标 kernel 数值错误；本轮保持采集器版本不变，另行记录。
