# 扫描、测例与实验工具

这些工具位于仓库 `tools/`，用于维护 kernel 清单、调用模型、记录实验和比较结果。它们与独立安装的 [NCU runtime 组件](../runtime/README.md) 分开：工具编排测例，runtime 负责单次采集、导入和报告。安装 wheel 不会安装这些仓库脚本；运行脚本需要保留完整 checkout，并按任务安装 pytest、TileOps、TileLang 等依赖。纯报告和数据合同不需要这些采集依赖。

## 首选：固定源码与显式测例

新测试从 [tools/tileops_cases/README.md](../tools/tileops_cases/README.md) 开始。`cases.yaml` 集中记录 Op、kernel 路径、builder、配置和输入，`snapshot.json` 固定 TileOps 版本及文件摘要；`sources/` 保留对应上游源码。Op 仅用于组织，不执行 Op.forward 来推断分派。

```bash
python -m tools.tileops_cases.run list
python -m tools.tileops_cases.run check
python -m tools.tileops_cases.run model --help
python -m tools.tileops_cases.batch --help
```

`list/check` 不访问 GPU。`run model` 调用正式源层模型入口；`batch --model-only` 仅分析模型。正常批次可编排 NCU、联合分析及独立 CUPTI，必须显式选择设备并使用新输出目录，具体参数以套件指南为准。

测试范围由清单决定：跑完清单不等于覆盖所有上游 kernel，Op 数、kernel 数和配置数分别统计。该套件不替换 runtime 产品组件，只负责测例和调用编排。

## 既有 pytest 桥接与其他启动文件

下列旧桥接用于复现已有批次，不作为新测例表的默认入口。它可能执行测试体、Op 构造或 forward，与上面的直接 builder 路径不同。

| 工作 | 实际实现 | 保留的启动文件 |
|---|---|---|
| 收集 pytest 测例、序列化参数 | `tools/cases/collect.py` | `tools/collect_large_tileops_cases.py` |
| 按已有尺寸政策选择测例 | `tools/cases/select.py` | `tools/select_large_tileops_cases.py` |
| 补充/官方 fixture 路径和摘要校验 | `tools/cases/fixtures.py` | `tools/tileops_fixture_source.py` |
| 按单测例编排模型扫描、续跑与排除 | `tools/scan/run.py`、`worker.py` | `tools/run_large_tileops_scan.py`、`large_tileops_scan_worker.py` |
| 既有 CUPTI 捕获实验和 session 编排 | `tools/capture/run.py`、`worker.py` | `tools/run_large_tileops_cupti.py`、`large_tileops_cupti_worker.py` |
| 解析 CUPTI CSV、核对身份和文件 | `tools/compare/cupti.py` | `tools/tileops_cupti_validation.py` |
| 汇总扫描证据 | `tools/compare/scan_summary.py` | `tools/summarize_large_tileops_scan.py` |
| 显式测例的 NCU 联合验证 | `tools/capture/validate_ncu_joint.py` | 直接调用；配合 `tools/run_ncu_source_case.py` |

旧文件只转交实现，命令参数、测例 ID、8K 及以上的既有筛选政策和 fixture 根目录保持不变。目录按任务职责组织，不按 kernel 类型路由模型。pytest 插件仍使用原来的加载名称，共享同一个捕获状态；不重复安装 kernel hook。其他历史校准/审计脚本按原路径保留，本轮不把所有旧实验都改造成新产品接口。

查看实际命令参数（不会启动扫描或 GPU）：

```bash
python tools/collect_large_tileops_cases.py --help
python tools/run_large_tileops_scan.py --help
python tools/run_large_tileops_cupti.py --help
```

真正运行扫描会执行用户测试体及 kernel 构造；CUPTI 捕获会占用 GPU。操作人必须先选择设备、冻结输入和输出目录并确认空闲，不能因为 `--help` 或 CPU 单测通过就认定环境可安全运行。现有 `--reuse-runs` 只接受代码、测试、kernel 和工具摘要均一致的旧观察；结构迁移后的新 checkout 不能复用另一代码版本的活动冻结扫描。

## 单 kernel 身份与对比

NCU 联合验证工具接受 JSON 配置：`device_uuid`、`capture`（cache/clock/replay/warmup/profile_from_start）、`cases`。每例包含显示用 `id`、显式运行时 `target_symbol` 和正式 `profile_source_file` 的 `entry` 参数。`target_symbol` 是实际 GPU 函数名，不能假定等于 TIR 名，也不能靠名称猜算法。`metric_keys` 可选指定注册指标；默认采集组件支持的指标。示例命令：

```sh
python tools/capture/validate_ncu_joint.py --config cases.json --output new-run --ncu /absolute/ncu --driver tools/run_ncu_source_case.py
```

该工具使用已安装的两个 Python 包；driver 要求 buffer 形状为静态值或能由显式 factory 参数求得的确切正整数，输入为零或声明的 uniform_tensor 值，未做数值正确性验证。每例可声明 `runtime_compile_options`（`pass_configs`、有序 `compile_flags`）；不声明即使用空选项，不能称为恢复了原装饰器配置。request/receipt 核对实际输入规格与选项，未知 scalar 参数或隐藏 PrimFunc 编译属性明确拒绝。新输出目录包含逐例请求、精确目标、源清单、原始 NCU 文件、独立及联合报告、采用清单。失败时保存已取得结果并停止，不自动改名、跳过失败或重试权限问题。修正配置后的重跑使用新目录。这里的 NCU duration 与 CUPTI 全仓统计分开。

权威身份算法现在位于 `contracts/identity/workload.py`，旧工具引用同一组函数。stable workload v2 原样保留；含 `model_input_values` 的 v3 也原样保留。kernel 类名只是被记录的身份字段，不用于选择模型公式。

prediction 身份另外绑定 adapter、TileSight、校准与模型请求；measurement 身份另外绑定编译产物、精确 CUDA symbol、launch signature、GPU UUID、采集合同与 run。不能仅按显示名称或测例名连接模型和测量。

`contracts/runtime/cupti.py` 的 `CuptiKernelStatistics` 是原有统计字段的唯一类型。trace 行是原始样本，summary 仅核对身份和实例数，不从舍入后的 summary 重新生成样本。`report/comparison.py` 承接原模型/CUPTI 数学，`contracts/comparison.py` 定义其结果字段。统计与相对误差不在扫描脚本中另写第二套。

## 历史记录与新来源清单

R0/R1 一次性扫描发布与入口观测流程已退休：移除 R0 capture/validate/compare、R1 candidate 重建、观测 runner/专属插件、surface audit、observation validate 和 transition render，以及对应六份冻结发布/观测 JSON。精确清单与测试承接见[退出台账第 6 节](plans/contracts-test-triage-20260920-cn.md#61-删除范围)，原工具和发布物可从 Git 历史恢复。新工作使用[固定源码与显式测例套件](../tools/tileops_cases/README.md)；上述现行 pytest 桥接、provider 与 Stage7 共享资料继续保留。历史环境 hash、来源 label 和旧报告保留当时记录，不重新计算为新冻结结果。

用户演示只保留[四个代表性示例](../examples/README.md)：显式WS GEMM、GQA、Sum、GELU。旧普通GEMM、softcap Attention、混合elementwise/reduction源文件及原配置已移到`tests/fixtures/source_examples/`。旧复现工具和M6的`check_fresh_source.py`仍使用冻结测例；传入的`--examples`应是`tests/fixtures/source_examples/kernels`，不能用当前的WS GEMM替代历史身份。

历史 direct-store v4 等自测成本不参与正式源层模型路由；相关旧实验记录只用于追溯，不作为当前成本选择或验证入口。

`tools/ncu_gqa_fa3_20260911/` 的固定实验文件保留原路径。已部署批次是否仍在执行，应检查实际进程；不能由历史文档判断其状态，也不要覆盖其输出。
