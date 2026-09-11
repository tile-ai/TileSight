# 扫描、测例与实验工具

这些工具位于仓库 `tools/`，用于维护 kernel 清单、调用模型、记录实验和比较结果，不属于待开发的 runtime 执行产品。安装 wheel 不会安装这些仓库脚本；运行脚本需要保留完整 checkout，并按任务安装 pytest、TileOps、TileLang 等依赖。纯报告和数据合同不需要这些采集依赖。

## 职责与稳定启动文件

| 工作 | 实际实现 | 保留的启动文件 |
|---|---|---|
| 收集 pytest 测例、序列化参数 | `tools/cases/collect.py` | `tools/collect_large_tileops_cases.py` |
| 按已有尺寸政策选择测例 | `tools/cases/select.py` | `tools/select_large_tileops_cases.py` |
| 补充/官方 fixture 路径和摘要校验 | `tools/cases/fixtures.py` | `tools/tileops_fixture_source.py` |
| 按单测例编排模型扫描、续跑与排除 | `tools/scan/run.py`、`worker.py` | `tools/run_large_tileops_scan.py`、`large_tileops_scan_worker.py` |
| 既有 CUPTI 捕获实验和 session 编排 | `tools/capture/run.py`、`worker.py` | `tools/run_large_tileops_cupti.py`、`large_tileops_cupti_worker.py` |
| 解析 CUPTI CSV、核对身份和文件 | `tools/compare/cupti.py` | `tools/tileops_cupti_validation.py` |
| 汇总扫描证据 | `tools/compare/scan_summary.py` | `tools/summarize_large_tileops_scan.py` |

旧文件只转交实现，命令参数、测例 ID、8K 及以上的既有筛选政策和 fixture 根目录保持不变。目录按任务职责组织，不按 kernel 类型路由模型。pytest 插件仍使用原来的加载名称，共享同一个捕获状态；不重复安装 kernel hook。其他历史校准/审计脚本按原路径保留，本轮不把所有旧实验都改造成新产品接口。

查看实际命令参数（不会启动扫描或 GPU）：

```bash
python tools/collect_large_tileops_cases.py --help
python tools/run_large_tileops_scan.py --help
python tools/run_large_tileops_cupti.py --help
```

真正运行扫描会执行用户测试体及 kernel 构造；CUPTI 捕获会占用 GPU。操作人必须先选择设备、冻结输入和输出目录并确认空闲，不能因为 `--help` 或 CPU 单测通过就认定环境可安全运行。现有 `--reuse-runs` 只接受代码、测试、kernel 和工具摘要均一致的旧观察；结构迁移后的新 checkout 不能复用另一代码版本的活动冻结扫描。

## 单 kernel 身份与对比

权威身份算法现在位于 `contracts/identity/workload.py`，旧工具引用同一组函数。stable workload v2 原样保留；含 `model_input_values` 的 v3 也原样保留。kernel 类名只是被记录的身份字段，不用于选择模型公式。

prediction 身份另外绑定 adapter、TileSight、校准与模型请求；measurement 身份另外绑定编译产物、精确 CUDA symbol、launch signature、GPU UUID、采集合同与 run。不能仅按显示名称或测例名连接模型和测量。

`contracts/runtime/cupti.py` 的 `CuptiKernelStatistics` 是原有统计字段的唯一类型。trace 行是原始样本，summary 仅核对身份和实例数，不从舍入后的 summary 重新生成样本。`report/comparison.py` 承接原模型/CUPTI 数学，`contracts/comparison.py` 定义其结果字段。统计与相对误差不在扫描脚本中另写第二套。

## 历史记录与新来源清单

用户演示只保留[四个代表性示例](../examples/README.md)：显式WS GEMM、GQA、Sum、GELU。旧普通GEMM、softcap Attention、混合elementwise/reduction源文件及原配置已移到`tests/fixtures/source_examples/`。旧复现工具和M6的`check_fresh_source.py`仍使用冻结测例；传入的`--examples`应是`tests/fixtures/source_examples/kernels`，不能用当前的WS GEMM替代历史身份。

Stage-F 和 direct-store v4.1 当前生产代码清单已指向重构后的实际定义文件，并保留必要入口引用。旧 manifest 不会自动变成新代码的确认记录：文件摘要或 registry 快照不符时仍拒绝。历史 Stage-F 快照在冻结基线本身也存在 registry drift；本轮不修改快照或放宽校验来消除这一历史问题。

`tools/ncu_gqa_fa3_20260911/` 四个固定文件保留原路径和内容。已部署的 NCU 实验及正在执行的 adapter-scan-v3、full-cupti-v3-cont1 不属于本次本地迁移操作范围，不能覆盖或重启它们。
