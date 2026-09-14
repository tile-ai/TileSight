# TileSight for TileLang

把一个明确选中的 TileLang Python kernel 转换成语义事实、phase 与依赖图，再把工作量交给固定版本的 TileSight H200 模型，输出时间估计及其依据。结果可以保存为 JSON、离线 HTML 或 CSV；有周期调度起点的结果还可以导出到 Perfetto 查看流水。

模型时间不是 GPU 实测。能够取得 TIR，也不代表该 kernel 已具备完整 latency 所需的数量、访问和同步证据。缺失条件会保留在结果中；当前边界见[支持说明](docs/support-status-cn.md)。

## 安装

本仓库只发布一个 Python distribution：`tilesight-for-tilelang`，当前版本 `0.3.0`，声明支持 Python 3.10 及以上。

```bash
python -m pip install .
```

开发时可改为 `python -m pip install -e .`。核心数据合同、报告与 runtime 占位只使用标准库。真正分析 kernel 还需要兼容的 TileLang/TVM 环境；冻结参考环境采用 TileLang `0.1.12`。这些依赖不由本包自动安装，也不意味着任意 Python/操作系统组合都已验证过 kernel 执行。

source 模型入口要求 TileSight 官方仓库的干净 checkout，固定提交为 `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。按上游要求准备其依赖，再通过 `--tilesight-source-root`、Python 参数 `tilesight_source_root` 或 `TILESIGHT_SOURCE_ROOT` 指定绝对路径。不能用另一个版本的已导入 TileSight 模块替代。

## 分析一个 Python kernel

在仓库根目录运行，并把 TileSight 路径替换为真实路径：

```bash
tilesight-tilelang-source examples/kernels/gemm.py:build_kernel \
  --factory-args "@examples/configs/gemm-h200-8192-shape.json" \
  --specialization "@examples/configs/gemm-h200-8192-schedule.json" \
  --tilesight-source-root /absolute/path/to/TileSight \
  --output gemm-report.json \
  --report-html gemm-report.html \
  --report-tables gemm-tables
```

示例使用 Bash 换行；PowerShell 可写成一行。入口调用用户构造函数和 `get_tir()`，分析路径自身不继续生成 CUDA/PTX/cubin，也不查询 GPU。但构造函数是用户 Python 代码，不是沙箱，只应运行可信文件。

Python 用法对应同一条模型路径：

```python
import json
from pathlib import Path
from tilesight_for_tilelang.model.api import profile_source_file
from tilesight_for_tilelang.report import render_report_html

shape = json.loads(Path("examples/configs/gemm-h200-8192-shape.json").read_text())
schedule = json.loads(Path("examples/configs/gemm-h200-8192-schedule.json").read_text())
result = profile_source_file(
    "examples/kernels/gemm.py",
    function="build_kernel",
    factory_args=shape,
    specialization=schedule,
    tilesight_source_root="/absolute/path/to/TileSight",
)
print(result.status)
render_report_html(result.payload(), "gemm-report.html")
```

`profile_source_primfunc` 接收已有 PrimFunc。工作量依赖实际输入值时，使用 `input_values` / `--input-values` 提供证据，不按变量名猜测内容。参数、状态和退出码见[用户指南](docs/cli-user-guide-cn.md)。

## 只生成报告

读取已有 JSON 不需要 TileLang、TileSight 或 GPU：

```python
import json
from pathlib import Path
from tilesight_for_tilelang.report import render_report_html, render_report_tables

payload = json.loads(Path("report.json").read_text(encoding="utf-8"))
render_report_html(payload, "report.html")
render_report_tables(payload, "report-tables")
```

已有输出默认不覆盖；需要替换时显式传 `overwrite=True`。新 `report` 包消费数据，不重新进行模型后置证明；旧顶层报告 API 保留原来的严格校验和现场对象适配。详见[报告指南](docs/reporting.md)。

### 用 Perfetto 查看模型流水

Perfetto 是浏览器中的时间线查看工具，Windows 上也可使用。先从已有的模型 JSON 导出文件：

```python
import json
from pathlib import Path
from tilesight_for_tilelang.report import render_report_perfetto

payload = json.loads(Path("gemm-report.json").read_text(encoding="utf-8"))
render_report_perfetto(
    payload, "gemm-best.trace.json", scenario="best", iterations=4,
)
```

用 Chrome 或 Edge 打开 [Perfetto UI](https://ui.perfetto.dev/)，点击 **Open trace file** 选择生成的文件，或将文件拖入页面。点击时间条查看阶段和资源信息；`W`/`S` 缩放，`A`/`D` 左右移动。导出已有 JSON 不需要 GPU、TileLang、TileSight 或额外安装 Perfetto Python 包。

- 展示阶段完成区间、资源服务窗口及跨轮依赖；这些是**模型预测，不是 GPU 实测时间线**。
- 每个文件选择一个周期循环和 `best` 或 `worst` 调度方案；多个循环时指定 `loop_id`。默认展开 4 轮，最多 32 轮，不超过已知循环次数。
- 展示的是局部稳态流水，不包含启动、收尾及完整 grid 中所有 CTA 的执行位置。
- source-pipeline 结果可从官方周期 witness 显示 GQA 等流水，保留节点和依赖的 start/done 端点；其展开单位是 combined period（可能包含多个逻辑迭代）。同时存在旧 loop 与新排程时，用 `loop_id` 或 `schedule_id` 明确选择。
- 没有结构化周期起点的结果（包括 finite-only 结果）只导出说明信息，不会通过累加阶段耗时编造流水；旧 GQA JSON 可重放模型获得新出口，不能仅凭 kernel 名称判断能否展示。

HTML/CSV 继续用于阅读结论和表格。完整参数与数据边界见[报告指南](docs/reporting.md)。

### NCU 实测与联合分析

仓库顶层的 `runtime/` 是独立安装包，提供 NCU 采集、导入及 HTML/CSV 报告。它可以独立报告实测指标，也可以把已验证范围内的资源驻留条件和访存流量反馈到原模型路径，重新得到 TileSight 预测结果。

```sh
python -m pip install ./runtime
tilesight-tilelang-runtime report --observation capture/observation.json --output runtime-report
```

采集需要 NVIDIA GPU、NCU 和相应权限；已有结果的离线报告不需要 GPU。联合分析另外需要根包、TileLang 和指定版本的官方 TileSight。汇总指标分配到 Phase 后属于估计，不是 Phase 实测；无法可靠采用的指标仍保留在报告中。安装、目标 kernel 选择、采集请求和联合命令见 [NCU runtime 使用说明](runtime/README.md)。现有模型报告和 Perfetto 导出不受影响；本轮未增加 runtime 实测时间线导出。

## 代码分工

| 部分 | 负责什么 |
|---|---|
| `contracts/` | 语义事实、phase、Work、模型/runtime结果、报告格式与纯结构校验的唯一数据定义 |
| `model/` | Python/TIR前端、语义映射与注册、图和工作量构建、TileSight适配、完整模型校验 |
| `report/` | 输出 HTML/CSV 报告及 Perfetto 模型时间线；不执行模型或采集 |
| 仓库顶层 `runtime/` | 独立的 NCU 采集、导入、报告及可选联合分析；单独安装 |
| 根包内 `runtime/` | 旧 CUPTI v1 协议及 `not_run` 占位，不与 NCU observation v2 混用 |
| 仓库 `tools/` | 测例、扫描、已有CUPTI/NCU实验与对比；不随wheel安装，不等于runtime产品 |

语义映射数据、数据格式和注册行为分开维护；模型不按 kernel family 选择专用公式。更多内容见[架构](docs/architecture.md)、[数据格式](docs/data-contracts.md)和[语义映射扩展](docs/semantic-mapping.md)。

模型分析仅提供 `tilesight-tilelang-source` 和 `profile_source_file` / `profile_source_primfunc`。旧 `tilesight-tilelang` 编译入口、`profile` / `profile_primfunc` / `profile_tilelang_kernel` 及自测定标成本已退出，不再随 wheel 发布。仍存在的旧模块引用只转发当前共享代码，不包含第二套模型执行器。结构重构之后整合的CTA驻留、GELU表达式复用和取消缓存抽样见[整合记录](docs/refactor-20260911/experimental-integration.md)。

当前用户示例仅包含显式warp-specialized GEMM、GQA、Sum和GELU，源码与运行方式见[四个代表性示例](examples/README.md)。上述GEMM命令使用的是新的显式WS实现，不是历史普通GEMM基线。

## 开发与协作

从[团队开发与迁移指南](docs/development.md)开始：模块边界、针对性测试、兼容路径、版本政策及GitLab协作建议。不要用重新录制历史fixture的方式消除数值或摘要变化。

当前文档见[文档导航](docs/README.md)。已退出实现和实验资料可从冻结提交恢复，见[历史清理计划](docs/design/history-cleanup-plan-20260914-cn.md)，不再与当前使用说明并列发布。
