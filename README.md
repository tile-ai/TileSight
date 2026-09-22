# TileSight for TileLang

默认从 TileLang lowering 的中间 TIR 提取 tile 操作、工作量和依赖；同次 lowering 的最终 device IR 能可靠关联时，补充线程数、shared-memory 分配等执行环境。结果交给 TileSight 的 H200 成本、缓存与流水分析。模型路径不生成 CUDA/PTX、不运行 GPU。另有独立 NCU 组件，用于实测报告及采用合格观测后的联合预测。

分析对象是一个明确选中的 kernel 及其输入、配置，不是整个 Op.forward。模型结果不是 GPU 实测；取得 TIR 也不等于所有工作量、访问和同步信息均已支持。当前边界见[支持说明](docs/support-status-cn.md)。

工具围绕流水瓶颈、跨层级搬运、缓存利用、计算与搬运重叠、负载不均、模型预测偏差六类问题组织证据。原理及问题定义集中维护在[公开技术文档仓库](https://github.com/superAngGao/tilelang4tilesight-doc)；本仓库说明实际安装、使用和开发方式。

## 选择使用方式

本页对应 `87f6ae2` 集成版本。高级 IR 分析和自动选择的 Python 接口已接入，CLI、manifest 和联合路径的完整接线仍在推进，见下方“分析路径”及[当前支持边界](docs/support-status-cn.md)。

| 方式 | 输入与结果 | 入口 |
|---|---|---|
| 模型分析 | Python kernel、构建参数及必要输入值 → Perfetto、诊断、JSON/CSV | `tilesight-tilelang-source` / `profile_source_file` |
| 独立 NCU | 精确目标 kernel 的采集请求或已有观测 → 实测报告 | `tilesight-tilelang-runtime capture / import / report` |
| 联合分析 | 同一 kernel 的源模型与合格观测 → 原模型、联合预测和实测对比 | `tilesight-tilelang-runtime prepare / joint` |
| 离线报告 | 已有模型／联合 JSON → HTML 问题总览、Perfetto 流水、JSON/CSV | `render_report_bundle` |

报告先看 `report.html`：测例配置、预测与实测时间、六类问题结论；详细指标、依据和假设点击展开。流水与资源占用单独导出为 Perfetto 文件，工具链接：[Perfetto](https://ui.perfetto.dev)。两种展示复用同一份诊断数据，不各自计算结论。

联合分析采用匹配的执行容量和访存需求，不把实测总时间倒推成 Phase 成本。无法可靠采用的观测保留在报告中。

## 安装与环境

仓库包含两个 Python 发行包，当前均为 `0.4.0`，声明 Python >=3.10。runtime 精确依赖同版本根包的纯合同；NCU 报告仍不需要 TileLang/TVM/TileSight：

```bash
# 模型分析和模型报告
python -m pip install .

# 独立 NCU 采集、报告；自动要求同版本根合同包
python -m pip install ./runtime
```

开发安装可分别使用 `python -m pip install -e .` 和 `python -m pip install -e ./runtime`。

| 场景 | 还需要什么 |
|---|---|
| 读取已有 JSON、生成离线报告 | 不需要 GPU、TileLang 或 TileSight |
| 模型分析 | 可用的 TileLang/TVM 环境及指定版本的 TileSight；参考环境为 TileLang `0.1.12` |
| NCU 采集 | NVIDIA GPU、NCU、目标 kernel 的编译/执行环境和性能计数器权限 |
| 联合分析 | 模型分析环境与 runtime 包；已有观测可离线重算，无需重新采集 |

模型入口要求官方 TileSight 的干净 checkout，固定提交 `7dd2179f0e8f89039cd1296b184750cde759fa5d`。准备上游依赖后，通过 `--tilesight-source-root`、Python 参数 `tilesight_source_root` 或环境变量 `TILESIGHT_SOURCE_ROOT` 指定其绝对路径。TileLang/TVM 和 TileSight 不由本包自动安装。当前仍使用官方 DAG 和 `model_native`，未切换到新 `Program → analyze()` 接口。

默认模型路径调用 builder / `get_tir()` 后执行目标相关的 TIR lowering，读取 `LowerTileOp` 前快照及可用的后续 device 信息，但在 CUDA codegen 前停止，不调用 nvcc。但导入依赖可能需要 CUDA 相关库，用户构造函数也不是沙箱，只应运行可信代码。Python 版本声明不代表所有操作系统和依赖组合均已验证。

## 分析一个 kernel

从仓库根目录运行以下 GEMM 示例：

```bash
tilesight-tilelang-source examples/kernels/gemm.py:build_kernel \
  --target sm_90a \
  --factory-args "@examples/configs/gemm-h200-8192-shape.json" \
  --specialization "@examples/configs/gemm-h200-8192-schedule.json" \
  --tilesight-source-root /absolute/path/to/TileSight \
  --output gemm-report.json \
  --report-dir gemm-report
```

以上使用 Bash 换行；PowerShell 可写成一行。Python 调用同一模型入口：

```python
import json
from pathlib import Path
from tilesight_for_tilelang.model.api import profile_source_file
from tilesight_for_tilelang.report import render_report_bundle

shape = json.loads(Path("examples/configs/gemm-h200-8192-shape.json").read_text(encoding="utf-8"))
schedule = json.loads(Path("examples/configs/gemm-h200-8192-schedule.json").read_text(encoding="utf-8"))
result = profile_source_file(
    "examples/kernels/gemm.py",
    function="build_kernel",
    factory_args=shape,
    target={"kind": "cuda", "arch": "sm_90a"},
    specialization=schedule,
    tilesight_source_root="/absolute/path/to/TileSight",
)
print(result.status)
render_report_bundle(result.payload(), "gemm-report")
```

已有 PrimFunc 可用 `profile_source_primfunc`。工作量需要具体输入值时，通过 `input_values` / `--input-values` 提供；仍无法解析则返回相应失败或不支持信息。参数、状态及退出码见[用户指南](docs/cli-user-guide-cn.md)。

### 分析路径

当前 Python prepare/profile 接口接受 `analysis_path`；CLI 和 `examples/run.py` 暂未提供该选择参数。

| 参数 | 行为 | 当前边界 |
|---|---|---|
| 不传 | 保留原 middle 路径与旧请求格式 | 现有 manifest/runtime 调用继续使用此方式 |
| `"middle-ir"` | 分析 `LowerTileOp` 前中间 IR，采用可靠的 device 补充证据 | 显式参数产生新版请求，尚不能导出旧 v4 manifest |
| `"high-ir"` | 从 lowering 前快照分析用户的计算意图 | 源层估计；不具备本轮 runtime 联合反馈资格 |
| `"auto"` | 优先 middle，仅对已登记的可回退原因尝试 high | 不是任意异常都回退；原生分析原因码仍待补齐，不是默认模式 |

例如在上面的 Python 调用中增加 `analysis_path="high-ir"`。auto 候选共享同一份固定输入和源快照，最终只选择一条完整分析路径，不混合两层的 phase 或预测值；auto 首版要求 JSON 输入，不接受非空 live `runtime_arguments`。选择和尝试记录进入 JSON、HTML、Perfetto；CSV 路径元数据仍待补齐。

本轮四个 example 在两层均得到模型 latency，并生成报告。固定 **54 项是 middle IR 专项**；高级 IR 的全仓测试按中央 **273 项测例**单独统计，两者不是已支持 kernel 总数。实时任务和原始证据见[集成记录](docs/validation/parallel-ir-coverage-progress-20260922-cn.md)。

### 四个代表性示例

| 示例 | 用途 |
|---|---|
| 显式 warp-specialized GEMM | 矩阵乘、异步搬运与流水 |
| 显式 warp-specialized GQA | 多执行角色、跨轮依赖与复合工作量 |
| Sum | 归约及访存 |
| GELU | 逐元素计算与表达式复用 |

入口、固定参数和源码版本见 [examples/README.md](examples/README.md)。示例是使用演示，不是全仓支持或精度证明。

四例已提供统一入口 `examples/run.py`：`--mode model` 只分析模型，`runtime` 生成 NCU 独立报告，`joint` 采集并联合重算，`all` 输出三类报告。形状参数、编译配置及采集驱动已绑定；实测时用户提供设备 UUID 和 NCU 路径，命令见示例指南。

## NCU 实测与联合分析

独立报告已有观测：

```bash
tilesight-tilelang-runtime report --observation capture/observation.json --output runtime-report
```

首次采集需要准备目标 driver 和请求文件，不能只凭 kernel 名称将观测与模型关联。完整的 `prepare → capture → joint → report` 命令、身份要求、反馈范围和失败处理统一见 [runtime 使用说明](runtime/README.md)。

NCU 的 kernel 汇总不是 Phase 实测；按模型需求分配的观测仍属于推导值。CUPTI 批量计时另在测试工具中，不与 NCU duration 混为同一字段。

## 输出报告

从已有模型 JSON 生成离线 HTML 与 CSV：

```python
import json
from pathlib import Path
from tilesight_for_tilelang.report import render_report_html, render_report_tables

payload = json.loads(Path("gemm-report.json").read_text(encoding="utf-8"))
render_report_html(payload, "report.html")
render_report_tables(payload, "report-tables")
```

已有输出默认不覆盖，需要替换时显式传 `overwrite=True`。runtime observation 和联合结果使用 runtime 的报告命令，不混用结果格式。

已有模型排程可通过 `render_report_perfetto` 导出 Chrome Trace JSON；参数见[报告指南](docs/reporting.md)。它是模型时间线，不是 GPU 实测，缺少阶段起点时不编造流水。工具链接：[Perfetto](https://ui.perfetto.dev/)。

## 开发与测试

| 位置 | 职责 |
|---|---|
| `src/tilesight_for_tilelang/contracts/` | 数据格式、身份、序列化及纯校验 |
| `src/tilesight_for_tilelang/model/` | Python/TIR、语义、工作量、依赖及 TileSight 接入 |
| `src/tilesight_for_tilelang/report/` | 模型结果的 HTML、CSV 和排程导出 |
| 仓库顶层 `runtime/` | 独立 NCU 采集、报告与联合分析包 |
| `tools/tileops_cases/` | 固定 TileOps 源码、集中测例表、模型/NCU/CUPTI 测试 |
| `tests/` | 接口、语义和回归测试 |

从[开发指南](docs/development.md)、[架构](docs/architecture.md)、[数据格式](docs/data-contracts.md)与[语义映射](docs/semantic-mapping.md)开始。模型不按 kernel 类别选择专用公式。

新的 TileOps 测试使用[固定测例套件](tools/tileops_cases/README.md)，不执行 Op.forward 来猜分派结果；旧 pytest 桥接仅供已有批次复现，见[工具指南](docs/tools.md)。

旧编译入口和自测成本已退出正式分析；保留旧结果读取能力不代表存在第二套成本模型。兼容边界单列在[用户指南](docs/cli-user-guide-cn.md)和[报告指南](docs/reporting.md)，不作为新用户入口。

## 文档

- [实现仓库文档导航](docs/README.md)：使用、开发、支持状态和验证记录。
- [公开技术路线](https://github.com/superAngGao/tilelang4tilesight-doc)：两条路径、流水与缓存接口；协议对照索引在该仓库维护。
