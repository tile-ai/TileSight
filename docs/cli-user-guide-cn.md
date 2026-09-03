# 命令行与 Python 用户指南

适用版本：Python 包 `0.3.0`，JSON 报告格式 `tilesight-for-tilelang-profile/1.4`。

## 1. 最小示例

```bash
tilesight-tilelang profile examples/kernels/gemm.py:build_kernel \
  --gpu h200 \
  --factory-args @examples/configs/gemm-h200-shape.json \
  --specialization @examples/configs/gemm-h200-schedule.json \
  --device 0
```

命令行最终调用的就是公开 Python 函数 `profile(...)`。它把分析放到一个单独的短生命周期进程中，主要为了
隔离 TileLang、TVM、CUDA 和 TileSight 的日志及全局状态，不是另一套分析实现。

## 2. 怎样指定 kernel

`FILE:FUNCTION` 中：

- `FILE` 是 Python 文件；
- `FUNCTION` 是构造 kernel 的 Python 函数，不是 PrimFunc 名；
- 构造函数可以返回 TileLang kernel、PrimFunc 或 IRModule；
- IRModule 中有多个 PrimFunc 时，必须再传 `--prim-func NAME`。

参数分成两组，不能混用：

```text
--factory-args    → FUNCTION(**factory_args)
--specialization → kernel.get_tir(**specialization)
```

两者都接受 JSON 文本或 `@文件路径`。用户文件会像普通 Python 模块一样执行，拥有当前用户权限。因此不要
分析来源不可信的 Python 文件；独立进程只隔离运行状态，不是安全沙箱。

## 3. 全部命令行参数

| 参数 | 作用 |
|---|---|
| `FILE:FUNCTION` | 必填，目标构造函数 |
| `--gpu NAME` | 必填，例如 `h200` |
| `--factory-args JSON|@FILE` | 传给构造函数的参数 |
| `--specialization JSON|@FILE` | 传给 `get_tir(...)` 的参数 |
| `--prim-func NAME` | IRModule 中明确选择 PrimFunc |
| `--source-root DIR` | 解析相对源码路径时使用的根目录 |
| `--target TARGET` | 覆盖默认 CUDA target |
| `--ir-only` | 只读取和分析 TIR，不编译 CUDA |
| `--device N` | 选择 CUDA 设备 |
| `--calibration auto\|none\|PACK_ID` | 选择定标数据，默认 `auto` |
| `--compile-options JSON|@FILE` | 传给编译步骤的额外选项 |
| `--cache-dir DIR` | 编译缓存目录 |
| `--cache-l2-hit-rate-threshold RATE` | 把预测 L2 命中率低于该值的访问标为问题，默认 `0.5` |
| `--artifact-dir DIR` | 保存独立进程的日志 |
| `--format human\|json` | 人工可读或 JSON 输出 |
| `--output-file FILE` | 把最终结果写入文件 |
| `--report-tables DIR` | 写出一组 UTF-8 CSV 表格、原始报告和索引 |
| `--report-html FILE` | 写出不依赖网络的单文件 HTML 报告 |
| `--overwrite-report` | 允许替换已有的 CSV 目录或 HTML 文件 |
| `--verbose` | 显示更详细的步骤状态和日志尾部 |

程序没有 `--fallback-policy` 参数。缺少定标或分析信息时会明确返回未完成及原因，不会用一个隐藏的通用
数值补齐。

## 4. 三种常用方式

### 完整分析

让程序取得 TIR、编译、补充编译后信息、建立依赖图、计算阶段耗时并调用 TileSight：

```bash
tilesight-tilelang profile path/to/kernel.py:make_kernel \
  --gpu h200 \
  --factory-args @shape.json \
  --specialization @schedule.json \
  --device 0
```

用户不需要提供 CUDA 文件。当前环境需要有 TileLang、TileSight 和可用的 CUDA 编译工具。

### 只分析 TIR

```bash
tilesight-tilelang profile path/to/kernel.py:make_kernel \
  --gpu h200 \
  --factory-args @shape.json \
  --specialization @schedule.json \
  --ir-only
```

这种方式适合检查程序树、操作和依赖。因为没有编译后的物理信息，最终 GPU 时间可能无法计算。

### 保存 JSON

```bash
tilesight-tilelang profile path/to/kernel.py:make_kernel \
  --gpu h200 \
  --factory-args @shape.json \
  --specialization @schedule.json \
  --device 0 \
  --format json \
  --output-file report.json
```

第三方库打印的内容不会混进 JSON。进程之间只通过内部的 `report.json` 传递结果。

### 保存表格和 HTML

```bash
tilesight-tilelang profile path/to/kernel.py:make_kernel \
  --gpu h200 \
  --factory-args @shape.json \
  --specialization @schedule.json \
  --device 0 \
  --output-file report.json \
  --report-tables report-tables \
  --report-html report.html
```

`--report-tables` 生成多张 CSV 表，以及 `report.json` 和记录文件摘要的 `index.json`。CSV 使用 UTF-8
with BOM，可直接用常见表格软件打开。`--report-html` 生成一个离线文件，不会加载网站、字体或脚本。
两种形式都由主进程读取并校验分析子进程的 `report.json` 后生成，不会各自重新分析 kernel。

## 5. 报告字段

最终对象是 `AdapterProfileReport`。主要字段如下：

| 字段 | 含义 |
|---|---|
| `overall_status` | `complete`、`partial` 或 `failed` |
| `entry` | 用户指定的文件、函数、参数和 PrimFunc |
| `compilation` | 是否编译以及编译结果摘要 |
| `device` | GPU 和 target 信息 |
| `calibration` | 使用的定标包、GPU、频率和内容摘要 |
| `census` | TIR 中出现了哪些节点和调用 |
| `semantic_plan` | 完整程序树、操作、数据访问、阶段和依赖 |
| `semantic_analysis` | 读取 TIR 时发现的问题及来源位置 |
| `readiness` | 每项数值还缺不缺信息；字段名保留为代码接口 |
| `numeric_results` | TileSight 算出的重复循环时间或完整模型时间 |
| `model_performance` | Tile 操作与元数据、操作和阶段的对应、实际发送给 TileSight 的图、阶段耗时、资源、周期、完整网格执行、内存结果和诊断 |
| `stages` | 取得程序、编译、建图、定标和调用模型等步骤的状态 |
| `analysis_provenance` | 本项目和各上游软件版本、设备及输入摘要 |

`overall_status` 的含义：

- `complete`：所需信息齐全并得到数值；
- `partial`：返回已经取得的内容，但至少有一项数值算不出来；
- `failed`：在取得或解析目标程序前失败。

`numeric_results` 目前主要包含两类数值：

- `periodic_dag`：重复循环每隔多久可以开始下一轮；
- `full_native`：循环前工作、重复循环和循环后工作组合出的完整模型时间。

每个 `numeric_results[*]` 还包含 `memory_analysis`。其状态为：

- `cache_complete`：缓存分层结果完整，并已用于该项时间计算；
- `cache_approximate`：结果使用了报告中列明的近似，并已用于时间计算；
- `cache_fallback`：现有信息不足以做缓存分析，时间仍由原有成本路径计算；
- `cache_failed`：缓存分析发生非预期错误，不会伪装成证据不足。

报告保存 L1.5、L2 和显存流量及命中率、每个访问与 TileSight 阶段的对应关系、shared-memory
流量和服务时间，以及仅由 shared-memory 容量推得的 CTA 上限。逐访问无法归因的脏数据写回字段为
`null`，不会用零代替未知。`--cache-l2-hit-rate-threshold` 只改变问题标记，不会改变 TileSight
计算出的缓存结果或时间。

一个总报告可以是 `partial`，但其中某个数值已经成功。因此调用方应逐项读取
`numeric_results[*].overall_status`，不要只看总状态。

`model_performance.diagnoses` 覆盖流水线限制、跨层搬运、缓存利用、计算与访存重叠、负载不均和模型偏差。
它们只依据模型证据：缺少证据时写为 `inconclusive`，没有运行时数据时模型偏差写为
`not_evaluated`，不会把未知写成“没有问题”。

诊断按所需信息选择结果范围，而不是给每个数值请求重复生成同一组结论：流水限制和计算/访存重叠读取
`periodic_dag`；SM 尾波、CTA 负载和模型偏差优先读取 `full_native`；跨层搬运和缓存利用仍分别读取每个请求，
因为不同请求的访存上下文可能不同。若报告包含完整网格结果，周期请求不会再额外报告“缺少网格”；只有整份报告
都没有完整网格结果时，才会生成一次 `not_evaluated` 的 SM 尾波记录。HTML 卡片会同时显示来源
`request_id` 和分析范围，避免把局部周期结论误读为完整 kernel 结论。

每个 `model_performance.request_reports[*]` 都有 `tile_operations`。它记录操作类别、逻辑形状、读写缓冲区、
访存方式、布局、事实来源，以及操作与 phase 的对应关系。只有一个操作严格对应一个 phase 时，表格中的
`attributed_operation_latency_s` 才有值；合并或拆分的情况只显示 `bound_phase_latency_s`，不会把复合阶段的
耗时重复算给每个操作。

CSV/HTML 额外提供：

- `overview`：报告状态、kernel、各分析范围的核心时延、稳态周期、限制项、尾波和内存分析状态；
- `hotspots`：同一请求和执行上下文中的阶段耗时排序；
- `hardware_hierarchy`：按 tensor、CUDA、SFU、TMA、shared memory 等资源汇总的服务需求；
- `scale_unit_timings`：每个工作单元、驻留组、尾波、kernel 主体和总时间；
- `periodic_regions.limiting_bound`：资源、依赖或流水容量中决定稳态周期的限制项；
- `table_catalog`：每张 CSV 属于概览、结果、程序结构还是审计明细，以及默认展示方式和行数。

`hardware_hierarchy.service_demand_s` 是服务时间之和，不是经过时间；阶段之间可能重叠，不能把该列当成
kernel 总时间。

HTML 按“报告概览 → 发现的性能问题 → 性能分析结果 → 程序结构 → 审计附录”组织。首屏明确标注所有时间均为
模型估计，不是运行时实测。诊断按结果分组：`detected` 作为“确凿问题”用红色卡片直接展示；`inconclusive` 和
`not_evaluated` 作为“证据不足”用灰色折叠区展示；`not_detected` 作为“未发现问题”用绿色折叠区展示。
相同问题在多个分析范围中只显示一张汇总卡片，并列出各范围结论。阶段、依赖、诊断指标、证据和假设等完整字段
统一保留在默认折叠的审计附录。CSV 和 JSON 仍保留所有原始记录，不受 HTML 展示顺序影响。

## 6. Python 接口

```python
from tilesight_for_tilelang import profile, render_report_html, render_report_tables

report = profile(
    file="examples/kernels/gemm.py",
    function="build_kernel",
    factory_args={"m": 128, "n": 16896, "k": 8192},
    specialization={
        "block_M": 128,
        "block_N": 128,
        "block_K": 32,
        "num_stages": 3,
        "thread_num": 128,
        "enable_rasteration": False,
    },
    gpu="h200",
    device=0,
)

for result in report.numeric_results:
    print(result.request_id, result.overall_status)

render_report_tables(report, "report-tables")
render_report_html(report, "report.html")
```

已有 TileLang kernel 或 PrimFunc 时，可分别使用：

```python
profile_tilelang_kernel(...)
profile_primfunc(...)
```

包根目录公开并保持兼容的名称为：

```text
profile
profile_tilelang_kernel
profile_primfunc
KernelEntry
AdapterProfileReport
NumericRequestResult
RequestMemoryAnalysis
build_report_view_model
render_report_tables
render_report_html
Diagnostic
```

## 7. 退出码

| 退出码 | 含义 |
|---:|---|
| 0 | 报告完整 |
| 1 | 报告可读，但至少一项数值未完成 |
| 2 | 命令行或 JSON 参数错误，尚未启动分析进程 |
| 3 | 得到合法报告，但分析失败 |
| 4 | 独立进程、结果文件、日志文件或表格、网页生成发生错误 |
| 130 | 用户中断 |

第三方异常会被归到它发生的步骤，例如 `entry`、`compilation`、`calibration` 或
`tilesight_backend`。原始日志只帮助排错，不用来决定错误类型，因此上游日志措辞变化不会破坏错误处理。

## 8. 日志和排错

第三方 stdout/stderr 只保留最后一部分，内存上限 1 MiB，失败时默认显示最多 16 KiB。指定
`--artifact-dir DIR` 会保存 `cli-worker.log`。日志可能包含本机绝对路径，不要把它当作可公开报告。

常见问题：

- 目标函数找不到：确认 `FILE:FUNCTION` 指向 Python 构造函数；PrimFunc 名用 `--prim-func`。
- 参数传错：形状和构造参数放 `--factory-args`，`get_tir(...)` 参数放 `--specialization`。
- 完整模式不能编译：检查 TileLang、TileSight、CUDA 工具和 target；只检查 TIR 可先用 `--ir-only`。
- 报告为 `partial`：查看 `stages`、`readiness` 和错误码，确定缺少的是程序信息、编译结果还是阶段耗时。
- 与 CUPTI 不一致：确认 GPU 和频率与定标数据一致，并记住 TileSight 估计的是良好实现可以达到的时间。

当前已支持和未支持的范围见[支持状态](support-status-cn.md)。
