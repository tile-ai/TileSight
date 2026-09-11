# TileSight for TileLang

## 纯 TIR 的 TileSight H200 入口

当前开发分支新增了一条更轻的分析路径。它只执行用户的 Python kernel
构造函数并调用 `get_tir()`，不会继续生成 CUDA、PTX、cubin 或 SASS，也不会查询
本机 GPU。阶段工作量、缓存流量、资源耗时和完整 kernel 时间都交给固定版本的
TileSight H200 模型计算；本项目只负责从 TIR 提取操作、工作量、循环和依赖关系。

目前已跑通 8192 及以上尺寸的 GEMM、Attention 和 GQA。安装本项目后，可以使用：

```bash
export TILESIGHT_SOURCE_ROOT=/absolute/path/to/TileSight

tilesight-tilelang-source examples/kernels/gemm.py:build_kernel \
  --factory-args @examples/configs/gemm-h200-8192-shape.json \
  --specialization @examples/configs/gemm-h200-8192-schedule.json \
  --output gemm-8192-report.json \
  --report-html gemm-8192-report.html \
  --report-tables gemm-8192-tables

tilesight-tilelang-source examples/kernels/softcap_attention.py:build_kernel \
  --factory-args @examples/configs/attention-h200-8192.json \
  --output attention-8192-report.json

tilesight-tilelang-source examples/kernels/softcap_attention.py:build_kernel \
  --factory-args @examples/configs/gqa-h200-8192.json \
  --output gqa-8192-report.json
```

`TILESIGHT_SOURCE_ROOT` 必须指向 TileSight 正式仓库 commit
`48e4158459bee5df830ae4ab7dda541edaa3dc4d` 的干净绝对路径。结果只写入
`--output` 指定的 JSON 文件；TileLang、TVM 或 TileSight 的普通日志不会被当作结果解析。

Python 调用方式如下：

```python
from tilesight_for_tilelang import profile_source_file

result = profile_source_file(
    "examples/kernels/gemm.py",
    function="build_kernel",
    factory_args={"m": 8192, "n": 8192, "k": 8192},
    specialization={
        "block_M": 128,
        "block_N": 128,
        "block_K": 64,
        "num_stages": 3,
        "thread_num": 128,
        "enable_rasteration": False,
    },
)

print(result.periodic.loops[0].best_ii_s)
print(result.native.periodic_best_order.kernel_body_s)
```

当前 Python/TIR 入口也可以使用同一套 HTML 和 CSV 报告接口：

```python
from tilesight_for_tilelang import render_report_html, render_report_tables

render_report_html(result, "report.html")
render_report_tables(result, "report-tables")
```

也可以将之前保存的源分析 JSON 用 `json.load()` 读入后传给这两个函数，
无需再次运行模型或访问 GPU。网页保留原有布局，展示 kernel 主体时间、II、
阶段耗时和周期时间线；完整源结果保留在折叠的证据表及 CSV 附带的 JSON 中。
未保存的操作对应明细、缓存命中率和诊断结论明确标为未提供，不从耗时反推，
也不把模型计算成功当作没有性能问题。阶段时间均为模型值，并非运行时实测。

HTML 和表格默认不覆盖已有文件；CLI 使用 `--overwrite-report`，Python 使用
`overwrite=True` 显式允许覆盖。JSON、HTML、表格目录应使用互不嵌套的不同路径。
若报告导出失败，CLI 返回 2，并在 stderr 输出 `SOURCE_REPORT_RENDER_FAILED`；
已经成功生成的分析 JSON 不会被导出错误覆盖。原有不带导出选项的行为保持不变。

这里的周期时间和完整 GEMM/Attention/GQA 时间都来自通用依赖图：本项目负责把 TIR
转换成工作量、依赖、有限循环和 grid，操作耗时、周期调度与有限区域求值由 TileSight
正式版本提供。`result.composite` 只保留 TileSight general GEMM/FA3 专用路径的旁路对照，
不拥有 `kernel_body_latency`。当前结果是 H200 上优化良好实现的模型估计，不是 CUPTI 实测值。

本项目让 [TileSight](https://github.com/tile-ai/TileSight) 可以分析
[TileLang](https://www.tilelang.com/) kernel。用户指定一个 Python 文件、其中用于构造 kernel 的函数和
参数，程序会自动取得 TileLang 的 TIR，读出计算、访存、循环和依赖关系，调用 TileSight 估计运行时间。

```text
TileLang kernel
  → 读取 TIR 中的操作、循环、访存和依赖
  → 建立带依赖关系的阶段图
  → 为每个阶段计算耗时
  → 交给 TileSight 分析各阶段怎样重叠
  → 输出估计时间和详细依据
```

这里的 TIR 是 TileLang 经初步编译后得到的结构化程序。与直接分析 Python 源码相比，它已经明确表示循环、
缓冲区、读写位置和 TileLang 操作，更适合作为稳定的分析入口。

## 当前能做什么

- 用户只需指定文件、构造函数和参数，不需要手工准备 CUDA 或 cubin 文件；
- 支持矩阵乘、普通访存、逐元素计算和归约的组合，不要求用户声明 kernel 属于 GEMM 或 Attention；
- 保留完整的程序树，并从中计算执行顺序、数据依赖和循环依赖；
- 把重复执行的循环与循环前后的工作分开，既能估计单轮时间，也能估计整个 kernel 的模型时间；
- 对访存和循环关系完整的 H200 kernel，调用 TileSight 缓存模型预测 L1.5/L2/显存流量和命中率，并报告 shared-memory phase 服务与容量；
- 纯 TIR 入口使用 TileSight 正式仓库自带的 H200 能力数据计算阶段耗时；普通用户不需要重新定标；
- 无法解释某个操作时会明确报告缺少什么，不会漏掉它或把它的耗时写成零；
- 输出可保存为 JSON、CSV 表格目录和单文件 HTML；三种形式来自同一份经过校验的报告。

TileSight 给出的是在这些依赖和硬件资源限制下“经过良好优化可以达到的时间”。它不是目标 kernel 的实际
CUPTI 测量值，也不能保证一个未优化的实现达到同样结果。

## TileOps 全仓覆盖情况

纯 TIR 入口已经在 TileLang `0.1.12`、TileOps `95ba6cae` 和 TileSight `48e4158` 上完成
全仓扫描。我们为每个有官方参数的 kernel 类选择一个代表测试，并在首次 kernel 调用前停止：

| 项目 | 数量 |
|---|---:|
| 在源码中发现的 kernel 类 | 226 |
| 有可用官方测试参数 | 191 |
| 能取得唯一 PrimFunc | 172 |
| 完成建树、工作量和访存处置 | 172 |
| 能完整得到官方 TileSight 时间 | 172 |
| TileOps 暂时没有暴露可分析入口 | 19 |
| 当前没有代表测试参数 | 35 |

172 个可取得 PrimFunc 的 kernel 全部通过同一条 SourceDAG 路径得到有限正时间；19 个问题属于
TileOps 没有在调用前暴露唯一 PrimFunc，并未通过 CUDA 产物反取。扫描不执行目标 kernel，不读取
CUDA/PTX/cubin/SASS，也不使用本项目旧定标包。详见[支持状态](docs/support-status-cn.md)。

## 安装

要求 Python 3.10 或更高版本。纯 TIR 入口只要求当前 Python 环境能够导入 TileLang，并能读取
TileSight 的固定源码 checkout；不要求 CUDA 编译工具或本机 GPU。只有继续使用旧完整物理路径时，
才需要 CUDA 工具链。

```bash
# TileLang；当前验证版本为 0.1.12
python -m pip install tilelang

# TileSight；纯 TIR 入口当前固定并验证下面这个提交
git clone https://github.com/tile-ai/TileSight.git
git -C TileSight checkout 48e4158459bee5df830ae4ab7dda541edaa3dc4d
python -m pip install -e ./TileSight

# 本项目
git clone https://github.com/superAngGao/tilesight-for-tilelang.git
cd tilesight-for-tilelang
python -m pip install -e .
tilesight-tilelang-source --help
```

为兼容旧实验，wheel 目前仍带有本项目早期的 H200 定标文件；`tilesight-tilelang-source` 不读取这些
文件。它的 phase 时间只来自上面固定版本的 TileSight。

## 旧兼容入口

下面的 `tilesight-tilelang`、`profile()`、CSV 和 HTML 接口属于原来的物理编译与本项目定标路径，
不定义当前纯 TIR 功能是否正确，并计划在后续单独清理。新用户请使用本文开头的
`tilesight-tilelang-source` 或 `profile_source_file()`。

### 旧命令行示例

仓库内置了一个可直接分析的 Hopper GEMM：

```bash
tilesight-tilelang profile examples/kernels/gemm.py:build_kernel \
  --gpu h200 \
  --factory-args @examples/configs/gemm-h200-shape.json \
  --specialization @examples/configs/gemm-h200-schedule.json \
  --device 0
```

- `examples/kernels/gemm.py:build_kernel` 表示文件路径和构造 kernel 的 Python 函数；
- `--factory-args` 是传给 `build_kernel(...)` 的参数；
- `--specialization` 是传给 `kernel.get_tir(...)` 的编译参数；
- 一个文件中有多个 PrimFunc 时，用 `--prim-func NAME` 明确选择；
- `--ir-only` 只读取和分析 TIR，不做后续 CUDA 编译，因此不会给出最终 GPU 时间；
- `--calibration auto|none|PACK_ID` 选择定标数据。普通用户使用默认的 `auto` 即可。

保存完整 JSON：

```bash
tilesight-tilelang profile examples/kernels/gemm.py:build_kernel \
  --gpu h200 \
  --factory-args @examples/configs/gemm-h200-shape.json \
  --specialization @examples/configs/gemm-h200-schedule.json \
  --device 0 \
  --format json \
  --output-file report.json
```

同时生成适合表格软件打开的 CSV 目录和可离线阅读的 HTML：

```bash
tilesight-tilelang profile examples/kernels/gemm.py:build_kernel \
  --gpu h200 \
  --factory-args @examples/configs/gemm-h200-shape.json \
  --specialization @examples/configs/gemm-h200-schedule.json \
  --device 0 \
  --output-file report.json \
  --report-tables report-tables \
  --report-html report.html
```

CSV 目录包含 request、阶段、阶段耗时、资源、依赖、周期、完整 kernel、缓存和诊断等表。HTML 不依赖
网络资源，可以直接发送或归档。默认不会覆盖已有报告；确实需要替换时增加 `--overwrite-report`。

### 旧 Python 示例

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

print(report.overall_status)
render_report_tables(report, "report-tables")
render_report_html(report, "report.html")
for result in report.numeric_results:
    if result.native is not None:
        print(result.request_id, result.native.total_s)
    for periodic in result.periodic:
        print(result.request_id, periodic.region_id, periodic.selected_ii_s)
```

如果调用方已经持有 TileLang kernel 或 PrimFunc，也可以使用 `profile_tilelang_kernel(...)` 或
`profile_primfunc(...)`。完整参数和返回字段见[用户指南](docs/cli-user-guide-cn.md)。

### 旧报告字段

`report.overall_status` 有三种值：

- `complete`：该请求所需的信息齐全，并得到数值；
- `partial`：仍会返回已经取得的信息，但至少有一个数值无法计算；
- `failed`：在取得或解析目标程序前就失败。

重点字段：

| 字段 | 内容 |
|---|---|
| `stages` | 每一步是否成功，以及失败发生在哪里 |
| `semantic_plan` | 从 TIR 读出的程序树、操作、依赖和执行区域 |
| `readiness` | 每个数值请求还缺少什么信息 |
| `numeric_results` | TileSight 算出的循环单轮时间或完整模型时间 |
| `model_performance` | 实际请求图、逐阶段耗时、资源服务、完整网格执行、缓存依据和六类问题诊断 |
| `calibration` | 使用了哪套 GPU 小工作负载测量数据 |
| `analysis_provenance` | 本项目、上游软件、设备和输入的版本信息 |

## 纯 TIR 路径的已知限制

- 当前只接入 TileSight 正式仓库提供的 H200 能力数据；
- 一次只分析一个明确选中的 kernel，不自动合并一个算子启动的多个 kernel；
- 一个 PrimFunc 中出现多个独立 GPU 执行入口时，当前会明确报告不支持；
- 对能够完整投影访问与循环关系的 H200 kernel，报告 L1.5/L2/显存命中和流量，并把结果用于相应阶段的时间计算；paged、ragged 或证据不足的访问会明确回退；
- 目前不预测 shared-memory bank conflict、访存冲突或低质量实现额外造成的损失；
- 目前不自动运行 NCU/CUPTI，也不从 SASS 反推实际阶段顺序；
- TileLang 的 TIR 结构或 TileLang 操作发生变化时，尚未识别的事实会明确报告，不会静默计为零。

## 开发与测试

```bash
python -m pip install -e .

# 当前 source-only 正式本地合同
python -m pytest -q \
  tests/test_source_binding_work.py \
  tests/test_tilesight_h200_capability_contract.py \
  tests/test_tileops_source_only_coverage_evidence.py
```

当前 source-only 发布检查包括：本地建图与证据合同、191 个 TileOps 代表入口的全仓扫描、官方
TileSight H200 合同，以及从 wheel 隔离安装后运行大尺寸 GEMM、MHA、GQA 和六类 TileOps 代表
kernel。较早的编译产物、项目自建定标和缓存实验仍保留历史测试；它们不再定义这条入口是否正确，
也不会为了让旧快照继续通过而改写历史证据。因此，不带测试范围的 `pytest -q` 属于历史全套审计，
不是当前 source-only 发布 gate。缺少 TileLang 或 TileSight 的环境会明确跳过相应测试。

## 文档

- [文档导航](docs/README.md)
- [命令行与 Python 用户指南](docs/cli-user-guide-cn.md)
- [程序怎样从 TIR 走到 TileSight](docs/architecture-workflow-cn.md)
- [当前支持范围](docs/support-status-cn.md)
- [H200 小工作负载测量与定标](docs/calibration-guide-cn.md)
- [TileOps 全仓缓存分析收口报告](docs/tileops-cache-stage5-final-closure-report-cn.md)
- [下一步工作](docs/roadmap-cn.md)
- [H200 实验记录](docs/validation/README.md)

旧计划和研究记录位于[历史归档](docs/archive/README.md)，不再定义当前程序行为。

## 上游资料

- [TileSight 论文](https://arxiv.org/abs/2607.22432)
- [TileSight 官方仓库](https://github.com/tile-ai/TileSight)
- [TileLang 文档](https://www.tilelang.com/)
- [TileLang 编程指南](https://www.tilelang.com/programming_guides/overview.html)
