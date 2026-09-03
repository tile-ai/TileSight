# TileSight for TileLang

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
- 使用锁频 H200 上预先测好的小工作负载数据计算各阶段耗时；普通用户不需要重新定标；
- 无法解释某个操作时会明确报告缺少什么，不会漏掉它或把它的耗时写成零；
- 输出可保存为 JSON、CSV 表格目录和单文件 HTML；三种形式来自同一份经过校验的报告。

TileSight 给出的是在这些依赖和硬件资源限制下“经过良好优化可以达到的时间”。它不是目标 kernel 的实际
CUPTI 测量值，也不能保证一个未优化的实现达到同样结果。

## 当前覆盖情况

验证环境为 TileLang `0.1.12`、TileSight commit `c8be8db`、采样为 1500 MHz 的 H200。我们从 TileOps
仓库中为每个 kernel 类选择一个官方测试参数：

| 项目 | 数量 |
|---|---:|
| 在源码中发现的 kernel 类 | 226 |
| 有可用官方测试参数 | 191 |
| 能取得 TIR 并进入本项目分析 | 172 |
| 能完整得到 TileSight 时间 | 137 |
| latency 实际消费 cache/shared-memory 成本 | 136 |
| 能读出程序，但仍缺少分析所需信息 | 35 |
| TileOps 暂时没有暴露可分析入口 | 19 |

已经能进入分析的 172 个 kernel 中，没有一个因为缺少 H200 阶段耗时数据而停止。35 个未完整算出时间的
kernel，主要缺少可确定的访问次数、工作量、单一执行入口或部分操作含义。详见
[支持状态](docs/support-status-cn.md)。

## 安装

要求 Python 3.10 或更高版本。要得到完整的 H200 数值，当前 Python 环境还需要可以导入 TileLang 和
TileSight，并可以调用 CUDA 编译工具。

```bash
# TileLang；当前验证版本为 0.1.12
python -m pip install tilelang

# TileSight；当前验证的是下面这个提交
git clone https://github.com/tile-ai/TileSight.git
git -C TileSight checkout c8be8db3e0230cb739effeae01fc65a5fd981561
python -m pip install -e ./TileSight

# 本项目
git clone https://github.com/superAngGao/tilesight-for-tilelang.git
cd tilesight-for-tilelang
python -m pip install -e .
tilesight-tilelang --help
```

安装本项目时会一并安装已经准备好的 H200 定标数据，但不会复制 TileLang、TileSight 或 CUDA。

## 命令行示例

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

## Python 示例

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

## 如何理解结果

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

## 已知限制

- 当前有可靠定标数据的设备只有 H200 `sm_90a`、1500 MHz；
- 一次只分析一个明确选中的 kernel，不自动合并一个算子启动的多个 kernel；
- 一个 PrimFunc 中出现多个独立 GPU 执行入口时，当前会明确报告不支持；
- 对能够完整投影访问与循环关系的 H200 kernel，报告 L1.5/L2/显存命中和流量，并把结果用于相应阶段的时间计算；paged、ragged 或证据不足的访问会明确回退；
- 目前不预测 shared-memory bank conflict、访存冲突或低质量实现额外造成的损失；
- 目前不自动运行 NCU/CUPTI，也不从 SASS 反推实际阶段顺序；
- TileLang 的编译结果格式变化时，少数编译后信息可能暂时无法读取，但会留下明确错误。

## 开发与测试

```bash
python -m pip install -e .
python -m pytest -q
```

最近一次完整测试结果为 `697 passed, 78 skipped, 273 subtests`。缺少 TileLang、TileSight 或 GPU 的环境
会跳过相应的真实编译测试，不会伪装成通过。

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
