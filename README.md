# TileSight for TileLang

`tilesight-for-tilelang` 是 TileLang 与 TileSight 之间的分析适配器。用户提供一个 TileLang kernel 的
Python 文件和 factory 函数；adapter 自动获得 semantic TIR、构建 primitive DAG、补充编译后的物理
执行事实，再调用 TileSight new API 分析软件流水和执行时间。

[TileLang](https://www.tilelang.com/) 是建立在 TVM 之上的 Pythonic tile-level DSL，用于编写 GEMM、
FlashAttention 等高性能 GPU/CPU kernel。本项目不解析 DSL 源码文本，而是从 TileLang 产生的结构化
TIR 开始分析。

[TileSight](https://arxiv.org/abs/2607.22432) 是 tile-centric analytical performance model：以 tile
为分析单元，描述 compute/memory resource、依赖与合法 overlap，并进一步建模 cache 和跨设备通信。
本项目当前接入的是其 single-GPU new API 的 primitive scheduling 与 latency modeling 路径。

```text
TileLang FILE:FUNCTION
  -> semantic TIR census and decoding
  -> KernelPlan and primitive graph
  -> generated-CUDA physical enrichment
  -> workload calibration / capacity cost binding
  -> TileSight PeriodicDAG / RegionIR
  -> structured AdapterProfileReport
```

## 为什么需要这个项目

TileLang 描述 kernel 的语义和调度，TileSight 消费 primitive cost、dependency、resource order 与执行
上下文。两者的数据形式和版本边界并不相同。本 adapter 在中间建立一层可审计事实：

- 不要求用户声明 kernel 是 GEMM、Attention 或 elementwise；
- 保留实际出现的 primitive、buffer dependency、pipeline 和 loop-carried state；
- 将 semantic TIR 中的逻辑事实与 lowering 后才出现的物理事实分开；
- 无法识别的操作以 `OpaqueOp` 和 diagnostic 保留，不会被静默忽略；
- 每个 cost 都记录 exact、mixed、capacity、synthetic 或 unresolved fidelity；
- TileLang、TileSight 和 calibration 可以独立升级，变化由各自的 extractor、component 或 backend
  boundary 吸收。

## 主要能力

- 从用户指定的 `FILE:FUNCTION` 加载 TileLang kernel，不扫描文件猜测入口；
- 解码 copy、fill、GEMM、reduction 以及 expression-tree elementwise 操作；
- 构建 RAW/WAR/WAW、barrier、pipeline buffer 和 loop-carried state 依赖；
- 从 generated CUDA 提取 physical block、warp specialization、非均匀寄存器分配和 occupancy 事实；
- 将 finite/periodic primitive graph lower 到 TileSight new API；
- 通过可扩展 workload component registry 绑定 calibration 或显式 capacity bound；
- 输出 model-best/model-worst order、witness、cost fidelity、diagnostic 和完整 provenance；
- 提供 Python API 与进程隔离的 CLI，二者使用同一条分析路径。

## 安装

### 环境要求

- Python 3.10 或更高版本；
- 可导入的 TileLang；
- 可导入的 TileSight new API；
- fresh compile 与 TileSight 静态估计需要匹配目标架构的 CUDA compiler，但不要求本机存在 GPU；
- 设备属性查询和 CUPTI 实测验证才需要目标 GPU。

本项目不 vendoring TileLang 或 TileSight，wheel 也不会安装 CUDA/GPU runtime。建议使用独立的 Python
或 Conda 环境。

当前可复现实验基线：

| 组件 | 已验证版本 |
|---|---|
| TileLang | `0.1.12` |
| TVM | `0.25.dev0` |
| TileSight | commit `48e4158459bee5df830ae4ab7dda541edaa3dc4d` |
| Adapter package | `0.2.0` |
| Public report schema | `0.3` |

### 1. 安装 TileLang

TileLang 官方提供 PyPI、nightly、源码和 Docker 安装方式；完整说明见
[TileLang Installation Guide](https://www.tilelang.com/get_started/Installation.html)。最简 PyPI 安装为：

```bash
python -m pip install tilelang
python -c "import tilelang; print(tilelang.__version__)"
```

本项目的当前回归基线是 TileLang `0.1.12`。使用更新版本时，semantic TIR 或 generated-CUDA pattern
可能变化；adapter 会通过 coverage/diagnostic 暴露未支持结构。

### 2. 准备 TileSight new API

```bash
git clone https://github.com/Hamerlate/TileSight.git
export PYTHONPATH=/path/to/TileSight:$PYTHONPATH
```

这里把 TileSight checkout 加入 `PYTHONPATH`，使其中的 `tilesight/tilesight_new_api` 可导入。若上游后续
提供正式 package，也可以改为在同一环境安装该 package。

### 3. 安装 adapter

```bash
git clone https://github.com/superAngGao/tilesight-for-tilelang.git
cd tilesight-for-tilelang
python -m pip install -e .
tilesight-tilelang --help
```

editable 安装适合开发。构建 wheel 时，版本化 H200 calibration packs 会随 adapter 安装到
`sys.prefix/share/tilesight-for-tilelang/calibration_packs`。

## 快速开始

仓库提供了一个可直接运行的 Hopper GEMM specimen：

```bash
tilesight-tilelang profile examples/kernels/gemm.py:build_kernel \
  --gpu h200 \
  --factory-args @examples/configs/gemm-h200-shape.json \
  --specialization @examples/configs/gemm-h200-schedule.json \
  --device 0
```

参数含义：

- `FILE:FUNCTION` 指向返回 TileLang kernel 的 Python factory；
- `--factory-args` 只传给 factory，例如 tensor shape；
- `--specialization` 只传给 `kernel.get_tir(...)`，例如 block shape、stage 和 thread 数；
- `--device` 是当前进程可见设备中的 ordinal；
- `--gpu` 选择编译 target、TileSight architecture profile 与默认 calibration pack。

如果 factory 返回的 IRModule 中有多个 PrimFunc，使用 `--prim-func NAME` 明确指定。系统不会按函数名
或 kernel family 自动挑选。

### 输出 JSON report

```bash
tilesight-tilelang profile kernels/my_kernel.py:build \
  --gpu h200 \
  --factory-args '{"m":128,"n":4096,"k":4096}' \
  --specialization @schedule.json \
  --device 0 \
  --format json \
  --output-file profile-report.json
```

`--format json` 的 stdout 只包含一个合法 `AdapterProfileReport`。用户 kernel、TileLang、TVM、CUDA 和
TileSight 的日志由短生命周期 worker 隔离，不会混入 JSON。

### Strict calibration 模式

默认 `capacity` 模式允许缺少 workload calibration 的 phase 使用资源容量上界，并在报告中明确标为
`capacity`。如果只接受完整 cost coverage：

```bash
tilesight-tilelang profile kernels/my_kernel.py:build \
  --gpu h200 \
  --fallback-policy strict
```

strict 模式遇到 unresolved cost 时返回 partial，不会填入伪 timing。

### 只分析 semantic IR

```bash
tilesight-tilelang profile kernels/my_kernel.py:build \
  --gpu h200 \
  --ir-only
```

`--ir-only` 跳过 CUDA 编译和设备查询，适合检查 semantic census 与 graph；它不能提供完整 physical facts
或最终 GPU latency。

## Python API

文件级 `profile(...)` 是推荐入口：

```python
from tilesight_for_tilelang import profile

report = profile(
    file="kernels/gemm.py",
    function="build_kernel",
    factory_args={"m": 128, "n": 4096, "k": 4096},
    specialization={
        "block_M": 128,
        "block_N": 128,
        "block_K": 32,
        "num_stages": 3,
        "thread_num": 128,
    },
    gpu="h200",
    device=0,
    cache_dir=".tilesight-cache",
)

print(report.overall_status)
if report.outcome is not None:
    for estimate in report.outcome.estimates:
        print(estimate.scope, estimate.order_policy, estimate.value_s)
```

库内已经持有 TileLang kernel 或 PrimFunc 时，也可以使用：

- `profile_tilelang_kernel(kernel, ...)`；
- `profile_primfunc(prim_func, ...)`。

包根目录只承诺 3 个调用入口，以及 `KernelEntry`、`AdapterProfileReport`、`ProfileOutcome` 和
`Diagnostic` 4 个接口类型。decoder、graph、calibration、cost component 和 backend 的扩展接口位于明确的
子模块中；低层 API 允许显式注入 graph options、cost oracle 和 backend，主要面向 adapter 开发与集成，
不建议普通用户用它们重新实现文件入口逻辑。

`0.2.x` 以前曾从包根目录导出的低层名字仍有兼容别名，但会产生 `DeprecationWarning`，并将在 `0.3.0`
移除。新代码应直接从对应子模块导入。完整边界见[架构与扩展指南](docs/architecture-workflow-cn.md)。

## 如何理解结果

`AdapterProfileReport` 的主要部分：

| 字段 | 含义 |
|---|---|
| `overall_status` | 请求整体为 `complete`、`partial` 或 `failed` |
| `stages` | entry、semantic、compile、physical、calibration、lowering、model 各阶段状态 |
| `census` | TIR 中发现、识别和保留为 opaque 的结构统计 |
| `plan` | semantic graph、schedule intent、physical facts 与稳定 `facts_digest` |
| `outcome.estimates` | kernel body/total 的 model-best、model-worst、fixed 或 realized estimate |
| `outcome.order_envelopes` | TileSight 搜索得到的 II、resource order 和 witness |
| `outcome.coverage.cost` | exact、mixed、capacity、synthetic、unresolved cost coverage |
| `diagnostics` | 带稳定 code 和 boundary 的结构化问题 |
| `analysis_provenance` | adapter、TileLang、TVM、CUDA、TileSight、GPU 和 artifact hash |

需要注意：

- `complete` 表示所请求阶段形成了合法结果，不表示所有 phase 都使用 exact calibration；
- `model_best` 是依赖和资源约束下的模型最优顺序，除非
  `physical_attainability_validated=true`，否则不代表已编译 kernel 一定采用该顺序；
- 同一 phase 在 full/tail context 使用不同 fidelity 时会计入 `mixed`，不会把 tail fallback 隐藏为
  exact；
- CLI 不输出 best/worst 中点，也不使用完整 kernel latency 反向拟合预测。

详细 schema、退出码和排障方式见 [CLI 使用指南](docs/cli-user-guide-cn.md)。

## 支持的 GPU profiles

| `--gpu` | 编译 target | 随包提供的 workload calibration |
|---|---|---|
| `h200` | `sm_90a` | 锁频 1500 MHz H200 v3 pack（GEMM + Attention evidence） |
| `h100_sxm` | `sm_90a` | 无默认 pack |
| `h100_pcie` | `sm_90a` | 无默认 pack |
| `a100` | `sm_80` | 无默认 pack |

GPU profile 存在不等于 workload calibration 已经完整。没有匹配 pack 时，capacity 模式会明确使用
fallback；strict 模式会返回缺失 coverage。

## 当前状态与限制

当前已经用 GEMM、elementwise/reduction 和带 softcap 的 Attention specimen 验证统一 graph 路径，但
仍有以下边界：

- 尚未完成 TileOps 全仓 census、decoder 和 cost coverage，不能声称支持所有 tile-op；
- physical extraction 是版本化 pattern extractor，新 TileLang lowering pattern 可能产生 partial
  diagnostic；
- dependency 目前主要按 buffer ID 保守分析，尚未完成全部 region-overlap 精化；
- reduction execution scope 仍需要更多 layout/lowering enrichment；
- Attention 自动路径尚未完整恢复双 consumer-WG 的 realized actor/order；
- 除 H200 外尚未随包提供 workload calibration；
- TileSight 输出主要是 model-feasible performance envelope，不保证低优化 kernel 的实测时间一定等于
  point estimate。

未知结构会保留在 report 中。遇到 partial 或 unsupported 时，应检查 coverage 和 diagnostic，而不是把
缺失节点当成零成本。

## 开发与测试

安装 editable package 后：

```bash
python -m unittest discover -s tests -q
```

未安装 adapter 时：

```bash
PYTHONPATH=src python -m unittest discover -s tests -q
```

没有 TileLang/TileSight/GPU 的环境会明确 skip 对应 vertical tests。正式 GPU 回归使用 CUPTI CUDA kernel
activity timestamp，不使用 CUDA event 作为性能 ground truth。

### 持续集成

GitHub Actions 保持两个发布阻断合同：

1. 构建 wheel 与 source distribution，通过 metadata 检查，并在 Python 3.10/3.12 的隔离安装中验证
   console script、稳定公共 API 和随包发布的 calibration pack；
2. 从同一个 wheel 调用公开 CLI，对固定 Hopper GEMM 执行无 adapter cache 的 TileLang `sm_90a` fresh
   compile、physical extraction、calibration binding 和 TileSight DAG modeling，最终验证正数 latency、完整
   order envelope 与 `cache_hit=false`。

第二项使用 pip 提供的 CUDA compiler，只编译 cubin、生成分析报告，不执行 kernel，因此不依赖
GitHub-hosted GPU。H200 CUPTI 测量仍是独立的锁频硬件验证，不由该 CI estimate 代替。TileLang、CUDA
compiler 和 TileSight source commit 均在 workflow/requirements 中固定版本。

仓库目录职责：

```text
src/                 adapter production code
tests/               unit, contract and vertical gates
examples/            import-safe kernel factories and one public Python example
experiments/         drivers, harnesses, analyzers, reproducers and archive
calibration_packs/   versioned distributable calibration data
artifacts/           minimal tracked validation evidence
docs/                current contracts, validation and historical audits
```

## 文档

- [完整文档导航与权威级别](docs/README.md)
- [CLI 使用、退出码与排障](docs/cli-user-guide-cn.md)
- [架构、组件职责与接口边界](docs/architecture-workflow-cn.md)
- [Microbenchmark 与 calibration pack 指南](docs/calibration-guide-cn.md)
- [H200 数值验证](docs/validation/README.md)
- [Experiment inventory](experiments/README.md)

## 上游资料

- [TileSight paper: *A First-Principles Tile-Centric Analytical GPU Performance Model from Cores to Clusters*](https://arxiv.org/abs/2607.22432)
- [TileSight source and new API examples](https://github.com/Hamerlate/TileSight/tree/main/tilesight/tilesight_new_api)
- [TileLang documentation](https://www.tilelang.com/)
- [TileLang Programming Guides](https://www.tilelang.com/programming_guides/overview.html)
- [TileLang language API](https://www.tilelang.com/autoapi/tilelang/language/index.html)
