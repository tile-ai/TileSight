# 四个代表性示例

默认报告入口是 Perfetto。`model/` 下提供 `*.trace.json`、`analysis.json`、`model.json`、CSV 和轻量 `report.html`。runtime 模式提供 NCU 指标/诊断 trace；联合模式在 `joint-report/joint-model/` 中提供回灌后重新预测的流水，另保留纯模型 `model-report/`。联合流水不是实测阶段时间线。

工具链接：[Perfetto](https://ui.perfetto.dev)。没有阶段起点的有限结构仍导出成本表和诊断，明确标成 `metadata_only`，不伪造流水。接口与诊断策略见[报告说明](../docs/reporting.md)。

只展示四个kernel：显式warp-specialized GEMM、GQADenseWsKernel、Sum、GELU。源码自包含，不需要安装TileOps；需要TileLang/TVM和正式TileSight依赖。仅分析Python/TIR，不调用CUDA编译器或实测工具。

| 示例 | 输入与配置 | 实现特征 |
|---|---|---|
| [GEMM](kernels/gemm.py) | M=N=K=8192，FP16，A[M,K]、B[N,K]；tile 128×128×64，3级缓冲 | 256线程：一个producer WG、一个consumer WG，显式TMA/WGMMA与barrier |
| [GQA](kernels/gqa.py) | B=1，Q头16、KV头4，序列长度8192，D=64，FP16；非causal、softcap=0 | GQADenseWsKernel原流水；384线程，一个producer warp、两个consumer WG |
| [Sum](kernels/sum.py) | 8192×8192，FP16，逐行归约；block_m=2、128线程 | shared-memory加载、FP32累加、FP16输出 |
| [GELU](kernels/gelu.py) | 8192×8192个元素展平，BF16；128线程，每线程16元素 | register-copy访存，沿用TileOps的erf多项式，不替换成tanh GELU |

GEMM是本轮测试的显式WS实现，不是先前由编译器自动生成WS的T.Pipelined示例。GQA序列长度在TIR内仍是符号，由factory参数绑定。其余形状、计算与同步均来自下面的源文件，而不是手写DAG。

## 运行

结果先打开 `report.html` 看六类问题总览，再用同目录的 Perfetto trace 看流水。模型、runtime、联合三种报告分别保留，缺少实测时明确显示未比较；诊断与流水引用同一组结果，不在报告阶段重新预测。

### 统一入口：模型、NCU 与联合报告

在完整仓库 checkout 中安装根包及 `runtime/` 包，并准备 TileLang、固定版本 TileSight；实测还需 H200、NCU 和性能计数器权限。四个示例共用已有形状配置，编译选项、目标符号和默认采集条件集中在 `runtime_config.json`，不需要用户手写 request、manifest 或 driver。

```bash
# 只跑纯模型，不查询或占用 GPU
python examples/run.py all --mode model --tilesight-source-root /path/to/TileSight --output-dir reports/model-new

# 一个示例的模型、NCU 独立报告和联合报告
python examples/run.py gemm --mode all --tilesight-source-root /path/to/TileSight --device-uuid GPU-REPLACE-ME --ncu /path/to/ncu --output-dir reports/gemm-new

# 四个示例依次运行三条报告路径
python examples/run.py all --mode all --tilesight-source-root /path/to/TileSight --device-uuid GPU-REPLACE-ME --ncu /path/to/ncu --output-dir reports/all-new
```

`--mode runtime` 只做源身份准备、NCU 采集及独立报告，不运行成本模型；`--mode joint` 采集并联合重算，结果中包含纯模型和联合预测。`--mode all` 另行输出纯模型 HTML/CSV。每次使用不存在的新输出目录；任一步失败就停止，保留已完成报告和日志。

可用 `--expected-sm-clock 1500 --expected-mem-clock 3201` 检查预期频率；工具不锁频、不调整权限，设备被占用或条件不符就停止。未指定频率只记录，不称锁频验证。默认 application replay、5 次预热、cache/clock control 均为 none。

每个示例目录内：

- `model/model.json`、`model/report.html`、`model/tables/`：纯模型（model/all 模式）。
- `runtime/case-00/capture/`：NCU 原始报告、CSV、观测和采集条件。
- `runtime/case-00/runtime-report/report.html`：独立实测报告。
- `runtime/case-00/joint.json`、`runtime/case-00/joint-report/report.html`：联合结果（joint/all 模式）。

顶层 `run.json` 记录源码和配置摘要，`results.json` 保存各步命令、退出状态和失败信息。`finished` 仅表示流程结束；还需查看观测完整性、反馈采用/拒绝项及预测差异，不能等同于精度达标。

`run.py` 只做示例绑定与编排，复用 `tools/capture/validate_ncu_joint.py`、`tools/run_ncu_source_case.py` 及正式 runtime 包，不复制模型或采集实现。因此运行需要完整 checkout，不支持只复制 `examples/` 后独立执行。

采集驱动按实际 PrimFunc 分配所有显式 buffer（包含输出），默认零输入；GQA 的符号尺寸按同一配置中的序列长度绑定。编译采用本表明确保存的原示例 pass_configs/compile_flags，输出 buffer 显式传入。NCU 捕获目标符号并核对源身份、实参和编译选项；配置变更或编译器符号变化应更新并验证绑定，不能静默选择另一 kernel。当前演示不做数值正确性测试，也不采 CUPTI，不能将零输入采集直接与其他随机输入实验混为同一条件。

### 原有模型入口

从仓库根目录执行，先设置固定TileSight源码路径：

```bash
export TILESIGHT_SOURCE_ROOT=/absolute/path/to/TileSight
python examples/python_api.py gemm --output-dir reports/gemm
python examples/python_api.py gqa --output-dir reports/gqa
python examples/python_api.py sum --output-dir reports/sum
python examples/python_api.py gelu --output-dir reports/gelu
```

PowerShell设置环境变量使用 `$env:TILESIGHT_SOURCE_ROOT='C:/path/to/TileSight'`。每次选择新的输出目录；每个目录保存模型JSON、HTML和CSV表格。时间是模型预测，不是CUPTI实测。

也可以直接使用正式CLI，例如：

```bash
tilesight-tilelang-source examples/kernels/gemm.py:build_kernel \
  --target sm_90a \
  --factory-args "@examples/configs/gemm-h200-8192-shape.json" \
  --specialization "@examples/configs/gemm-h200-8192-schedule.json" \
  --output gemm.json --report-html gemm.html --report-tables gemm-tables

tilesight-tilelang-source examples/kernels/gqa.py:build_kernel \
  --target sm_90a \
  --factory-args "@examples/configs/gqa-h200-8192.json" \
  --output gqa.json --report-html gqa.html --report-tables gqa-tables
```

Sum和GELU分别使用 `kernels/sum.py`、`kernels/gelu.py` 和 `configs/sum-h200-8192.json`、`configs/gelu-h200-8192.json`，不需要specialization参数。GEMM需要两个参数文件，另外三个只需要一个。

## 源码来源与保留内容

四个kernel改编自TileOps，保留[MIT许可](LICENSE.TileOps)。GEMM源于提交 `95ba6cae78856ec2f610535fde3d44df198d39e8` 的 `tileops/kernels/gemm.py::_gemm_kernel`，仅去除关闭状态的trace包装与TileOps运行时依赖。GQA、Sum、GELU源于 `7435f7411ec797075a9f08c3b6d08f41feb01071`：

- `attention/gqa_dense.py::_gqa_dense_ws_kernel`：保留完整双consumer流水，替换外部常量与构造入口。
- `reduction/reduce.py::ReduceKernel._simple_reduce_kernel`：仅保留sum分支，列对齐256元素。
- `elementwise/_builders.py::_make_unary_regcopy`、`activations.py::GeluFwdKernel.op_func`、`_erf.py`：保留原表达式和按输出类型选择的精度策略；默认配置与之前BF16测例一致。

旧的普通GEMM、softcap Attention和混合elementwise/reduction示例及配置已移入 `tests/fixtures/source_examples/`，仅供历史回归。调用旧测量/复现工具时，`--examples` 应指向 `tests/fixtures/source_examples/kernels`；不要拿新WS GEMM冒充旧测例。历史文档中的旧examples路径描述的是当时的目录，不代表当前示例。
