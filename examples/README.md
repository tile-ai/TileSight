# 四个代表性示例

只展示四个kernel：显式warp-specialized GEMM、GQADenseWsKernel、Sum、GELU。源码自包含，不需要安装TileOps；需要TileLang/TVM和正式TileSight依赖。仅分析Python/TIR，不调用CUDA编译器或实测工具。

| 示例 | 输入与配置 | 实现特征 |
|---|---|---|
| [GEMM](kernels/gemm.py) | M=N=K=8192，FP16，A[M,K]、B[N,K]；tile 128×128×64，3级缓冲 | 256线程：一个producer WG、一个consumer WG，显式TMA/WGMMA与barrier |
| [GQA](kernels/gqa.py) | B=1，Q头16、KV头4，序列长度8192，D=64，FP16；非causal、softcap=0 | GQADenseWsKernel原流水；384线程，一个producer warp、两个consumer WG |
| [Sum](kernels/sum.py) | 8192×8192，FP16，逐行归约；block_m=2、128线程 | shared-memory加载、FP32累加、FP16输出 |
| [GELU](kernels/gelu.py) | 8192×8192个元素展平，BF16；128线程，每线程16元素 | register-copy访存，沿用TileOps的erf多项式，不替换成tanh GELU |

GEMM是本轮测试的显式WS实现，不是先前由编译器自动生成WS的T.Pipelined示例。GQA序列长度在TIR内仍是符号，由factory参数绑定。其余形状、计算与同步均来自下面的源文件，而不是手写DAG。

## 运行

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
  --factory-args "@examples/configs/gemm-h200-8192-shape.json" \
  --specialization "@examples/configs/gemm-h200-8192-schedule.json" \
  --output gemm.json --report-html gemm.html --report-tables gemm-tables

tilesight-tilelang-source examples/kernels/gqa.py:build_kernel \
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
