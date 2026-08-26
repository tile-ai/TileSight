# Examples

本目录只保存用户可以直接交给公开 API 的示例，不包含 microbenchmark、手写 DAG 或上游 TileSight
合同复现器。

## Kernel factories

| Kernel | Factory arguments | TileLang specialization |
|---|---|---|
| [`kernels/gemm.py`](kernels/gemm.py) | `m`、`n`、`k` | `block_M`、`block_N`、`block_K`、`thread_num`、`num_stages`、`enable_rasteration` |
| [`kernels/elementwise_reduction.py`](kernels/elementwise_reduction.py) | `rows`、`columns`、`threads` | 无 |
| [`kernels/softcap_attention.py`](kernels/softcap_attention.py) | Attention shape、softcap 和 schedule 参数 | 无 |

所有文件都可以在没有 TileLang 的环境中安全 import；只有调用 `build_kernel(...)` 时才导入 TileLang。

## CLI

```bash
tilesight-tilelang profile examples/kernels/gemm.py:build_kernel \
  --gpu h200 \
  --device 0 \
  --factory-args @examples/configs/gemm-h200-shape.json \
  --specialization @examples/configs/gemm-h200-schedule.json
```

## Python

[`python_api.py`](python_api.py) 展示同一个请求如何调用 `profile(...)`。它需要可用的 TileLang、
TileSight 和 CUDA 环境。

测量、校准和合同复现入口位于 [`../experiments/`](../experiments/README.md)。
