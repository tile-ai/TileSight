# Experiment inventory

`experiments/` 只保存测量、拟合、对照和合同复现入口。生产逻辑必须位于
`src/tilesight_for_tilelang/`，用户可直接传给 CLI 的 kernel 位于 [`examples/`](../examples/README.md)。

实验输出只有进入版本化 calibration pack，或被
[artifact provenance](../docs/internal/artifact-provenance-cn.md) 登记后，才成为发布数据或验证基线。

## 目录边界

| 目录 | 职责 | 是否需要 GPU |
|---|---|---|
| [`drivers/`](drivers/) | 定义被测 workload、编译 kernel、划定 CUPTI capture range | 通常需要 |
| [`harnesses/`](harnesses/) | 锁频检查、Nsight Systems 调用和参数 sweep | 需要 |
| [`analyzers/`](analyzers/) | 消费测量结果、拟合 calibration、构造离线模型对照 | 通常不需要 |
| [`reproducers/`](reproducers/) | 复现 adapter/TileSight 合同、手写 graph 和审计事实 | 依入口而定 |
| [`archive/`](archive/) | 仅用于解释早期决策的退役实验 | 不应作为当前输入 |

## 测量约定

- GPU latency 只采用 CUPTI activity timestamp；`cudaProfilerStart/Stop` 只划定 capture range。
- H200 calibration 必须记录 GPU、SM/memory clock、TileLang/TileSight revision 和输入 shape。
- harness 负责 profiler 与 sweep orchestration；workload 事实只定义在 Python driver 中。
- 原始 `.nsys-rep`、SQLite、generated CUDA、cubin/SASS 和 compiler log 留在 ignored 工作区。
- analyzer 只提交最小 summary/profile，不复制完整 profiler 输出。

## Drivers 与 harnesses

| Driver | Harness / 用途 |
|---|---|
| `drivers/tilelang_gemm_wave_cupti.py` | `harnesses/run_tilelang_gemm_k_sweep.sh` |
| `drivers/tilelang_tma_stream_cupti.py` | `harnesses/run_tma_stream_sweep.sh` |
| `drivers/tilelang_wgmma_chain_cupti.py` | `harnesses/run_wgmma_chain_sweep.sh` |
| `drivers/tilelang_online_softmax_chain_cupti.py` | `harnesses/run_online_softmax_chain_sweep.sh` |
| `drivers/tilelang_dual_wg_softmax_chain_cupti.py` | 外部 nsys sweep；随后运行 dual-WG analyzer |
| `drivers/softcap_attention_cupti.py` | `harnesses/run_softcap_attention_cupti_sweep.sh` |
| `drivers/tileops_h200_prefill_cupti.py` | TileOps H200 prefill validation |
| `drivers/tileops_gemm_cupti.py` | TileOps `GemmFwdOp` single-kernel validation |
| `drivers/tileops_single_kernel_cupti.py` | TileOps elementwise/reduction first-batch validation |
| `drivers/tileops_second_batch_cupti.py` | `harnesses/run_tileops_second_batch_cupti.sh`；RMSNorm、Softmax、1×1 Conv、Dropout、FFT |
| `drivers/torch_gemm_cupti_control.py` | `harnesses/run_gemm_workload_calibration.sh` |
| `drivers/cutlass_hopper_gemm_control.cu` | 独立 CUDA/CUTLASS build 对照 |

## Offline analyzers

- `analyze_gemm_k_sweep.py`、`analyze_gemm_cache_control.py`
- `analyze_tma_stream_sweep.py`、`analyze_wgmma_chain_sweep.py`
- `analyze_online_softmax_chain_sweep.py`、`analyze_dual_wg_softmax_chain_sweep.py`
- `model_tileops_h200_prefill_dual_wg_dag.py`
- `compose_tileops_prefill_dag_grid.py`
- `predict_tilesight_fa3_sequence_sweep.py`
- `compare_fa3_generic_dag.py`

前六个拟合器只消费显式输入文件；TileSight 模型对照还需要可导入的上游 checkout。

## Contract reproducers

`reproducers/` 包含三类入口：

1. `profile_handwritten_*` 与 `profile_primitive_graph_conformance.py`：测试 graph、region、dependency
   和 backend lowering，不是用户 API 示例。
2. `run_tilesight_new_api_*`：直接调用上游 TileSight，隔离 adapter 之前的 API contract。
3. `run_public_*`、`audit_*`、`inspect_*`：复现公开 adapter 结果和被 component 消费的事实。

TileOps 接入扫描另由 `profile_tileops_gemm_entry.py`、`scan_tileops_single_kernel.py`、
`scan_tileops_second_batch.py` 和 `scan_tileops_h200_prefill.py` 保存真实 `Op -> Kernel -> builder`
选择、semantic coverage 与受控失败证据；对应未解决问题集中记录在
[`docs/operator-scan-issue-register-cn.md`](../docs/operator-scan-issue-register-cn.md)。

这些程序可能被 tests 作为 executable fixture 调用，但不会被用户入口自动路由。

## Archive

`archive/` 中的 Table 4、旧 GEMM API、retired action-DAG 和 physical-efficiency 反事实程序只解释
历史结论。不要从中复制 cost、模型公式或接口到生产代码。

## 新增实验 checklist

1. 它属于 driver、harness、analyzer 还是 reproducer？
2. 是否已有入口能通过参数表达同一实验？
3. 输出是临时 raw data、tracked evidence 还是 calibration payload？
4. producer、环境和 consumer 记录在哪里？
5. import 是否无副作用？GPU 工作必须由显式 `main` 执行。
