# Experiment inventory

`experiments/` 只保存测量、拟合、对照与合同复现入口；生产分析逻辑必须位于
`src/tilesight_for_tilelang/`，用户可直接传给 CLI 的最小 kernel 位于 `examples/`。实验结果不能因为
文件名看起来“正式”就自动成为 calibration 或当前基线，只有进入版本化 calibration pack 或
[`../docs/internal/artifact-provenance-cn.md`](../docs/internal/artifact-provenance-cn.md) 的 tracked evidence 才具有相应身份。

## 运行约定

- GPU latency 只采用 CUPTI activity timestamp；`cudaProfilerStart/Stop` 只划定 capture range；
- H200 calibration 必须记录 GPU、SM/memory clock、TileLang/TileSight revision 与输入 shape；
- shell harness 负责 Nsight Systems 调用和 sweep 参数，Python driver 是 workload 事实来源；
- `analyze_*` 脚本只消费测量结果或生成结构报告时可以 CPU-only；若它会编译 TileLang，则仍需要相应
  TileLang/GPU 环境；
- 默认把原始 `.nsys-rep`、SQLite、generated CUDA、cubin/SASS 和 compiler log 留在 ignored 工作区，
  只提交最小 summary/profile。

## GPU measurement drivers

| Driver | 测量对象 | 推荐 harness / consumer |
|---|---|---|
| `tilelang_gemm_wave_cupti.py` | TileLang GEMM grid/K、cold/disjoint workload | `run_tilelang_gemm_k_sweep.sh` |
| `tilelang_tma_stream_cupti.py` | 无 tensor-core 的 TMA streaming workload | `run_tma_stream_sweep.sh` |
| `tilelang_wgmma_chain_cupti.py` | dependent WGMMA macro-iteration | `run_wgmma_chain_sweep.sh` |
| `tilelang_online_softmax_chain_cupti.py` | 单 consumer-WG online-softmax dependency chain | `run_online_softmax_chain_sweep.sh` |
| `tilelang_dual_wg_softmax_chain_cupti.py` | 双 consumer-WG softmax advance | 外部 nsys sweep，随后运行 `analyze_dual_wg_softmax_chain_sweep.py` |
| `profile_tileops_h200_prefill_cupti.py` | TileOps H200 prefill fast path | 外部 nsys，供 Attention validation 使用 |
| `analyze_tilelang_softcap_attention_plan.py` | 早期 softcap specimen 的编译、graph 审计及 capture 入口 | `run_softcap_attention_cupti_sweep.sh`；当前公共 specimen 已在 `examples/` |
| `torch_gemm_cupti_control.py` | PyTorch/CUTLASS-family GEMM workload control | `run_gemm_workload_calibration.sh` |
| `cutlass_hopper_gemm_control.cu` | CUTLASS Hopper GEMM 实现对照 | 独立 CUDA/CUTLASS build；不是 adapter source |

这些文件可能分配 GPU、编译 kernel 或启动 profiler，不应被测试通过 import 执行。

## CUPTI/Nsight sweep harnesses

| Harness | Python workload | 主要输出 |
|---|---|---|
| `run_tilelang_gemm_k_sweep.sh` | `tilelang_gemm_wave_cupti.py` | GEMM CUPTI CSV/metadata sweep |
| `run_tma_stream_sweep.sh` | `tilelang_tma_stream_cupti.py` | TMA stream sweep |
| `run_wgmma_chain_sweep.sh` | `tilelang_wgmma_chain_cupti.py` | WGMMA chain sweep |
| `run_online_softmax_chain_sweep.sh` | `tilelang_online_softmax_chain_cupti.py` | online-softmax chain sweep |
| `run_softcap_attention_cupti_sweep.sh` | `analyze_tilelang_softcap_attention_plan.py` | softcap Attention size sweep |
| `run_gemm_workload_calibration.sh` | 默认 `torch_gemm_cupti_control.py` | workload-level GEMM control |

shell 文件只编码 profiler/sweep orchestration；新增 workload 事实必须进入对应 Python driver，避免两处实现
漂移。

## Offline fitting and model comparison

| Script | 输入 → 输出 | GPU |
|---|---|---|
| `analyze_gemm_k_sweep.py` | GEMM CUPTI K-sweep + model reports → affine comparison | 不需要 |
| `analyze_gemm_cache_control.py` | paired cold/hot sweeps → memory-gap comparison | 不需要 |
| `analyze_tma_stream_sweep.py` | Nsight CSV/metadata → TMA workload profile | 不需要 |
| `analyze_wgmma_chain_sweep.py` | CUPTI macro-iteration sweep → WGMMA dependent profile | 不需要 |
| `analyze_online_softmax_chain_sweep.py` | single-WG sweep → softmax chain profile | 不需要 |
| `analyze_dual_wg_softmax_chain_sweep.py` | dual-WG sweep → aggregate softmax service | 不需要 |
| `model_tileops_h200_prefill_dual_wg_dag.py` | calibrated QK/PV/softmax profiles → explicit TileSight DAG | 不需要 GPU；需要 TileSight checkout |
| `compose_tileops_prefill_dag_grid.py` | periodic DAG + persistent-grid facts → latency envelope | 不需要 |
| `predict_tilesight_fa3_sequence_sweep.py` | TileSight FA3 composer → sequence sweep | 不需要 GPU；需要 TileSight checkout |
| `compare_fa3_generic_dag.py` | generic DAG、audited periodic cost 与旧专用结果的 scope 对照 | 不需要 GPU；仅研究记录 |

## Adapter and upstream contract reproducers

| Script | 身份 |
|---|---|
| `run_public_adapter_outcome_contract.py` | CPU-only structured outcome contract |
| `run_public_gemm_component_sweep.py` | 公共 file/function API 的锁频 H200 GEMM component gate |
| `audit_phase5_gemm_facts.py` | 打印 Phase 5 component 实际消费的 compiled facts |
| `analyze_tilelang_elementwise_reduce_plan.py` | 真实 TileLang elementwise/reduction graph 审计 |
| `inspect_tilelang_elementwise_reduce_ir.py` | 最小 semantic TIR inspection；不产出权威 timing |
| `run_tilesight_new_api_dag_contract.py` | 上游 generic DAG 与 4/7 order contract，CPU-only |
| `run_tilesight_new_api_gemm.py` | 手写 TileSight `GemmOpSpec/KernelIR`，隔离 adapter 之前的 API contract |
| `run_tilesight_new_api_wave_scan.py` | 直接绑定 general-GEMM oracle 的 native grid scan |
| `verify_installed_calibration_pack.py` | 在源码目录之外验证 wheel 的 `sys.prefix/share` pack discovery |

这些入口是显式 reproducers，不得被文件名/family 自动 router 调用。当前用户路径仍是
`tilesight-tilelang profile FILE:FUNCTION ...` 或 Python `profile(...)`。

## Archive

`archive/` 中四个脚本只解释早期决策，不生成当前权威结果：

- `audit_table4_fa3.py`：论文 Table 4 参数恢复实验；
- `compare_fa3_style_gemm.py`：retired action-DAG GEMM；
- `compare_tilesight_gemm_apis.py`：旧 GEMM API 对比；
- `counterfactual_gemm_model.py`：physical efficiency 反事实实验。

除非审计历史结论，不应从 `archive/` 复制模型公式、cost 或接口回生产代码。

## 新增实验 checklist

新增文件前需要回答：

1. 它是 workload driver、profiler harness、offline analyzer 还是 contract reproducer？
2. 是否已有文件能通过参数表达同一实验？
3. 输出是临时 raw artifact、tracked evidence 还是 calibration-pack payload？
4. producer command、环境和 consumer 将记录在哪里？
5. import 是否有副作用？GPU driver 必须由显式 `main`/CLI 执行。
