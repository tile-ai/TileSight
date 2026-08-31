# Tracked artifact provenance 与保留策略

本表覆盖 `git ls-files artifacts` 返回的最小 JSON 证据。ignored 工作区中的 `.nsys-rep`、SQLite、
generated CUDA、cubin/SASS、compiler log 和中间 sweep 不属于发布内容。

tracked artifact 必须至少满足一项：被自动 gate 消费、是 calibration pack 的可复核来源，或支撑当前
validation 文档。旧 report schema、阶段交付摘要和没有当前结论消费者的快照不再保留在工作树；Git 历史
仍可恢复它们。

## 行为合同

| Artifact | Producer | Consumer | 状态 |
|---|---|---|---|
| `gemm-component-contract-v1.json` | `experiments/reproducers/run_public_gemm_component_sweep.py` | `tests/test_gemm_component_contract.py` | gate |
| `attention-dag-contract-v1.json` | `experiments/reproducers/profile_attention_dual_wg_adapter_dag.py` | `tests/test_attention_dag_contract.py` | gate |
| `vnext-real-kernel-regression-v1.json` | `experiments/reproducers/gate_vnext_phase3_schedule.py` 的 GEMM/Attention H200 fresh-compile gate | Stage B B6 实施报告与独立审计 | validation evidence |

名称描述被验证的行为，而不是产生它们的实施 Phase。更新 producer 时必须同步更新 consumer 和变更理由。

## H200 GEMM workload-DAG evidence

目录：`artifacts/h200-gemm-goal-20260825/`。GPU 为锁频 H200；timing 来源为 CUPTI activity。

| Artifact | Producer chain | 状态 |
|---|---|---|
| `tma-stream-profile.json` | `experiments/harnesses/run_tma_stream_sweep.sh` → `experiments/analyzers/analyze_tma_stream_sweep.py` | calibration evidence；v3 payload 来源 |
| `wgmma-chain-profile.json` | `experiments/harnesses/run_wgmma_chain_sweep.sh` → `experiments/analyzers/analyze_wgmma_chain_sweep.py` | calibration evidence；v3 payload 来源 |
| `model_grid132_k1024.json`、`model_grid132_k2048.json`、`model_grid132_k4096.json`、`model_grid132_k8192.json` | `experiments/reproducers/profile_official_gemm_new_api.py` | validation evidence |
| `comparison-final.json` | `experiments/analyzers/analyze_gemm_k_sweep.py` | gate evidence |
| `cache-control-comparison.json` | paired cold/hot CUPTI sweep → `experiments/analyzers/analyze_gemm_cache_control.py` | diagnostic evidence |

模型报告必须通过 profile 内的 key、GPU 和 shape 与测量 summary 对齐，不能仅靠文件名配对。

## H200 Attention primitive evidence

目录：`artifacts/attention-primitive-calibration/`。GPU 为锁频 H200；timing 来源为 CUPTI activity。

| Artifact | Producer chain | Consumer / 状态 |
|---|---|---|
| `qk-ss-profile.json` | WGMMA SS driver/sweep → WGMMA analyzer | tests、Attention DAG、v3 payload 来源 |
| `pv-rs-profile.json` | WGMMA RS driver/sweep → WGMMA analyzer | tests、Attention DAG、v3 payload 来源 |
| `softmax-chain-wgmma-layout-profile.json` | online-softmax harness → analyzer | tests、Attention DAG、v3 payload 来源 |
| `dual-wg-softmax-chain-profile.json` | dual-WG sweep → analyzer | tests、Attention DAG、v3 payload 来源 |
| `dual-wg-mainloop-dag.json` | `experiments/analyzers/model_tileops_h200_prefill_dual_wg_dag.py` | tests + validation document |
| `end-to-end-comparison.json` | periodic DAG + grid composition + CUPTI size points | tests + validation document |

QK/PV 使用同一 WGMMA component，但 operand mode 和 workload key 不同。softmax payload 已进入 v3 pack；
当前尚无通用 softmax workload component，因此 manifest 明确记录为未绑定，而不是伪装成 auto-match。

## TileOps prefill validation

| Artifact | Producer | Consumer | 状态 |
|---|---|---|---|
| `tileops-h200-prefill/comparison.json` | `experiments/drivers/tileops_h200_prefill_cupti.py` 与 sequence prediction | Attention validation 文档 | validation evidence |

## 已移除的历史快照

本轮从工作树删除了三个 adapter-v1 outcome、`legacy-grid-breakdown.json` 和
`phase6-vertical-summary-v1.json`。它们没有当前运行消费者，且分别属于旧 schema、退役 grid composition
或已归档审计；需要追溯时使用 Git 历史。

## Retention rules

1. tracked artifact 必须是尺寸可审阅的 JSON，不能包含 generated source、compiler log、私有绝对路径或
   runtime object；
2. calibration evidence 必须记录 GPU、clock、timing source、shape/key 和统计方法；
3. 一个数值合同只能有一个 current 文件，名称描述行为而不是开发 Phase；
4. producer 改名或移动时必须同步更新本表和 consumer tests；
5. 删除 gate artifact 前必须先删除或替换其自动 consumer；
6. `calibration_packs/` 的 manifest/payload 由 pack digest 管理，本表只记录其测量来源。
