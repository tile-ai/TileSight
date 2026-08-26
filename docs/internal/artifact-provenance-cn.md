# Tracked artifact provenance 与保留策略

本表只覆盖 `git ls-files artifacts` 返回的最小 JSON 证据。ignored 工作区中的 `.nsys-rep`、SQLite、
generated CUDA、cubin/SASS、compiler log 和中间 sweep 不属于发布内容。artifact 只有满足以下至少一项
才应进入 Git：被自动化 gate 消费、是 calibration 的可复核来源、或冻结了不可由当前代码重建的阶段
结论。

状态含义：

- **gate**：测试或当前 release audit 直接消费；
- **calibration evidence**：生成/解释 calibration pack 的锁频测量摘要；
- **historical snapshot**：只解释阶段结论，不应作为当前接口输入；
- **candidate archive**：没有当前自动 consumer，下一轮确认外部备份后可移出 Git。

## Phase 6 current baseline

| Artifact | Producer | Consumer | 状态 |
|---|---|---|---|
| `phase6-vertical-summary-v1.json` | Phase 6 三类 CLI vertical commands、118 test suite 与 clean-wheel gate 的人工最小汇总 | [`phase6-implementation-audit-cn.md`](../archive/audits/phase6-implementation-audit-cn.md) | gate |

该 summary 没有保存 generated CUDA 或完整 report，避免提交绝对路径和外部编译日志。后续若字段继续增加，
应增加一个只读取完整 report、输出 whitelist summary 的 producer，而不是手工复制任意 report subtree。

## Phase 5 component/backend gates

| Artifact | Producer | Consumer | 状态 |
|---|---|---|---|
| `phase5-public-gemm-component-v1.json` | `experiments/run_public_gemm_component_sweep.py` | `tests/test_phase5_gemm_e2e_artifact.py` | gate |
| `phase5-attention-generic-dag-v1.json` | `examples/profile_attention_dual_wg_adapter_dag.py` | `tests/test_phase5_attention_dag_artifact.py` | gate |

两者冻结 generic component/backend 数值合同。整理仓库时不得用较新的 whole-report 覆盖，除非同步更新
测试、Phase 5 audit 和变更理由。

## Adapter v1 vertical snapshots

| Artifact | 原始 producer | Consumer | 状态 |
|---|---|---|---|
| `adapter-v1-gemm-outcome-remote.json` | `examples/profile_official_gemm_new_api.py` | Phase 4 交付摘要（Git 历史） | historical snapshot |
| `adapter-v1-elementwise-outcome-remote.json` | `experiments/analyze_tilelang_elementwise_reduce_plan.py` | 同上 | historical snapshot |
| `adapter-v1-softcap-outcome-remote.json` | `experiments/analyze_tilelang_softcap_attention_plan.py` | 同上 | historical snapshot |

这些文件属于 Phase 4 交付证据，字段早于当前 `AdapterProfileReport` schema。它们不能作为 Phase 6 CLI
golden report，也不应迁入 calibration pack。

## H200 GEMM workload-DAG evidence

目录：`artifacts/h200-gemm-goal-20260825/`。GPU 为锁频 H200；timing 来源为 CUPTI activity。

| Artifact | Producer chain | 状态 |
|---|---|---|
| `tma-stream-profile.json` | `run_tma_stream_sweep.sh` → `analyze_tma_stream_sweep.py` | calibration evidence |
| `wgmma-chain-profile.json` | `run_wgmma_chain_sweep.sh` → `analyze_wgmma_chain_sweep.py` | calibration evidence |
| `model_grid132_k1024.json`、`model_grid132_k2048.json`、`model_grid132_k4096.json`、`model_grid132_k8192.json` | `examples/profile_official_gemm_new_api.py`，绑定上述 profiles | validation evidence |
| `comparison-final.json` | `analyze_gemm_k_sweep.py`，比较 model reports 与 disjoint CUPTI sweep | gate evidence |
| `cache-control-comparison.json` | paired cold/hot CUPTI sweep → `analyze_gemm_cache_control.py` | diagnostic evidence |

原始 sweep、Nsight report 和 CUDA 产物被 `.gitignore` 排除；模型报告必须通过 profile 内的 key、GPU 和
shape 与测量 summary 对齐，不能仅靠文件名配对。

## H200 Attention primitive calibration evidence

目录：`artifacts/attention-primitive-calibration/`。GPU 为锁频 H200；timing 来源为 CUPTI activity。

| Artifact | Producer chain | Consumer / 状态 |
|---|---|---|
| `qk-ss-profile.json` | `tilelang_wgmma_chain_cupti.py`（SS mode）→ `analyze_wgmma_chain_sweep.py` | Attention explicit DAG / calibration evidence |
| `pv-rs-profile.json` | 同一 driver（RS mode）→ analyzer | Attention explicit DAG / calibration evidence |
| `softmax-chain-wgmma-layout-profile.json` | `run_online_softmax_chain_sweep.sh` → `analyze_online_softmax_chain_sweep.py` | tests + DAG / calibration evidence |
| `dual-wg-softmax-chain-profile.json` | `tilelang_dual_wg_softmax_chain_cupti.py` sweep → `analyze_dual_wg_softmax_chain_sweep.py` | tests + DAG / calibration evidence |
| `dual-wg-mainloop-dag.json` | `model_tileops_h200_prefill_dual_wg_dag.py` | tests + validation document / gate evidence |
| `end-to-end-comparison.json` | periodic DAG + `compose_tileops_prefill_dag_grid.py` + CUPTI size points | tests + validation document / gate evidence |
| `legacy-grid-breakdown.json` | 早期 grid composition 的冻结输入 | candidate archive；当前无自动 consumer |

QK/PV profile 复用同一个 WGMMA workload driver，但 operand mode、instruction shape 与 key 必须不同；不能
因为都属于“矩阵乘”合并成无 mode 的平均 cost。

## TileOps prefill snapshot

| Artifact | Producer | Consumer | 状态 |
|---|---|---|---|
| `tileops-h200-prefill/comparison.json` | `profile_tileops_h200_prefill_cupti.py`、TileSight sequence prediction 与后处理比较 | 当前无自动 consumer | candidate archive |

该文件是早期 prefill 路径诊断，不是当前 generic-DAG gate。确认原始 experiment 已外部归档后，可以在后续
cleanup commit 中移出 Git；本轮只标记，不删除。

## Retention rules

1. tracked artifact 必须是 JSON、尺寸可审阅，并且不包含 generated source、compiler log、绝对私有路径或
   runtime object；
2. calibration evidence 必须记录 GPU、clock、timing source、shape/key 和统计方法；
3. 一个数值基线只能有一个 current 文件；旧版本进入 historical snapshot，不得与 current 同名并列；
4. producer 改名或移动时必须同步更新本表和 consumer tests；
5. 删除 gate artifact 前先将 consumer 改为可重复生成，且在 183 锁频 H200 上通过；
6. `calibration_packs/` 的 manifest/payload 由 pack digest 管理，不通过本表替代其版本合同。
