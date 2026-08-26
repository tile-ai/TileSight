# 文档导航

本目录同时保留当前规范、数值验证、阶段审计和早期设计记录。它们的权威级别不同；如果文档之间出现
冲突，应按下面的顺序解释，而不是从文件修改时间猜测。

## 当前事实来源

1. [`cli-user-guide-cn.md`](cli-user-guide-cn.md)：当前用户入口、参数、退出码、错误与版本合同；
2. [`architecture-workflow-cn.md`](architecture-workflow-cn.md)：当前组件职责、事实流、TileLang/TileSight
   边界；
3. [`graph-first-adapter-design-cn.md`](graph-first-adapter-design-cn.md)：Kernel Plan、primitive graph 与
   backend bridge 的实施合同；
4. [`phase6-implementation-audit-cn.md`](phase6-implementation-audit-cn.md)：当前完整实现状态和 118 项
   gate；
5. [`pre-phase7-repository-cleanup-plan-cn.md`](pre-phase7-repository-cleanup-plan-cn.md)：Phase 7 前的
   repository 整理边界。

代码、测试和版本化 JSON schema 仍然优先于叙述性文档。Phase audit 只冻结当时状态，不自动成为未来
接口规范。

## 用户与架构

| 文档 | 身份 | 用途 |
|---|---|---|
| [`cli-user-guide-cn.md`](cli-user-guide-cn.md) | current | CLI/Python API 使用、迁移、排障 |
| [`architecture-workflow-cn.md`](architecture-workflow-cn.md) | current | 工作流程、组件职责与接口边界 |
| [`graph-first-adapter-design-cn.md`](graph-first-adapter-design-cn.md) | current contract | graph-first adapter v1 设计约束 |
| [`tilesight-new-api-input-audit-cn.md`](tilesight-new-api-input-audit-cn.md) | reference | TileSight new API 的实际输入与能力边界 |
| [`user-entry-compilation-calibration-plan-cn.md`](user-entry-compilation-calibration-plan-cn.md) | implemented plan | 文件入口、编译与 calibration registry 设计来源 |

## 数值与物理验证

| 文档 | 当前用途 |
|---|---|
| [`h200-gemm-workload-dag-validation-cn.md`](h200-gemm-workload-dag-validation-cn.md) | 锁频 H200 GEMM workload-DAG 与 CUPTI 验证 |
| [`h200-attention-dual-wg-validation-cn.md`](h200-attention-dual-wg-validation-cn.md) | Attention 双 consumer-WG 显式 DAG 验证 |
| [`cutlass-tilelang-gemm-control-cn.md`](cutlass-tilelang-gemm-control-cn.md) | CUTLASS/TileLang GEMM 对照实验 |
| [`tilesight-gemm-inference-gap-cn.md`](tilesight-gemm-inference-gap-cn.md) | legacy TileSight GEMM 输入不足的根因记录 |
| [`dag-microbenchmark-plan-cn.md`](dag-microbenchmark-plan-cn.md) | primitive microbenchmark 的测量原则与扩充计划 |

验证文档中的数值只适用于其中声明的 GPU、频率、kernel、shape 和 calibration provenance。它们不能
替代当前公共接口合同。

## 实施与审计快照

| 阶段 | 文档 | 身份 |
|---|---|---|
| adapter v1 | [`adapter-v1-delivery-status-cn.md`](adapter-v1-delivery-status-cn.md) | Phase 4 交付快照 |
| Phase 0–4 | [`phase0-4-implementation-audit-cn.md`](phase0-4-implementation-audit-cn.md) | 实现审计 |
| Phase 5 | [`phase5-implementation-audit-cn.md`](phase5-implementation-audit-cn.md) | component/cost 实现审计 |
| Phase 6 | [`phase6-cli-and-vertical-regression-design-cn.md`](phase6-cli-and-vertical-regression-design-cn.md) | 已实施设计 |
| Phase 6 | [`phase6-design-audit-response-cn.md`](phase6-design-audit-response-cn.md) | 设计审计回应 |
| Phase 6 | [`phase6-implementation-audit-cn.md`](phase6-implementation-audit-cn.md) | 当前实现与复验入口 |

## 历史设计记录

- [`adapter-design-cn.md`](adapter-design-cn.md)：最早的 IR/KernelPlan adapter 设计与讨论结论；
- [`user-entry-phase0-checklist-cn.md`](user-entry-phase0-checklist-cn.md)：用户入口实施前 checklist；
- [`cleanup-ledger-cn.md`](cleanup-ledger-cn.md)：历次验证中累计的问题记录。

这些文档用于解释为什么形成当前设计，不能据此恢复已废弃的 whole-kernel classifier、旧 cost 路径或
message-based error classification。

## 实验与产物

- 实验职责和运行条件见 [`../experiments/README.md`](../experiments/README.md)；
- 已提交 artifact 的 producer、consumer 与保留策略见
  [`artifact-provenance-cn.md`](artifact-provenance-cn.md)；
- `calibration_packs/` 是可分发的产品输入，不属于临时 experiment artifacts。
