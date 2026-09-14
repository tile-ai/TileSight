# Runtime 跨进程源身份修正

第 2 步 GEMM 新 NCU 已采到 `_gemm_main_kernel`（2.40272 ms），联合匹配失败。两次独立 CPU prepare 复现：源文件、参数、规范化 IR、source index、执行配置相同，仅 TVM `prim_func_structural_hash` 及包含它的 stable_source_digest 改变。实测 receipt 中 hash 为 `90f2eb0604c3fbc3`，请求为 `0525c7b232c8de7c`；新两个进程分别为 `889554ec203751cd`、`de3dbadfdbcf6d3b`。不把本例 TVM 内部 hash 当跨进程稳定身份，亦不修改根模型的 hash 算法。

## 决定

- 新 source manifest v2 的跨进程身份包括 source_file_hash、factory_args_hash、specialization_hash、analyzed_ir_sha256。raw TVM hash 保留在 process_evidence，供审计，不参与跨进程比较。
- `source_identity.py` 集中校验版本、必需字段、stable_source_digest 和生成 canonical view。view 只排除 source_index 与 process_evidence；entry、输入/context、grid/block、官方版本、架构等字段仍需一致。
- 新 receipt v2 保存 driver 独立产生的完整 manifest、该完整 manifest 的摘要，以及 canonical view 的摘要。对 request、driver 和当前模型分别校验，driver 自己的摘要必须对应自己的内容，不能写入 request 的摘要冒充。
- v1 manifest/receipt 保持原严格规则。prepare 默认 v2；run_joint 根据观测的 manifest 版本重建对应版本，旧 GELU 仍按 v1 重放，不改旧原始文件。
- source_index 是进程内标识的展示表。联合报告用当前 joint 的索引关联当前 phase，并单独保存捕获索引及来源；绝不把两个进程的 ID 静默连起来。
- 只改 runtime 身份合同、driver、联合匹配/报告；不改语义、成本、调度或原始 NCU 值。

## 验收

三个进程 raw hash/index 不同但稳定事实一致时通过；源/参数/IR/输入context/grid/block/官方版本变化必须拒绝；driver 原文件内容与完整摘要不符必须拒绝；v1 规则不放宽；缺字段、未知版本明确失败。现有 runtime 与计量回归通过，旧 GELU 重放保持原结果，新三例使用新请求/receipt 从新目录采集。

独立 session `runtime_cross_process_identity_review` 已对以上设计给出 PASS。非阻断的根 TVM hash 稳定化、全局 ID 规范化不纳入本次修复。初次名称不匹配 run-01、身份失败 run-02 均保留。
