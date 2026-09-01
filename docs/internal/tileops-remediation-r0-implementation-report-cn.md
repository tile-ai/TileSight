# TileOps 系统整改 Stage R0 实施报告

> 设计依据：`tileops-scan-systematic-remediation-plan-cn.md` v0.4（独立 `DESIGN PASS`）
>
> 实施范围：immutable baseline、complete identity contract 与 legacy provisional identity、layered delta、旧 schema 守恒 receipt
>
> 非范围：R1 entry provider、semantic/schedule/Work/cost production 行为修改

## 1. 交付物

- `tools/tileops_scan_r0.py`
  - canonical JSON/digest；
  - complete identity contract 与 legacy provisional row identity；
  - Stage-7 observation 到 layered snapshot 的只读投影；
  - immutable baseline build/validate；
  - identity-aware layered delta；
  - represented-contract conservation receipt。
- `tools/manage_tileops_scan_baseline_r0.py`
  - `capture`、`validate`、`compare` 三个命令；
  - 已存在且完全相同的 baseline 重放为 no-op；
  - 任意不同内容覆盖同一路径均 fail closed。
- `docs/manifests/tileops-scan-baseline-r0.json`
  - 231 行；
  - payload SHA256：`7ca5dec192619ffc88689597335f4ba10a1a086e5a9bfbaac9f48b9eb07f20fd`；
  - 每个 source manifest 的路径、大小和 SHA256；
  - 每行 provisional/stable ID kind、missing identity fields、分层 snapshot、artifact fingerprints；
  - baseline conservation receipt。
- `tests/test_tileops_scan_r0.py`
  - 29 个 R0 contract test。

## 2. Identity 边界

完整 stable specialization ID 只能消费：

```text
TileOps revision
+ private provider ID/version
+ versioned source surface ID + TIR global symbol
+ normalized construction/runtime selection parameters
+ specialization kwargs
+ canonical script digest（若 provider 已提供）
```

当前 Stage-7 manifest 没有真实 provider ID/version、TIR global symbol、完整 construction/runtime selection parameters 和 canonical script digest，因此所有旧行都明确标为 `legacy_identity_incomplete`，并逐行列出 `missing_identity_fields`。其 `tkl1:` ID 是不含全局 `source_row_index` 的永久 lineage ID，但绝不称为 concrete specialization stable ID。

Python `kernel_class` 和 `observation_source` 只属于 capture provenance：前者不冒充 TIR global symbol，后者不冒充 provider identity。原始 `tir_structural_hash` 仅作为 artifact fingerprint；测试证明改变它不会改变 provisional identity。R1 补齐全部 identity 字段后才允许生成 `tks1:` stable specialization ID。

`tkl1:` lineage ID 在 identity 升级时保持不变。child row 的 `parent_baseline_row_ids` 是 promotion/split 的唯一事实源；顶层 `identity_promotions` 必须是它的规范化投影。候选快照内非空 `tks1:` 必须逐 child 唯一；已有 provisional lineage 获得 stable ID 时必须登记 canonical promotion。任何 changed candidate 还必须绑定 before 的 `parent_payload_sha256`。

## 3. Delta 边界

R0 baseline 内 delta 先以 provisional/stable row ID 对齐，再分别报告：

- missing/added specialization；
- entry/semantic/operation-facts/schedule/work/request/numeric/diagnostic 层变化；
- raw artifact fingerprint 变化。

raw TVM hash 变化会进入 artifact delta，并显式标 `identity_changed=false`。缺行不会被统计成状态改善。

## 4. 守恒边界

旧 Stage-7 manifest 能直接证明并冻结：

- 恰好是冻结的 3 个 numeric-complete fixture；
- numeric request ID 与 readiness report ID 一一对应；
- readiness=`complete_except_cost`、static assembly passed、closure/probe receipt 存在；
- closure selected phase 与 component coverage 完全相等；
- `phase_cost_count = selected_phase_count × context_count`；
- numeric scope 有 periodic 或 native outcome。

旧 manifest 没有序列化 operation/action/edge/access/multiplicity 全集，因此以下五项诚实标为 `not_represented`，而不是伪造 PASS：

- operation→action coverage；
- action fragment service owner；
- proof→edge projection；
- BufferAccess→service owner；
- multiplicity single owner。

R4/R4B 新 manifest 必须把这些项目升级为 machine-proved；`not_represented` 不能成为最终 Stage R6 complete gate。

候选 receipt 的 `complete_numeric_profile_count`、fixture ID 集合和 fixture-scoped checks 必须双向闭合；`full_conservation_status=complete` 只有在上述五项完整守恒 invariant 全部 `passed` 时才成立。

## 5. Gate 结果

```text
R0 contract tests                         29 passed
R0 Ruff                                  passed
R0 py_compile                            passed
baseline validate + source digest        passed
self compare                             identical / zero delta
second capture                           already_present_identical
production freeze aggregate SHA256       e713de...cef4 / unchanged
git diff --check                         passed
```

全仓 `pytest` 在 collection 阶段被扫描前已存在、尚未收口的 Stage-7 public API 重构挡住：

```text
tests/test_error_contracts.py
  imports removed private _composition_cost_coverage

tests/test_public_api.py
  imports removed ProfileOutcome public symbol
```

这两项变化在 R0 开工前已经存在于冻结 worktree，R0 没有修改相关 production/test 文件。为避免跨阶段 hotfix，本阶段只披露，不在 baseline tooling 中修复；Stage-7 public API 收口必须在它自己的 gate 中解决。

## 6. R0 完成判据

- 231 行全部获得无碰撞 provisional row ID，且缺失 identity 字段逐项披露；
- complete identity 只有字段齐备时才生成 stable specialization ID；
- baseline 不能被不同内容原地覆盖；
- source manifest 任一字节漂移都会使 validate 失败；
- delta 不依赖 raw TVM hash identity；
- 分层状态与 artifact delta 分开；
- 可证明的守恒 fail closed，不可证明的旧字段明确 `not_represented`；
- 未修改 semantic/schedule/Work/cost production source。
