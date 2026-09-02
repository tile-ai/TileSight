# TileOps 单 Kernel 延迟覆盖闭环：Stage A 实施报告

> 日期：2026-09-02  
> 状态：实现与本地/183 gate 完成，第四轮独立只读复审 `CODE PASS`  
> 对应设计：[`tileops-latency-coverage-closure-design-cn.md`](../tileops-latency-coverage-closure-design-cn.md) v0.9  
> 上游：Stage 0 第三轮独立复审 `CODE PASS`  
> 实施顺序：`0 → A → F → B → P → C → D → E`

## 1. 本阶段解决了什么

Stage A 不恢复任何 numeric latency。它先解决旧路径中的状态矛盾：19 个 request 已有完整 cost，却因为保留的 `DAG_WORK_POINTWISE_ADDRESS_NONINJECTIVE` 是 error severity 而在结果构造阶段失败。正确处理不是删除或降级 raw diagnostic，而是把以下事实分开：

```text
raw access proof
  != achievable service assumption
  != diagnostic 对目标 capability 的最终影响
```

本阶段建立 request-scoped V2 capability/result 合同，使 raw proof、service ledger、assessment、static readiness、preflight、official outcome 和 final decision 使用同一组稳定身份。由于 Stage P/C 尚未生成 planning/prerequisite token，19 个冲突 request 全部确定地停在：

```text
service_status       = partial
preflight            = service_incomplete
official_call_allowed = false
```

这不是功能倒退，而是防止使用临时 token 或 legacy 特例提前制造 numeric artifact。

## 2. 关键实现

### 2.1 Modeled-service 与 occurrence 合同

[`capability.py`](../../src/tilesight_for_tilelang/lowering/capability.py) 新增独立、data-only 的 V2 合同：

- `GuardStep / AlternativeOccurrenceKey / GuardedAccessOccurrenceKey`；
- `ServiceDemandKey / AccessServiceView`；
- `ModeledServiceFacet / GuardedModeledServiceProjection`；
- `DiagnosticOccurrence / ServiceConsumptionEntry`；
- `CapabilityAssessmentInputs / CapabilityAssessment`。

scope-side classification 是 versioned total table：

| scope | read | write |
|---|---|---|
| global | `hbm_read` | `hbm_write` |
| shared | `smem_read` | `smem_write` |
| fragment/local/scalar | 对应 internal resource | 对应 internal resource |
| unknown | `unresolved` | `unresolved` |

普通 global LD/ST 只能使用 `vector_ldst|scalar_ldst + ideal_coalesced`；只有 typed copy/TMA evidence 才能使用 `tma|cp_async + exact_logical_request`。fragment/local/scalar demand 只有在 origin component、planning token 与 ledger owner 都存在时才能以 `component_internal` 闭合。

raw access status 不被修改。`proved_many_to_one` 或 `unresolved` 的普通 global access 可以在 achievable intent 下形成理想合并访存请求，但 atomic/reduction/unknown effect 不能落入这条路径。

### 2.2 Capability assessment

`DiagnosticOccurrence` 的 ID 由 producer、owner axis、operation/phase、typed subjects 和 evidence 机械生成，不依赖 message 顺序。`build_capability_assessment()` 对每个 subject access 投影完整的 scope-side demand，并要求 ledger 恰一消费。

对于 pointwise noninjective diagnostic：

- service 未闭合：继续阻塞 `achievable_latency` 与 `implementation_fidelity`；
- typed service 全闭合：只解除 `achievable_latency`，raw error 与 `implementation_fidelity` 缺口继续保留；
- unknown diagnostic/owner：fail closed，阻塞全部 capability。

assessment 在 `derive_preflight()` 中必须从当前 input universe 重建并逐项相等；只改外层 digest、删一个 demand、换一个 view 或跨 request 复用 assessment 都不能通过。

### 2.3 V2 central decision

新增：

- `AxisStatusObservation`；
- `ReadinessReportEnvelopeV2`；
- `ResultObservationsV2`；
- `PreflightDecisionV2`；
- `OfficialCallOutcome / OfficialArtifactMetadata`；
- `ResultDecisionV2`。

七个轴为 semantic/work/service/topology/launch/cost/execution。join 使用冻结优先级，同优先级由 occurrence ID 稳定选择 primary reason。preflight constructor 会重新验证其 `decision_status` 是七轴、capability blockers 和 readiness state 的总函数；调用者不能把 `service_incomplete` 直接改写成 `ready`。

`finalize_result_decision()` 区分“preflight 曾授权调用”和“最后是否得到合法 artifact”。禁止调用的 preflight 若出现 performed outcome 或 live artifact，确定转成 `INTERNAL_INVARIANT_VIOLATION`。成功结果只能由 `successful_official_outcome(preflight, live_artifact)` 生成；finalizer 接收真实 `PeriodicArtifact/FullNativeArtifact`，重新投影 structure、execution binding、numeric summary 和 artifact-context digest，不能再用一个 `live_artifact_present=True` 布尔值发布 complete。

[`codec.py`](../../src/tilesight_for_tilelang/lowering/codec.py) 增加上述 data-only V2 root、Stage-0 request identity、enum 与 frozen-set 的严格 round trip。live TileSight artifact 仍不进入 codec。

### 2.4 首轮独立审阅后的合同加固

首轮独立审阅发现，单独校验若干外层 digest 仍不足以阻止“调用者协同删字段”。本轮据此增加：

- `RequestMembershipLedger`：机械派生 request membership digest，冻结 root、phase、call、access→demand 全集、diagnostic 全集和七轴 owner 全集；service view、service ledger 与 axis observation 必须精确覆盖，不能只做子集检查；
- `PlanningTokenReceipt`：token 绑定 request、descriptor snapshot、component registry、prerequisite 与完整 demand membership；任意 SHA-256 字符串不再具有 token 语义；
- readiness envelope 同时绑定 membership、static structure 与 static-axis observation；preflight 的 artifact-context digest 由这些承诺重新计算；
- `verify_stagea_capability_payload()`：发布 gate 必须用两份 raw capture 重放；`stagea_capability_baseline_from_payload()` 只承担 trusted payload 的内部 canonical decode，不能替代 provenance verification；
- official success handler 从真实 artifact 生成 metadata；`FullNativeArtifact` 额外携带 assembly 的 static structure digest，finalizer 重算并核对 metadata。

19 个真实请求现在都实际执行以下链，而不是在 manifest 中只写预期字符串：

```text
DiagnosticOccurrence
  -> AccessDemandMembership / AccessServiceView / unresolved service ledger
  -> CapabilityAssessment
  -> seven-axis ResultObservationsV2
  -> ReadinessReportEnvelopeV2
  -> PreflightDecisionV2(service_incomplete)
  -> not_run OfficialCallOutcome
  -> ResultDecisionV2(service_incomplete)
```

manifest 对每个 request 保存 membership、assessment、preflight 和 final-decision digest。

### 2.5 第二轮独立审阅后的 authority 与 live-artifact 加固

第二轮独立审阅继续证明了两个可协同伪造的边界：调用者可以同时构造 receipt 与 matching authority；只核对 artifact 外层 metadata 也不能证明它描述的是当前真实 TileSight 对象。本轮没有放宽 gate，而是进一步收紧为：

- Stage A 明确没有 active Stage-P/C planning authority。调用者附带的 `PlanningAuthoritySnapshot` 不具有自行授权能力，因此当前任何声称已消费的 receipt 都稳定拒绝；Stage P/C 必须由 registry-owned authority digest 显式打开该边界；
- `PeriodicArtifact` 与 `FullNativeArtifact` 绑定 producer request digest 和 artifact-context digest，已绑定产物不能被另一 request 重新接收；
- deterministic live-structure projector 直接遍历真实 `PeriodicDAG`、`KernelIR`、`RegionIR` 与 `NativeModelResult`，不使用 `repr()` 或手工复制的 metadata；
- finalizer 对同一个 live artifact 重新投影。真实 DAG phase、KernelIR、RegionIR、native result、execution binding、static structure 或 producer identity 任一变化都会使结果 fail closed；
- Stage-A manifest 现在同时绑定 capability/codec、coverage/builder 以及 `results.py`、`assembler.py` 六个源码文件，覆盖产物合同和 producer 路径。

H200 gate 使用真实 TileSight GEMM 同时构造 periodic 与 full-native artifact，并验证正常完成、live structure 篡改拒绝和 cross-request reuse 拒绝；不是用 hand-built metadata 代替 backend 调用。

### 2.6 第三轮独立审阅后的 producer ownership 加固

第三轮独立审阅复现了“同一个未绑定 raw artifact 被两个 request 分别后绑定”的缺口，并指出全限定类名字符串不足以证明真实 TileSight 类型。最终合同因此取消 success handler 的后绑定能力：

- `PeriodicArtifact/FullNativeArtifact` 的 producer request、artifact context 与 live-payload witness 均为必填字段，不再允许 `None`；
- official producer 在调用 TileSight 并拿到真实 DAG/IR/result 后、产物离开 producer 之前，立即投影并写入 live-payload witness；
- `successful_official_outcome()` 只消费已经由 producer 绑定的 artifact，不再调用 `replace()` 认领 raw object；
- 既有 Stage6 路径生成独立 legacy producer identity，因此同一个 legacy artifact 对任意 V2 preflight 的第一次和后续认领都会失败；只有以 `authorized_preflights` 进入 official producer、重新执行得到的产物才绑定相应 V2 request/context；
- success handler 和 finalizer 都重算 live payload，并与 producer witness 核对。因此在 producer return 与 outcome 构造之间替换 DAG、KernelIR、RegionIR 或 native result 会被拒绝；
- TileSight live roots 采用延迟导入后的真实 class identity 检查（`type(value) is ExpectedTileSightClass`），伪造 `__module__`/`__qualname__` 的同名 dataclass 无法通过。

新增 H200 反例明确覆盖：同一 legacy artifact 连续交给两个 preflight、已绑定 artifact 跨 request、producer return 后替换 live object，以及伪造 TileSight 类型身份。

## 3. 19 个冲突 request 的真实证据

[`coverage_stagea.py`](../../src/tilesight_for_tilelang/coverage_stagea.py) 与 [`build_tileops_latency_stagea_capability.py`](../../tools/build_tileops_latency_stagea_capability.py) 从以下冻结输入生成 Stage-A manifest：

- Stage-0 baseline；
- 两份外部保存、byte-digest 已由 Stage 0 绑定的 fresh capture；
- H200 global→fragment calibration summary；
- Stage-A capability contract snapshot；
- 六个 Stage-A generator/producer source byte digests。

两份 capture 独立投影完全一致：

| 项目 | 数量 |
|---|---:|
| product requests | 19 |
| raw diagnostic subjects | 22 |
| guarded access occurrences | 64 |
| request-scoped service demands | 64 |
| allowed official calls | 0 |

每个 subject 保存 operation ID、原始 `unsupported` status、raw diagnostic code、unproved semantic access IDs、scope 与 evidence IDs。guard path 对这 19 个实际简单 elementwise case 为已验证的 unconditional empty path；跨 kernel 重挂或修改 access/alternative digest 会在反序列化时失败。

正式 manifest：[`tileops-latency-stagea-capability.json`](../manifests/tileops-latency-stagea-capability.json)

```text
payload digest:
865dcb0b12044905b7fc5ca157a1e27e12a8bb659af67f6de37d48320c5f54aa
```

## 4. Gate 结果

本地 Stage-A 合同与反例：

```text
23 passed
```

本地 Stage-A + 既有 readiness/codec 回归：

```text
62 passed, 11 skipped, 32 subtests passed
```

本地全仓回归：

```text
595 passed, 72 skipped, 1 known collection warning, 231 subtests passed
```

183 锁频 H200 环境，Stage A + Stage 0 + Stage 5 cost + Stage 6 real-artifact gate：

```text
73 passed, 42 subtests passed
```

同一环境对 Stage-A manifest 执行 `--verify`：

```text
status = complete
payload digest = 865dcb0b...f54aa
```

Windows 与 Linux 初次验证暴露了 source label 的路径分隔符差异；实现已改为 repo-relative POSIX label，最终两端 envelope 逐字一致，没有放宽 digest 或比较规则。

## 5. 反例覆盖

当前 contract tests 至少覆盖：

- cross-kernel alternative/access 重挂；
- scope-side resource 伪造；
- 把 ordinary/global 或 fragment demand 伪装成 TMA；
- symbolic service 携带伪造 Work；
- raw error 未有 typed consumption 时被提前解除；
- service ledger 删除、字段镜像篡改或 stale assessment；
- request membership 与 static-observation digest 篡改；
- readiness state/postcondition 非法组合；
- 直接把 preflight 状态改成 `ready`；
- cross-request outcome；
- 缺 live artifact 却发布 complete result；
- manifest 中 access ID、owner 或 digest 篡改；
- V2 codec round trip。
- matching receipt/authority 的协同伪造；
- `KernelIR`、`RegionIR`、`PeriodicDAG`、`NativeModelResult` 的真实内容篡改；
- 已绑定 live artifact 的 cross-request 复用。

## 6. 明确未做的事情

Stage A 没有：

- 创建真实 service phase；
- 注册 V2 component descriptor；
- 生成 prerequisite/planning token；
- 消费 calibration 并调用 official numeric TileSight path；
- 删除旧 numeric path；
- 按 kernel name 增加路由或 hotfix。

这些边界分别属于 Stage F/B/P/C。Stage A 的唯一职责是让后续闭包拥有一致、可审计、fail-closed 的事实和结果状态。

## 7. 独立审阅重点

请 reviewer 重点尝试：

1. 协同修改 access/view/ledger/assessment 后伪造 ready；
2. 用同 kernel 不同 request 或不同 kernel 的自洽 envelope/outcome 互换；
3. 让 raw diagnostic 在只闭合部分 scope-side demand 时解除 blocking；
4. 绕过 `service_incomplete` 调用 official path；
5. 让 manifest 在修改 operation/access/evidence 或 generator bytes 后仍通过；
6. 证明 V2 codec 不会接受 live backend artifact。
7. 证明调用者不能通过自带 matching authority 激活 receipt；
8. 证明修改真实 TileSight 对象而不改外层 metadata 仍会被 finalizer 识别。

第四轮独立复审给出 `CODE PASS`：planning authority、producer ownership、真实 live-structure 投影、class identity 与 raw-capture replay 均无剩余阻断项。Stage A 正式关闭，可以进入 Stage F。
