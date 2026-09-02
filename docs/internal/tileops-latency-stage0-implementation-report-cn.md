# TileOps 单 Kernel 延迟覆盖闭环：Stage 0 实施报告

> 日期：2026-09-02  
> 状态：实现完成，第三轮独立只读复审 `CODE PASS`  
> 对应设计：[`tileops-latency-coverage-closure-design-cn.md`](../tileops-latency-coverage-closure-design-cn.md) v0.9  
> 实施顺序：`0 → A → F → B → P → C → D → E`

## 1. 本阶段解决了什么

Stage 0 不增加新的 kernel latency 覆盖。它先把后续阶段共同使用的分母、身份和守恒关系冻结下来，防止修复过程中出现以下问题：

- entry 失败的 kernel 因没有 PrimFunc 而从扫描分母消失；
- 同一个 compiled kernel 被重复或遗漏创建产品 request；
- periodic witness 被误当成完整 kernel latency；
- multi-launch、semantic failure 或 cost failure 被后续汇总洗成普通 `partial`；
- 只比较 class-level 数字，而无法追踪具体 call/access/request occurrence；
- fresh scan 的进程局部字段污染 baseline，使相同源码不能重放。

本阶段建立了四类正式身份：

```text
EntryAttemptKey
  └─ 成功取得 PrimFunc 后附加 CompiledKernelKey
       ├─ LoweringRequestKey(kernel_latency/full_native)
       ├─ LoweringRequestKey(periodic_witness/periodic_dag)
       └─ compiled-semantic call/access occurrence key
```

每个具体对象都进入 frozen dataclass、canonical JSON codec、digest 与后置条件验证；汇总计数全部从对象集合派生，不能从输入 JSON 直接信任。

## 2. 关键实现

### 2.1 身份与守恒合同

[`coverage_contracts.py`](../../src/tilesight_for_tilelang/coverage_contracts.py) 定义：

- `EntryAttemptKey` 与 `CompiledKernelKey`；
- versioned request contract registry；
- `LoweringRequestKey`；
- entry 与 launch disposition；
- request subject resolution；
- `Stage0Baseline` 及其严格 round-trip decoder。

核心守恒式是：

```text
每个 observed entry attempt 恰有一个 entry disposition
每个 compiled kernel 恰有一个 kernel_latency 产品 obligation
每个 compiled kernel 恰被 launch 四分覆盖一次
每个 request 恰有一个 subject-resolution record
每个 periodic request 必须解析到唯一实际 subject
```

request role、scope 和 selector kind 由 versioned registry 联合约束，不能自由拼接。

### 2.2 Fresh capture projector

[`tileops_scan_pytest_plugin.py`](../../tools/tileops_scan_pytest_plugin.py) 的 Stage-0 模式在 semantic/profile 之前先 materialize entry，因此后续失败不会抹掉 compiled identity。它另外独立采集：

- concrete PrimFunc script digest；
- block binding 与 launch-domain 结构；
- semantic call/access universe；
- access consumption audit；
- readiness 中的 full-native 与 periodic subject evidence。

launch audit 使用 TileLang 的 TIRX visitor，不依赖 upstream `tvm.tir` 类型，也不根据 kernel class 名称路由。

### 2.3 Semantic occurrence identity 的边界

两次 fresh process 首次比较发现：semantic fact 的 `stable_id` 会随进程变化。根因是当前实现对含 free Var 的 TIR fragment 使用 TVM 默认 structural hash；它在同一 report 内可用，但尚未构成跨进程合同。

本阶段没有修改生产 semantic lowering，也没有把 `map_free_vars=True` 强行推广到全局。该尝试会改变 persistent Attention 的 periodic 识别，已被撤销。

Stage-0 occurrence key 改为：

```text
compiled_kernel_digest
+ fact kind
+ deterministic local fact ID
+ source occurrence path
```

同时，capture identity projection 明确排除派生的进程局部 `stable_id`。原始 capture byte digest 仍完整保留在 envelope，因而既能审计原始输入，又不会污染规范化 baseline。

### 2.4 Launch capability boundary 修正

旧 numeric summary 只看见 5 个 multi-launch kernel，因为另外 5 个在到达 topology gate 前已经被 semantic/work failure 阻断。Stage-0 launch audit 对全部 154 个 compiled kernel 独立执行，实际识别并人工审阅了 10 个结构候选。

精确集合保存在 [`tileops-launch-cardinality-stage0-review.json`](../manifests/tileops-launch-cardinality-stage0-review.json)。旧 5 个是新集合的严格子集。当前 disposition 是：

```text
reviewed_multi_unsupported
```

这是一项显式 capability boundary，不是 class-name hotfix，也不是工具失败。

## 3. 冻结 baseline

正式 manifest 为 [`tileops-latency-stage0-baseline.json`](../manifests/tileops-latency-stage0-baseline.json)：

| 项目 | 数量 |
|---|---:|
| entry attempts | 191 |
| compiled kernels | 154 |
| `concrete_primfunc` | 153 |
| `entry_provider_unavailable` | 28 |
| `adapter_entry_failed` | 9 |
| `external_lowering_failed` | 1 |
| requests | 156 |
| resolved subjects | 38 |
| reviewed multi-launch subjects | 10 |
| unresolved subjects | 108 |
| launch `single` | 144 |
| launch `reviewed_multi_unsupported` | 10 |
| semantic call occurrences | 1226 |
| semantic access occurrences | 3230 |
| semantic effect occurrences | 2325 |
| structured semantic occurrence owners | 6781 |
| independent native/periodic subject occurrences | 38 |
| request/call/access/effect launch projections | 6937 |
| unconsumed access occurrences | 2388 |
| adapter-local hard-failure occurrences | 13 |
| cost-closed result-conflict requests | 19 |

Baseline payload digest：

```text
a8dc2289a0d495add340e19645af1b0f85e1cc9c6b73f26e0925593cdeb2c418
```

固定 TileOps revision：

```text
95ba6cae78856ec2f610535fde3d44df198d39e8
```

### 3.1 Fresh-process 重放证据

183 的冻结 H200 环境运行两次完整扫描；两次均为 191/191，且都从真实 TileOps test dispatch 进入，观察策略为 `stop_at_first_kernel_call_no_kernel_execution`。

| capture | raw byte digest | identity projection digest |
|---|---|---|
| primary | `cc9d98fac5e50ddfcc9e43edb962a3f03327cd009dec13e41ced5b92c128bb57` | `524dc2af8206258a66a3957c0801f954f8e6fbfc74f46fa76dac0d577a7ccd67` |
| repeat | `3bd5b2631a7e2601adc271241ec7e082e28d3bef5e7c309e33a25fcc2eb58533` | `524dc2af8206258a66a3957c0801f954f8e6fbfc74f46fa76dac0d577a7ccd67` |

构建工具要求两个 capture 投影出的完整 `Stage0Baseline.to_payload()` 逐字段相等，否则拒绝发布 manifest。工作站绝对路径不进入 provenance；只保存稳定 logical label 与 digest。

## 4. Global→fragment calibration gate

Stage 0 同时正式验收先前完成的 H200 direct-global workload calibration：

| 项目 | 结果 |
|---|---:|
| timing | CUPTI activity timestamp |
| workload | 132 CTA、无地址复用 global→fragment stream |
| locked SM clock | 1500 MHz |
| memory clock | 3201 MHz |
| measured effective bandwidth | 4.219659545 TB/s |
| TileSight H200 DDR capacity | 4.200000000 TB/s |
| relative difference | 0.4681% |
| linear fit | R² = 0.999852998 |

[`gate_stage0_global_fragment_calibration.py`](../../tools/gate_stage0_global_fragment_calibration.py) 检查：

- CUPTI timing source；
- H200 与锁频 provenance；
- 无地址复用 workload；
- selector 与 payload/manifest 一致；
- canonical rebuild 确定性；
- payload tamper rejection。

该 calibration 的作用仅是登记 `transfer.copy.global-fragment.v1` workload component；它没有修改 semantic、Work 或 topology，也没有把普通 LD/ST 伪装成 TMA。

## 5. Gate 结果

已通过：

```text
Stage-0 contract + cost regression:
39 passed, 32 subtests passed

183 locked-H200 repeat of the same targeted gate:
39 passed, 32 subtests passed

Full repository regression:
572 passed, 71 skipped, 1 known collection warning, 231 subtests passed

Ruff（所有 Stage-0 相关 Python 文件）:
All checks passed

Calibration gate:
status = complete
calibration_id = transfer.copy.global-fragment.v1
(both local canonical verification and 183 locked-H200 environment)

Baseline rebuild --verify:
status = complete
payload_digest = a8dc2289a0d495add340e19645af1b0f85e1cc9c6b73f26e0925593cdeb2c418
```

完整仓库回归已经通过。独立只读实施审阅将在本报告冻结后执行；审阅通过前不会进入 Stage A。

## 6. 明确没有做的事

- 没有增加任何 kernel-family router；
- 没有为 19 个 result-conflict request 建立 numeric 旁路；
- 没有把 10 个 multi-launch kernel 伪装成单 launch；
- 没有修复 13 个 adapter-local hard failures；
- 没有开始 direct-global service composition、periodic composition 或 cost closure；
- 没有把 101 的非冻结环境扫描纳入正式证据。

上述能力分别属于后续 A/F/B/P/C/D/E 阶段。

## 7. 首轮独立审阅后的合同加固

首轮只读实施审阅给出 `CHANGES REQUIRED`。本轮未进入 Stage A，而是逐项关闭了六个 Stage-0 证据缺口：

1. `LoweringRequestKey` 现在绑定冻结的 `ModelingIntent`。product selector 必须逐字匹配 canonical native-root contract；periodic selector 的 key、policy digest 和实际 occurrence 必须可相互重算，不能同时篡改 selector 与 resolution 后继续通过。
2. launch projector 改为 fail-closed：`status=complete`、非空 axes/domain、严格分区、domain 内 binding-tag 唯一以及 topology kind 都是后置条件。review manifest 必须为 accepted、使用精确 projector ID，并绑定 `CompiledKernelKey` 与 PrimFunc digest。
3. 新增逐对象 `LaunchProjectionRecord` ledger。156 个 request、1226 个 call、3230 个 access 与 2325 个 effect occurrence 共 6937 项，都必须恰好继承 owner compiled kernel 的同一 launch disposition 和 evidence digest。
4. 13 个 adapter hard failure 改为 `AdapterHardFailureOccurrence`：保存 stage、adapter boundary、subject、诊断文本、exception 与原始 evidence digest；其中 9 个 entry failure 无 PrimFunc，4 个 semantic failure 必须保留精确 compiled identity。
5. fresh capture 现在显式绑定 [`tileops-latency-stage0-environment.json`](../manifests/tileops-latency-stage0-environment.json)：TileOps、TileLang、TileSight、adapter base tree、capture 脚本、Python/Torch/CUDA/driver、H200 架构与锁频均进入内容身份。entry attempt 同时由正式 entry-provider snapshot 的 `tke1`/`tlg1` 身份产生，不再动态拼接 surface 字符串。
6. global→fragment calibration gate 进一步绑定 audited chain-128 CUDA、CTA/iteration 无复用地址式、锁频前后 GPU state，以及保留的 CUPTI activity summary；profile 中的全部 slope 点必须与该 summary 精确相等。

加固后两次 fresh capture 分别在锁频 H200 GPU 0/1 上得到 `191 passed`，耗时 159.52 秒和 140.29 秒；规范化 baseline 逐字段相等。当前 Stage-0 payload digest 为：

```text
a8dc2289a0d495add340e19645af1b0f85e1cc9c6b73f26e0925593cdeb2c418
```

上述改动只收紧 Stage-0 身份、证据与 gate，没有改变 production semantic lowering、TileSight DAG assembly 或任何 kernel latency 结果。完成全仓回归后，将交回同一个独立 session 复审；复审通过前仍不进入 Stage A。

## 8. 第二轮独立复审后的反序列化闭环

第二轮 reviewer 实际复现了两个协同篡改攻击，因此仍给出 `CHANGES REQUIRED`。对应修复如下：

- 新增 38 个结构化 `SubjectOccurrenceRecord`，分别表示 native region 与 periodic region。request 与 resolution 只能引用该独立 universe；occurrence key、region、descriptor 与 evidence digest 可重算，resolution evidence 又由 request、status、subject keys 和 occurrence evidence 机械重算。仅协同改 request/resolution/projection 已不能发明不存在的 periodic occurrence。
- 新增 6781 个 `SemanticOccurrenceOwnerRecord`，对每个 call/access/effect 保存 compiled owner、local occurrence ID 与 source path，并从这些字段重算 occurrence digest。launch projection 现在对三类 occurrence 和 request 都验证 owner kernel，跨 kernel 重挂会失败。
- 9 个已实际调用 builder 但 binder 参数失败的 entry attempt 使用 entry-provider snapshot 中唯一的 `tke1`；只有真正无可用 entry 的 28 项保留 `tlg1`。
- capture environment 与 baseline generator identity 分开冻结。前者继续精确匹配两份已完成 capture；后者由 [`tileops-latency-stage0-generator.json`](../manifests/tileops-latency-stage0-generator.json) 绑定 contracts、projector、baseline builder 与 launch-review builder 四个文件的 SHA-256，并由生成工具在运行前核对本地 bytes。
- `Stage0EnvironmentIdentity` 对 H200 target 改为精确合同：`NVIDIA H200 / sm_90a / 1500 MHz / 3201 MHz`，不能只传任意非空 GPU 字符串和正时钟。
- 两个 GPU-state CSV 已通过 `.gitignore` exception 纳入待提交文件，calibration gate 不再依赖 clean checkout 中不存在的本机残留物。

新增 mutation test 直接覆盖 reviewer 的 invented-periodic、cross-kernel occurrence projection 与 foreign-GPU 三种攻击。当前规范化 baseline digest 为：

```text
a8dc2289a0d495add340e19645af1b0f85e1cc9c6b73f26e0925593cdeb2c418
```
