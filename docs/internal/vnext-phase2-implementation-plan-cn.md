# vNext Phase 2 实施计划：PhysicalExecutionOverlay

状态：`phase-2-complete / independent-review-17-pass / phase-3-paused`

## 1. 本阶段只解决什么

Phase 2 把可重放的编译产物与 runtime query 转换为：

```text
validated AnalysisPlanBundle(semantic + derived + candidate actions)
+ compilation artifacts / optional lowered TIR / optional runtime query
  -> PhysicalExecutionOverlay
  -> CompiledScheduleConstraints | None
```

本阶段不生成 `ResolvedScheduleGraph`，不调用 TileSight，不计算 cost，也不把 TileSight 搜索结果、CUPTI 时间或推测的运行时交错写成 physical fact。

## 2. 与现有实现的关系

现有 `physical_extractor.py` 产出 legacy `PhysicalLaunchFacts`；现有 `physical_binding.py` 在已经形成 legacy schedule phase 后做绑定。它们继续保留用于公共 API 回归，但不是 vNext Phase 2 的事实源。

vNext 新路径遵守下列因果顺序：

```text
semantic facts / candidate actions
        +
compiler evidence
        |
        v
physical groups + candidate bindings + compiled constraints
        |
        v
Phase 3 resolver 才接受/拒绝 binding 并形成 phase/actor
```

因此 Phase 2 overlay 中只允许 `candidate`/`unknown` binding；`exact`/`split`/`fused` 是 Phase 3 的 resolved 结论。

## 3. 输入契约

新增 adapter-owned `PhysicalArtifactInputs`，字段保持 checkpoint 独立：

- `compilation_artifact`：现有可序列化 `CompilationArtifact`；提供 generated CUDA、binary identity、ptxas/function metadata；
- `kernel_name`：必需的、规范化 compiled kernel name；它必须由 compiler/runtime 边界显式提供，不允许 binary/runtime extractor 借 generated CUDA 猜测；
- `physical_grid`、`physical_block`、`cluster`：调用/host launch evidence；不得从 semantic tile shape 猜测；
- `lowered_tir`：可选、只读 checkpoint；缺失时不妨碍 CUDA/binary 部分抽取；
- `runtime_occupancy`：可选 compiled-function occupancy query，包含 resident CTA/SM、limiting resource 与可重放 device/function provenance；
- `static_smem_bytes`、`dynamic_smem_bytes`：只有 compiler/runtime 明确给出时记录；
- `device_identity`：只服务 runtime-query provenance，不参与 achieved-throughput 推断。

输入中每个事实必须能绑定到独立 `FactSource`。cache hit 不改变事实语义，source/binary digest 仍须验证。

## 4. 实现组件

### 4.1 `PhysicalOverlayBuilder`

聚合 checkpoint extractor 的输出，负责：

- stable ID namespace 与跨类型碰撞检查；
- 编译 kernel、launch、instruction/control/thread group 守恒；
- partial/failed coverage 合并；
- diagnostics 去重；
- 构造 bundle 后调用 vNext 四项后置条件与引用验证。

builder 不解析 CUDA，也不做 semantic matching。

### 4.2 versioned checkpoint extractors

初始 registry 只注册 TileLang CUDA/binary/runtime 实现，但接口允许以后增加其他后端：

```python
class PhysicalCheckpointExtractor(Protocol):
    extractor_id: str
    extractor_version: str
    checkpoint_kind: str
    priority: int

    def supports(self, inputs, bundle) -> bool: ...
    def extract(self, inputs, bundle) -> PhysicalExtractionFragment: ...
```

`PhysicalExtractionFragment` 只含 vNext physical facts、候选 binding、compiled constraints fragment、coverage 与 diagnostic。registry 采用请求级显式优先级和唯一 owner：同一 checkpoint kind 可以注册多个互斥 backend/version；`supports()` 过滤后选择最高 priority，最高 priority 并列时拒绝歧义，不按 import order 决定。

builder 用显式 kernel name 与可重放 artifact identity 统一创建唯一 compiled-kernel evidence。generated CUDA、binary metadata 和 runtime query extractor 只引用该 identity，不能读取另一 checkpoint 才完成本 checkpoint 的抽取。

### 4.3 generated CUDA structural extractor

这是版本化 pattern extractor，不是通用 CUDA parser。第一版识别：

- 唯一 compiled kernel identity 与 `__launch_bounds__`；
- CTA、warpgroup/thread predicate 分区；多个 sibling consumer 分区分别保留；
- `warpgroup_reg_alloc/dealloc` register policy；
- WGMMA SS/RS fingerprint、TMA、cp.async、普通 vector/scalar LD/ST；
- barrier/commit/wait/fence/sync/branch/loop control group；
-已知 reduction lowering fingerprint。

无法识别的可执行/调度相关 fragment 形成 `PhysicalUnknownGroup`；仅仅“没有出现某种 pattern”不自动产生 unknown。

### 4.4 binary metadata 与 occupancy extractor

- ptxas/function metadata 形成 allocation/register evidence；
- compiled-function occupancy query 优先形成 `PhysicalOccupancyEvidence`；
-静态 resource-limit 估计只能以明确的 `runtime_query`/`binary_metadata` 输入形成低置信 evidence，不能冒充 compiled-function query；
- `__launch_bounds__(threads, min_blocks)` 的第二个参数只形成 compiler hint diagnostic/constraint，不证明实际 resident CTA/SM。

### 4.5 semantic/physical candidate binder

binder 只读 Phase 1 facts、derived evidence、candidate actions 和 physical groups，输出 `candidate`/`unknown`：

- instruction kind、operand mode、instruction shape、dtype 与 exact lowering-policy evidence 一致时，给 contraction action 建 candidate；
- transport 只有 instruction fingerprint 与 access direction 都可证时关联 access/action；semantic scope 不决定 TMA；
- actor intent 与 thread predicate/register policy 一致时建立 actor/region candidate；多个 consumer candidate 保持不同 physical identity；
- reduction topology 必须有 compiler fingerprint 和 participant group；否则 topology=`unknown` 并发 diagnostic；
-一对多/多对一只作为候选关系保存，Phase 3 决定 split/fused。

### 4.6 compiled constraint assembler

只有 lowering/CUDA/binary 可以证明的顺序、barrier pairing、actor assignment 才进入 `CompiledScheduleConstraints`：

-唯一 program order 使用 `fixed`；
-只能证明参与集合、不能证明全序时使用 `best_effort`；
-证据不足时不创建 constraint，并发 diagnostic；
-不得引用 resolved phase/actor；不得创建 `RealizedExecutionTrace`。

## 5. Coverage 与 fail-closed 规则

`complete` 需要本次请求范围内 kernel/launch/schedulable groups/thread groups、semantic binding、transport/topology/occupancy 等全部已知且无 unknown。真实复杂 kernel 的第一版允许 `partial`，但必须满足：

-已抽取事实可序列化、可重放、引用闭合；
-未识别的调度相关结构有 typed unknown 或稳定 diagnostic；
-每个 semantic action 要么有候选 binding，要么列入 binding-coverage diagnostic；
-不同 checkpoint 的冲突不以优先级静默覆盖，而是保留两份来源并把 coverage 降为 partial/failed；
- extractor 异常由 adapter boundary 转换成 diagnostic，`KeyboardInterrupt` 等控制异常继续上抛。
- 可恢复的 `supports()`/extractor failure 返回 warning + partial，并保留其他成功 checkpoint；owner 歧义、artifact identity 损坏与 bundle 后置条件损坏直接抛出。

## 6. 实施顺序

1. 对真实 GEMM、single Sum、FFT、persistent Attention 的 generated CUDA/metadata 做 evidence census，冻结第一版 pattern vocabulary；
2. 实现输入/fragment/registry/builder；
3. 迁移 launch、thread split、setmaxnreg、WGMMA extraction 到 vNext 路径；
4. 增加 transport、control、reduction、metadata/occupancy extraction；
5. 实现 candidate binder 与 compiled constraint assembler；
6. 接入 `AnalysisPlanBundle.physical_overlay/compiled_constraints`，运行 schema/postcondition validation；
7. 新增纯单测、synthetic negative fixtures 和 H200 real-artifact gate；
8. 全量 Windows/H200 regression；
9. 独立 session failure-first review；FAIL 后修复、重跑完整 gate并开启新 session，直到明确 PASS。

## 7. Phase 2 gate

### 7.1 结构与负例 gate

-普通 vector LD/ST 不能被标为 TMA；semantic shared/global scope 不能反推 transport；
- `__launch_bounds__(..., 1)` 不能单独产生 `resident_ctas_per_sm=1`；
-同一 physical fragment 的歧义 extractor owner、冲突 launch、悬空 binding、无 provenance evidence 必须失败；
-未知 transport/topology/binding 必须显式 partial，不能 silent drop；
-overlay 只含 candidate/unknown binding，且不存在 realized trace；
-strict codec round-trip 与全部 vNext postcondition 通过。

### 7.2 183 锁频 H200 real-artifact gate

- GEMM：唯一 compiled kernel/launch；producer 与 consumer thread group 分离；setmaxnreg 24/240；WGMMA SS/RS 按真实产物保留；TMA/transport 与 contraction candidate 可审计；
- single Sum：CTA all-reduce topology、participant group 和相关 control groups 可审计；
- FFT：compiled kernel、sync/control/instruction/unknown groups 分别可审计，semantic native regions 不因 physical partial 消失；
- persistent Attention：QK SS 与 PV RS fingerprint 可区分；多个 physical consumer group 不因二分 pattern 合并；actor/action candidates 分开；
-所有 case 的 exact fact-count/coverage/diagnostic code 在 census 后冻结，gate 不使用“至少一个”式弱断言。

### 7.3 回归 gate

- Phase 0/1 fixtures 与 11-case semantic gate 完全不变；
-现有 legacy API、GEMM/Attention DAG、compiler/cache/error contract 测试不回归；
- Phase 2 改动面 ruff、Windows/H200 unittest、compileall 通过。

## 8. 独立审阅问题清单

review session 必须优先尝试证伪：

1. 是否从 semantic scope/tile shape 猜了 transport、occupancy 或 physical actor；
2. generated CUDA pattern 是否会把多个 consumer、多个 kernel 或 nested branch 错误合并；
3. unknown 是否可能 silent drop；
4. candidate binding 是否越权成为 resolved exact/split/fused；
5. compiler evidence 是否被误称 realized；
6. checkpoint provenance、stable ID、codec 与引用守恒是否可重放；
7. gate 是否真正在 H200 编译真实 kernel，而不是只读预制缓存或 synthetic string；
8.旧公共路径是否保持回归，且没有形成第二个 semantic producer。
