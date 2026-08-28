# vNext Phase 1 实施计划：Semantic Fact IR

状态：`independent-review-03-passed / phase-1-closed`

## 1. 本阶段只解决什么

Phase 1 用一个 producer 把 concrete TileLang semantic TIR 转成 `vnext_schema.KernelPlan`，并形成
`AnalysisPlanBundle(semantic, derived_evidence, candidate_actions, ...)`。本阶段不解析 lowering 后的物理执行，
不形成 resolved phase，也不调用 TileSight cost/backend。

唯一依赖方向为：

```text
IRSnapshot + CensusReport
  → SemanticFactExtractor（唯一 structural traversal）
      → KernelPlan（observed facts）
  → SemanticAnalyzers（只读 facts）
      → DerivedEvidenceRecord + CandidateScheduleAction
  → vNext AnalysisPlanBundle
  → LegacyCompatibilityProjector（迁移窗口的单向投影）
```

禁止保留“vNext extractor + 旧 decoder 各自遍历一次 TIR”的双轨实现。旧 graph/model 在 Phase 1 仍消费兼容投影，
但兼容对象必须来自同一个 vNext bundle；兼容投影不能补造 vNext 中不存在的 observed semantic facts。

## 2. Producer 边界

### 2.1 唯一 structural traversal

一次结构遍历负责建立：

- census occurrence 到真实 IR node 的稳定对应；
- kernel/sequence/loop/branch/native/operation region tree；
- axis、buffer、semantic launch、annotation；
- value/address/predicate expression DAG；
- read/write/atomic access；
- primitive call、plain arithmetic/store、control、loop、carry/dependency observed facts；
- 每个 census occurrence 的唯一 disposition。

普通表达式、access 和 control 由结构规则处理；只有具有新语义的 `tl.tileop.*` primitive 才通过可扩展 semantic
handler registry 解读 typed payload。找不到 handler 时仍保留 call identity、arguments、引用的 buffer/access 和 opaque
operation/control，coverage 降为 partial，不静默丢弃。

### 2.2 observed 与 derived 的边界

`KernelPlan` 只保存 TIR 中可观察的事实。以下结果由只读 analyzer 产生，不回写 observed facts：

- logical multiplicity；
- access canonicalization；
- contraction domain；
- actor intent、dependency/completion/state derivation；
- candidate schedule action。

本阶段 candidate action 只对 semantic operation/control/access 做守恒分类，不把 action 合并为最终 phase。

### 2.3 occurrence conservation

每个 census occurrence 必须且只能有一个 disposition；每个 semantic fact 的 `occurrence_ids` 与 disposition ownership
双向一致。非独立 executable 的表达式子节点可标为 `explicitly_non_executable`，其语义由拥有该表达式 DAG 的 statement/call
occurrence承载。无法识别但可能影响执行的 occurrence 必须成为 `opaque_executable`，不能归入 non-executable。

## 3. 实施切片

### 1A：结构骨架与守恒

- 实现 source identity、node↔census 映射、buffer/launch/axis；
- 实现完整 region/loop/branch tree；
- 实现 disposition ledger，并在每次构造后运行四项公共 postcondition；
- 用 GEMM、elementwise/reduction fixture 建立首批结构测试。

Gate：Fact IR 可 strict codec round-trip；所有 census occurrence 和 semantic fact 均守恒；未生成 resolved/physical 数据。

### 1B：value/access/primitive/control

- 实现 expression DAG 与 read/write access；
- 实现 BufferStore、Evaluate Call 和 `tl.tileop.*` handler；
- 实现 barrier/wait/fence/sync、branch、persistent break、RNG unknown fallback；
- 保留 FFT native/top-level region 和 storage sync。

Gate：broadcast Add、GELU、single/tiled Sum、RMSNorm、Softmax、Dropout、FFT 的关键结构不消失。

### 1C：semantic analyzers 与 actions

- logical multiplicity 按 domain/loop/access facts计算；
- access canonicalization 不用 buffer name 猜广播；
- contraction-domain 从访问映射与 reduction axes 计算，不按 whole-kernel family 分类；
- 每个 operation/control/access 恰好属于一个 candidate action或显式 unresolved。

Gate：Softmax subtract+exp 为 `16×1024/CTA`；dense GEMM 与 1×1 Conv 都产生 contraction evidence；无最终 phase。

### 1D：唯一 producer 接管与兼容投影

- 公共 semantic stage 调用 vNext producer；
- legacy graph/model 所需的对象由 vNext bundle 单向投影；
- 删除或封闭旧 decoder 的生产入口，保留只读 fixture/回归比较用途；
- 全量现有测试不得回退。

Gate：代码路径审计证明不存在第二次独立 semantic decode；现有用户入口和 GEMM/Attention 回归继续通过。

## 4. Phase 1 最终 gate

代表集合：GEMM、broadcast Add、GELU、single Sum、tiled Sum、RMSNorm、Softmax、1×1 Conv、Dropout、FFT、
persistent Attention。

必须同时满足：

1. 11 类 kernel 均能输出并 strict round-trip `AnalysisPlanBundle`；
2. `require_valid_vnext_bundle` 通过；coverage 为 complete 或用 typed unknown/diagnostic 解释 partial；
3. Softmax subtract+exp logical multiplicity 为 `16×1024/CTA`；
4. Dropout RNG init/generate 是 typed work/control 或 explicit unknown；
5. FFT 多顶层/native region 与 storage sync 保留；
6. tiled Sum `Serial(2)`、Attention persistent loop/actor intent 保留；
7. 所有未识别 occurrence 进入 coverage，零 silent drop；
8. Phase 0 全部 regression、Windows gate、183 H200 gate、lint、compileall 全部通过。

Gate 通过后开启一个全新 failure-first 独立 review session。若结论为 FAIL，修复、重跑完整 gate，并再开新的独立
session；只有明确 PASS 才关闭 Phase 1 并进入 Phase 2。
