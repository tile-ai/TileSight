# vNext Phase 1 实现报告：Semantic Fact IR

状态：`independent-review-03-passed / phase-1-closed`

日期：2026-08-28

## 1. 交付结论

Phase 1 已实现从 concrete TileLang semantic TIR 到严格 vNext `AnalysisPlanBundle` 的唯一 structural
producer，并用单向 compatibility projector 维持旧 graph/model 消费路径。生产入口不再调用旧
`decode_kernel_plan`，且不会并行遍历同一份 TIR 形成第二套 semantic facts。

首轮 implementation gate 通过后，独立 review 01 给出 FAIL；本报告保留该结论与修复证据。修复后的完整 gate
仍需重跑，随后必须由全新独立 review session 明确给出 PASS，Phase 1 才能关闭。

## 2. 实现链路

```text
PrimFunc
  → IRSnapshot + CensusReport
  → SemanticFactExtractor（唯一 structural traversal）
  → vNext KernelPlan（observed facts）
  → read-only analyzers
      → DerivedEvidenceRecord
      → CandidateScheduleAction
  → strict AnalysisPlanBundle
  → LegacyCompatibilityProjector（单向迁移窗口）
  → legacy KernelPlan / existing graph and TileSight bridge
```

主要实现：

- `vnext_schema.py`：schema `1.23`、严格不变量和四项公共 postcondition；
- `semantic_extractor.py`：region/loop/branch/native tree、axis/buffer/launch、value/address/predicate DAG、
  typed access、primitive/control/carry、occurrence ledger、derived evidence 与 candidate action；
- `semantic_handler_registry.py`：按 normalized primitive call identity 扩展的 vNext semantic handler registry；
- `legacy_projector.py`：只读 vNext bundle 的单向兼容投影，不接收 PrimFunc；
- `api.py`：`analyze_semantic_primfunc_vnext` 暴露严格 bundle；旧 `analyze_primfunc` 也先走相同 producer，
  再投影 legacy plan。

## 3. Phase 0 冻结后的显式 schema amendments

真实 TileOps kernel 扫描按冻结迁移规则产生以下版本化修订；每次均同步 schema、fixture、正负例和文档：

| Schema | 修订 | 真实触发点 |
|---|---|---|
| 1.17 | finite loop 允许静态 `trip_count=0` | FFT zero-trip native region |
| 1.18 | buffer scope 增加 `barrier` | persistent Attention `shared.barrier` |
| 1.19 | axis 增加 open `binding_tag` | 显式 `blockIdx/threadIdx` identity |
| 1.20 | buffer scope 增加 `scalar_state` | TIRX `local.var` |
| 1.21 | control 增加 open `control_identity` | barrier/fence/wait primitive identity |
| 1.22 | access 增加 `region_shape/enclosing_axis_ids` | staged slice footprint 与完整 buffer 不可混同 |
| 1.23 | carry endpoints、symbolic actor evidence、MMA lowering-policy evidence | 首轮独立审计的 fail-closed 与证据充分性要求 |

`region_shape` 是 semantic TIR/TLOpBuilder 直接观察到的 region extent；它不表示 lowering 后 transaction 或
lane mapping。scalar-state carry 按 buffer、read/write access 和最近共同 semantic loop 形成，不按变量名分类，
也不把同一状态重复挂到所有祖先 loop。

## 4. 事实边界与守恒

### 4.1 Observed

- 完整单根 region tree：kernel、sequence、loop/pipelined/persistent、branch、native、operation；
- semantic launch、axis、buffer、annotation；
- typed expression DAG，BufferLoad 通过 `access_leaf_id` 指向 readable access；
- access 的 read/write mode、index roots、region shape、enclosing axes、显式 requested transport；
- primitive payload、call identity、side-effect status；
- barrier/wait/fence/sync/token/branch/persistent break；
- scalar-state carry 和 TIR 显式 dependency。

### 4.2 Derived but auditable

- access canonicalization；
- logical multiplicity；
- contraction domain；
- actor intent；
- 每个 operation/control/unassigned access 的守恒 candidate action。

本阶段不生成 physical overlay、compiled constraints、resolved phase 或 realized trace。

### 4.3 Unknown

未知 executable occurrence 必须成为 typed opaque operation/control 并使 coverage 降为 partial；不可识别的
expression class、scope、layout、transport 也不能声明 complete。所有 census occurrence 恰有一个 disposition，
每个 fact 与 disposition ownership 双向一致。

## 5. 唯一 producer 与兼容窗口

`analyze_primfunc` 的生产路径为：

```text
_snapshot_and_census
  → extract_semantic_analysis_bundle
  → project_vnext_bundle_to_legacy
```

代码路径审计仅在 `tilelang_decoder.py` 的只读旧实现定义处看到 `decode_kernel_plan`；`src`、公开 API 和 gate
中没有生产调用。测试通过 monkeypatch 旧 decoder 为抛错，证明公开 legacy 入口仍可完成 GEMM 投影。

projector 的直接输入只有 validated `AnalysisPlanBundle + Provenance`，因此不能回看 TIR，也不能修改 vNext facts。

## 6. Compatibility projector 的明确限制

旧 `MatmulOp` 强制要求 `warp_m/n/k` 和旧 TileSight `mma_type`。兼容投影不再按 target/tile 猜测：只有 bundle
含有 exact、版本化的 `MmaLoweringPolicyEvidence` 时才投影这些字段，并为每个 contraction 发出：

```text
LEGACY_MMA_FIELDS_FROM_LOWERING_POLICY
boundary = adapter.compatibility.legacy_projector
```

没有 policy evidence 时字段保持 `0/unknown`，并发出 `LEGACY_MMA_FIELDS_UNRESOLVED`；generic graph 在进入
TileSight 前拒绝这种 contraction。该 evidence 不回写 observed semantic facts，且 Phase 2 仍须用 physical
instruction/lane evidence 验证编译产物。

## 7. 真实 H200 gate

环境：183 锁频 H200，TileLang 0.1.12 环境；TileOps source 固定为本轮扫描 workspace，并通过本地中转同步代码。

| Case | Coverage | 关键断言 |
|---|---|---|
| GEMM | complete | 1 contraction，strict round-trip |
| broadcast Add | complete | elementwise 保留 |
| GELU | partial | elementwise/value DAG 保留；1 个未知 expression call fail closed |
| single Sum | complete | 1 reduction |
| tiled Sum | complete | reduction + `Serial(2)` |
| RMSNorm | partial | reduction + elementwise chain；1 个未知 expression call fail closed |
| Softmax | partial | subtract+exp logical work = `16×1024=16384/CTA`；1 个未知 expression call |
| 1×1 Conv | partial | 1 contraction，不按 kernel family 分类；1 个未知 expression call |
| Dropout | complete | typed `tl.rng_init`、`tl.rng_rand_float` |
| FFT C2C | partial | 3 native regions、2 sync、1 zero-trip loop；13 个未知 expression calls |
| persistent Attention | complete | 3 persistent loops、1 producer/2 consumer symbolic intents、8 endpoint-proven carries、16 contractions/policies |

11 个 case 均满足：schema 1.23、strict codec round-trip、bundle validator、occurrence conservation，且
`physical_overlay=False`、`resolved_schedule=False`。

## 8. 回归结果

- Windows：`198 passed, 11 skipped, 38 subtests passed`；运行源码隔离 worker 时显式
  `PYTHONPATH=src;.`，与项目开发运行方式一致；
- 183 H200：`201 passed, 8 skipped, 38 subtests passed`；
- Phase 0/1 改动面 strict ruff：通过；
- Windows/183 `compileall src tests experiments`：通过；
- Phase 0 serialized fixture manifest：schema 1.23、所有 hash 与 strict decode/negative validation 通过；
- 11-case H200 gate 在 semantic registry 接管后重新全跑：全部通过。

部分 case 的 coverage 为 `partial`，原因是未知 expression call 现在按审计要求 fail closed；这些 case 仍满足 strict
round-trip、validator 和 occurrence conservation，且每个未知项均有 typed opaque fact 与 diagnostic，不是 silent drop。

## 9. 非阻断但必须保留的审计信息

1. 全仓使用更新版 ruff 扫描仍报告既有实验脚本/历史模块的 lint debt；本阶段没有机械重写这些不相关的脏工作树
   内容。Phase 1 改动面 lint 为零。
2. legacy MMA fields 只允许来自 exact lowering-policy evidence，不能作为 physical ground truth；Phase 2 必须验证该 evidence。
3. `tilelang_decoder.py` 和旧 decoder registry 仍作为 fixture/回归比较代码保留，但不在生产入口 import 或调用。
4. 当前 handler registry 的 built-ins 共六个：copy、tma_copy、fill、gemm、wgmma_gemm、reduce；新增 primitive
   semantic 可以注册独立 handler，普通 arithmetic/access/control 不需要逐 tile-op 注册。

## 10. Independent review gate

review 必须 failure-first 检查：

1. 是否确实只有一个 structural producer；
2. occurrence/fact/action 是否守恒，unknown 是否会 silent drop；
3. observed/derived/physical 边界是否被兼容投影污染；
4. 11 类真实 kernel 的断言是否足够证明 Phase 1 目标；
5. schema 1.17–1.23 amendments 是否必要，且旧版本拒绝策略是否明确；
6. handler registry 是否真的可扩展，而不是隐藏的 name switch；
7. scalar carry 的最近共同 loop 规则是否过度声明；
8. 旧公共入口和现有 TileSight graph/model 是否无回归。

若 review 为 FAIL，修复后必须重跑完整 gate，并开启全新独立 session 复审；只有明确 PASS 才进入 Phase 2。

## 11. Independent review 01：FAIL 与修复映射

首轮独立审计发现六类阻断问题，均不得通过弱化 gate 绕过：

1. 未处理 statement、未知 nested call、tile-op handler miss/exception 可能静默漏记；修复为 typed opaque、partial
   coverage 和稳定 diagnostic，并增加真实负例。
2. persistent-break predicate 被误作 work assignment，`set_max_nreg` 被误作 observed actor；修复为 exit condition
   与 work assignment 分离，actor 仅作为带 control/mode-expression 来源的 symbolic evidence。
3. carry 缺少 source/target endpoint proof；schema 1.23 增加端点字段和 validator，并以 loop 外 init、sibling
   loops、同名不同 buffer identity 的纯函数测试锁定边界。
4. legacy projector 猜测 MMA 字段；修复为 exact lowering-policy evidence 或显式 unresolved，后者不得进入 graph/model。
5. stable ID 依赖 preorder/duplicate 次序；去除 occurrence preorder，并将 literal 纳入 expression 身份；无关 preceding
   sibling 变形测试证明现有 GEMM primitive stable IDs 不漂移。
6. gate 只有“至少一个”等弱断言且缺少 schema 负例；补充 FFT/Attention exact counts、unknown/handler/policy
   负例和 schema 1.22 rejection fixture。

## 12. Independent review 02：FAIL 与第二轮修复

第二轮独立审计确认首轮 unknown、persistent/actor、MMA 与 schema blocker 已关闭，但发现四个新 blocker：

1. buffer 曾按 name/scope/shape/dtype 合并；现改为以 normalized storage-var identity 加 shape/stride/offset/scope/dtype
   建立 canonical storage-view identity。两个同显示名但不同 storage 的真实 TIR Buffer 必须形成不同 facts；同一 buffer
   的 FFI wrapper/TLOpBuilder view 则仍归一为同一 fact。
2. carry 曾把“同 loop 有读有写”直接当 distance-1；现要求首个 write 之前存在 live-in read，且之后存在 live-out
   write。loop 内 write-then-read 临时量明确不形成 carry，read-write/atomic 按 read→write event 展开。
3. stable ID 的 duplicate ordinal 曾是全局发现顺序；现为局部 occurrence anchor，anchor 由父 semantic anchor 与不含
   statement body 的局部结构身份构成，fact ordinal 仅在该 occurrence 内生效。GEMM 前插入真实 fill fact 后，既有
   copy/contraction stable IDs 不漂移。
4. 最终 gate 曾含 `>=1` 和错误的全 complete 表格；现冻结每个 fixture 的 coverage、operation/control/region/loop/
   access/diagnostic exact tuple，断言 physical/resolved 必为空、observed actor hints 必为空，并要求 partial case 的
   unknown expression、opaque operation 与 diagnostic 数量一一对应。

## 13. Independent review 03：PASS

第三个全新独立 session 对第二轮修复进行了 failure-first 复审，并明确给出 `PASS`。审阅者独立验证了：

1. 同显示名但不同 storage `Var` 的真实 TIR buffer 不会合并；同一 storage 的不同 wrapper/view 会归一；
2. carry 只在 `read -> write` 的跨迭代端点证据成立时生成，`write -> read` 不会误判；Attention 的 8 个 carry 全部满足端点约束；
3. 在真实 GEMM 前插入无关 `Evaluate` 或真实 fill sibling 后，既有 semantic stable ID 不漂移；
4. 11 个 H200 case 的 exact gate、unknown 守恒、schema 负例和 physical/resolved 空值约束全部成立；
5. Windows、183 H200、focused tests、ruff 与 compileall 均通过，且审阅 session 未修改仓库。

因此 Phase 1 关闭，可以在同一冻结的 schema 1.23 契约上进入 Phase 2。
