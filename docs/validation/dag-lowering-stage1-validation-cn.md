# DAG Lowering Stage 1 验证记录

> 日期：2026-08-31
>
> 环境：183 H200，GPU 7，Python 3.12.13
>
> 实现 revision：`db3caf3ee8cfc69366ad09d1c9c14228c93f0079`（clean checkout）
>
> 独立审查：`CODE PASS`
> 范围：SemanticExtractor 与 unknown extern 边界；不包含 Work、拓扑或数值建模

## 1. 本阶段完成的语义合同

Stage 1 只读取 concrete semantic TIR 与 census，输出
`SemanticProgramTree` 所属事实。它不读取 generated CUDA、binary metadata、旧
primitive graph，也不生成 `PhysicalExecutionOverlay` 或
`ResolvedScheduleGraph`。

本阶段加固了以下内容：

- statement/expression 位置的未注册 extern 都保存为 opaque operation；
- 保存 extern operator、callee symbol、typed scalar argument、Buffer 与
  BufferRegion fact reference；TileLang 用 `tl.tileop.region` 传递的区域也按同一
  typed argument 合同保存；
- 未知 side effect 用 unknown region 建立保守调度边界，并继续解析其后的语句；
- `audit` 与 `strict` 共享同一份 evidence-rich semantic result；strict wrapper 的
  `AnalysisIncompleteError` 属于 Stage 2，不由 extractor 提前丢弃结果；
- 每个 census occurrence 恰有一个 disposition；codec round-trip 不改变 facts
  digest；
- launch grid/block 与 scheduler annotation（包括
  `threadblock_swizzle_pattern` 的 `tvm_tuple` 表达式）保真。

## 2. 五类真实 anchor 的结论

[五类 anchor gate](../../artifacts/dag-lowering-stage1-semantic-gate-h200.json)
在 H200 上从 manifest 的 factory 和 `get_tir` 参数重新构建 PrimFunc，结果为
`pass`：

| anchor | semantic coverage | census/disposition | launch block | launch grid |
|---|---:|---:|---:|---:|
| GEMM | complete | 139 / 139 | 128 | 8×8×1 |
| persistent attention | complete | 2203 / 2203 | 384 | 132×1×1 |
| reduce | complete | 89 / 89 | 128 | 512×1×1 |
| conv1x1 | complete | 162 / 162 | 128 | 32×4×1 |
| FFT | complete | 948 / 948 | 512 | 1×1024×1 |

物理审计还纠正了旧预期：固定 FFT anchor 中没有 unresolved extern；两处
`tirx.tvm_storage_sync` 已被解码为 sync control fact。bitwise、shift、sin/cos
是纯表达式调用，因而不应被当成 opaque operation。FFT 仍保持
`work=opaque/topology=partial/model_request=not_requested`，原因是后续
workload/topology component 尚未注册，而不是 semantic facts 缺失。

## 3. unknown extern 与边界验证

[Stage 1 tests](../../artifacts/dag-lowering-stage1-tests-h200.txt) 为
`26 passed / 1 skipped / 9 subtests passed`。其中 synthetic statement/expression extern
验证：

- audit/strict 均保存 callee 与参数事实；立即数同时保留 literal 与带 dtype 的
  expression fact 引用，不会把相同值的 `int32/int64` 或 `float32/float64` 混同；
- operation side effect 与访问区域均为 unknown；
- 稳定 diagnostic 为 `VNEXT_EXTERNAL_CALL_UNREGISTERED`；
- extern 后的 BufferStore 仍被解码；
- semantic-only public entry 在 mock guard 下没有调用 legacy graph、primitive
  graph 或 CUDA physical extractor。

旧 Phase-1 入口也使用 pinned TileOps 当前公开类名重新运行：
[Conv](../../artifacts/dag-lowering-stage1-legacy-conv-gate-h200.json)、
[FFT](../../artifacts/dag-lowering-stage1-legacy-fft-gate-h200.json) 与
[Dropout](../../artifacts/dag-lowering-stage1-legacy-dropout-gate-h200.json)
均通过 strict round-trip。这里的“legacy”只表示回归 gate 名称；新 Stage 1
producer 不消费其 graph 或 artifact。

修改后的 manifest 还重新通过了 Stage 0 的
[identity/environment checker](../../artifacts/dag-lowering-stage1-anchor-check-h200.json)
与 [public routing checker](../../artifacts/dag-lowering-stage1-routing-check-h200.json)，
两者状态均为 `pass`。前者记录 adapter、TileOps、TileLang 与 TileSight 全部
`tracked_clean=true`、`runtime_source_clean=true`，未使用 dirty override。

## 4. 全量非回归

[H200 full suite](../../artifacts/dag-lowering-stage1-full-suite-h200.txt) 结果为
`435 passed / 2 failed / 7 skipped / 122 subtests passed`。两个失败均为 Stage 0
已经记录的既有问题：Python 3.12 缺少测试使用的 `assertEndsWith`，以及跨平台
换行导致 vNext Phase-0 fixture byte digest 不同。本阶段修正了 pinned TileOps
公开 API 漂移，因此 Stage 0 的第三个既有失败（旧 `DropoutFwdOp` 名称）不再
出现；没有新增失败。

## 5. 尚未声称完成的内容

Stage 1 不产生 Work、phase、dependency、periodic region、TileSight request 或
Timing。`strict` 的外层异常携带、readiness 状态优先级与 serialization 合同在
Stage 2 实现；五类 anchor 的结构推导从 Stage 3 开始。
