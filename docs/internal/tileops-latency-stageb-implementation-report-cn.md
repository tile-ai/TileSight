# TileOps latency coverage Stage B 实施报告

> 日期：2026-09-02  
> 状态：生产 extractor 合流完成；fresh capture 与 closure gate 已通过  
> 上游：Stage 0 + Stage F latest universe  
> Stage B payload：`6871884f3db0f81b0658290a51b73e428c4bd4ecd5220bdc1809a48f51f6f8ca`

## 1. 阶段边界

Stage B 只关闭当前单-kernel TileOps universe 的 call semantic 与 request membership：

1. 对 Stage 0 + Stage F 的全部 1334 个 call occurrence 建立 versioned semantic descriptor 解析；
2. 生产 extractor 直接使用同一 registry，使 fresh capture 中全部 call 已是 exact semantic/effect/work category；
3. 对 atomic call 显式产生 access supersession，不静默修改冻结事实；
4. 用 semantic tree 与 cost-free structural projection 建立 full-native/periodic request 的 call membership；
5. 不选择 TileSight component，不绑定 calibration，不计算 latency，也不修改 Stage F 冻结 extractor。

Stage B 没有按 kernel 名称或 kernel family 添加分支。10 个已审阅 multi-launch request 仍保持 typed unsupported，留在全量 request inventory 中；`BmmFp8Kernel` 的外部 TileLang lowering failure不在本阶段重新分类。

## 2. Call semantic registry

新增 `call_semantics.py`，descriptor 冻结以下事实：

- canonical operator/callee identity；
- matcher、effect projector、histogram projector 的实现 ID/version；
- signature、argument role、result-use 与 result semantics contract；
- semantic disposition、effect set、semantic/work/category；
- 只有真正已审阅的 extern 才允许携带 `ExternBoundaryReview`。

Registry 与注册顺序无关。零匹配保持 unresolved；唯一匹配产生 exact normalized call；重叠匹配稳定失败为 `DAG_CALL_SEMANTIC_AMBIGUOUS`。当前 registry 有 67 个 descriptor；reviewed matcher catalog 保存 54 个已观测 surface 的 209 个 canonical signature/argument-role/result-use context，并覆盖 latest universe。新增 intrinsic 或同名新签名时必须增加 reviewed context 与测试，不能由 unknown fallback 猜语义。

同一个 registry snapshot 还机械包含每个 descriptor 的 maintainability impact。中央 catalog 的 `impact_for_call_surface()` 可查询：

```text
call surface
  → canonical Work kind
  → registered Work component schema，或 typed unbound gap
  → registered calibration model contract，或同一 typed gap
  → permanent contract tests
```

该链只用于 completeness 与升级影响分析，不参与 production routing。component 不是手写猜测：它从 `builtin_work_component_registry()` 的真实 descriptor 投影，calibration contract 从正式 cost resolver 的 Work-kind/model-kind registry 投影。当前 67 个 surface 中 44 个具有真实绑定；23 个 atomic/control/synchronization surface 暂无独立 Work component，明确报告 `WORK_COMPONENT_NOT_REGISTERED`，不伪造 calibration 关系。

Stage B registry 已成为生产 semantic fact 的唯一来源，因此 fresh capture 的 1334 项 source/latest call 均为 `retained` 且 payload 相同；Stage B 不再承担离线 opaque→exact 改写。原始与规范化 semantic payload、descriptor digest 和 evidence digest 仍保存在 `CallClosureRecord` 中，用于升级审计和防止两条语义路径再次漂移。

## 3. Call 与 tree/schedule 的关系

Call membership 使用两条互补且通用的证据链：

1. 有结果消费者的 call：expression closure → consumer operation IDs；
2. standalone sync/control call：call source preorder occurrence → 最深 enclosing semantic region。

第二条路径只消费 semantic facts。Semantic region 是连续的 preorder 子树；多个 wrapper region 可以共享同一开始位置。若每个 sibling 都有可区分 descendant，则以区间恢复 source region；若某个 sibling 没有结构证据却可能含 direct call，归属不可证明并 fail-closed，不会静默落入相邻 arm。它不重读 Python 源码，不解析 CUDA/SASS，也不依赖 kernel 类别。具有 operation/control consumer 的 call 直接使用 consumer region 或多个 consumer 的 lowest common ancestor，不依赖这条 preorder fallback。

Capture 通过 `SemanticStructuralDeriver` 从同一 semantic tree 产生 cost-free `StructuralProjection`。Periodic selector 的成员关系为：

```text
schedule region
  → descendant phases / source semantic regions
  → operation consumers OR enclosing semantic region
  → guarded call occurrences
```

两个 persistent-attention periodic request 各包含 58 个 call：26 个 operation-consumed call 和 32 个 standalone sync/control call。region fallback 只允许无 operation consumer 的 call 使用，因而不会把有 consumer、但 consumer 位于 periodic selector 外部的 call 错纳入。membership reason 对每个成员都是显式且可审计的。

## 4. Access effect

10 个 atomic call 的首个 address argument 都唯一闭合到一个 raw read access。Stage B 产生 typed replacement：

```text
raw read access
  → atomic read/write effect
  → DerivedAccessRecord
```

replacement 保持同一 `CompiledKernelKey`，并绑定 source call occurrence、operation、rule 与 evidence digest。最终 access universe 仍为 3473 项：10 项 source access 被替换，未发生无理由新增或消失。

## 5. Fresh capture 与 manifest

183 锁频 H200 环境中运行两次独立进程，每次对 163 个 concrete kernel 重新 materialize 唯一 PrimFunc；adapter 使用 `ir_only=True`，不 launch CUDA kernel。

- primary：163 passed，raw byte digest `df25300a006d53cafd570928cc69b71d18be36a094e14eae84c1c05fe843e0e3`
- repeat：163 passed，raw byte digest `19c8991cccd872f30074c7754c32efcc3a178c9720baaa6b392f1c373a4d2c33`
- shared contract projection：`d91312a7be5adcef2a9c9088aadb79cc10a31210a11e00378a663f85021dd08b`
- registry snapshot：`26ec485454152fdb37b5a9d6631542a5f0710748ac9f3f4e2a012c340106cd08`
- extern boundary catalog：`6003ca0870838357180741b8c32ffa2ff39c3f1f7d96703adbef08030eefb7b1`
- frozen producer closure：134 个 Python/tool source files

两份 raw bytes 因 TVM process-local 字段不同而不同，但 Stage B 实际解释的完整 projection 相同。每条 capture record 及 projection 顶层都绑定 Stage 0/F payload digest。Builder 与 decoder 共享同一个中央 projector；decoder 会从嵌入 projection、当前 registry、完整 adapter Python producer closure 和上游 typed manifests 重建 closure，不能信任手写汇总计数。

Manifest：[tileops-latency-stageb-closure.json](../manifests/tileops-latency-stageb-closure.json)

## 6. 结果

| 项目 | 数量 |
|---|---:|
| compiled kernels | 163 |
| source/latest call occurrences | 1334 / 1334 |
| fresh capture 中 offline semantic rewrite | 0 |
| source/latest access occurrences | 3473 / 3473 |
| atomic derived access replacements | 10 |
| product + periodic requests | 165 |
| target-supported requests | 155 |
| reviewed multi-launch unsupported | 10 |
| reviewed true-extern unsupported | 0 |
| reviewed matcher contexts | 209（54 个 observed surfaces） |
| periodic requests | 2（各 58 个 call：26 operation + 32 standalone） |

## 7. Gate 结果

本地：

- Ruff format/check：通过；
- Stage B manifest rebuild/verify：通过；
- Stage B contract：`26 passed, 4 subtests passed`；
- 最终修订后全量：`645 passed, 72 skipped, 251 subtests passed`；
- fresh wheel：构建通过，确认包含 `call_match_catalog.py`、`call_semantics.py`、`coverage_stageb.py` 与中央 catalog query。

183 H200 环境：

- fresh semantic/structural capture：两次均 `163 passed`；
- manifest replay/verify：通过，payload digest 与本地一致；
- Stage B manifest replay/verify：通过，payload `193cbe73…fd9fed1` 与本地一致；
- Stage B contract：`26 passed, 4 subtests passed`。

## 8. 独立审阅重点

1. descriptor 是否只承担 semantic/work category，而没有越权选择 component/cost；
2. registry 的零/唯一/多匹配以及 extern review 后置条件是否 fail closed；
3. source preorder → semantic region 的关系是否对 standalone call 足够且没有 kernel 特例；
4. periodic selector 是否同时覆盖 operation-consumed 与 call-local/control occurrence；
5. atomic access replacement 与 source/latest universe 是否严格守恒；
6. capture、registry、完整 producer source closure 与上游 manifest 是否都由 replay 后置条件约束；
7. surface→Work→component→calibration→test 反向链是否仅用于维护性查询而未进入 production routing；
8. equal-preorder sibling 证据不足时是否稳定 fail-closed。
