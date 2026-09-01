# W0/W1 Work facet 实施与 H200 验证报告

> 日期：2026-09-01  
> TileOps revision：`95ba6cae78856ec2f610535fde3d44df198d39e8`  
> 验证机器：183 锁频 H200  
> 机器可读结果：[tileops-work-facet-w0-w1-gate-summary.json](../manifests/tileops-work-facet-w0-w1-gate-summary.json)

## 1. 问题

旧路径把 compute 与 access 合成一个串行成功条件。pointwise 的表达式 Work
即使已经完整，只要某个地址映射无法证明 injective，整个 operation 就会变成
incomplete。反过来，如果简单忽略 access，直接访问 global/shared memory 的
operation 又会漏算 memory service。

W0 对真实 TileOps TIR 的审计结果是：138 个 readiness-partial class 中，93 个
出现 pointwise 地址投影失败；其中既有只访问 fragment/register 的安全解耦案例，
也有直接访问 global 或 shared memory 的案例。因此正确边界不是“是否忽略
access”，而是“被选中的 component 是否完整消费了该 operation 的全部 service”。

## 2. 最终合同

operation 的解释结果为：

```text
InterpretedWork
├── compute: WorkFacet[LogicalWorkSpec]
├── access: WorkFacet[AccessProjectionSet]
└── synchronization: WorkFacet[SynchronizationWork] | None
```

每个 facet 独立保存 status、value、evidence 和 diagnostics。`AccessProjectionSet`
即使无法证明 exact bytes，也保留 `access_scopes` 和 `unproved_access_ids`；
`has_global_access` 只是由 `access_scopes` 派生的只读属性。

phase 到 component 的接口不再传递一个 facet 名字集合，而是传递：

```text
PhaseWorkProjection
├── canonical compute Work
└── all guarded InterpretedWork alternatives
```

因此 component acceptance、calibration key 和审计证据使用同一套事实。guarded
phase 只有在每个 alternative 都满足 required facet 时才可被选择。

## 3. Access-service 闭包

`WorkComponentDescriptor` 同时声明：

- `required_facets`：必须 exact/complete 的 facet；
- `consumed_access_scopes`：该 component 自身已经建模的 address-space service；
- `facet_calibration_key_fields`：必须从 facet 值投影到 calibration key 的字段。

内置边界为：

| component | 可消费的 access scope | 说明 |
|---|---|---|
| copy/TMA | global/shared/dynamic_shared/local/fragment | exact access；bytes/scope 直接来自 access facet |
| contraction | shared/dynamic_shared/local/fragment | WGMMA/MMA operand service 属于 contraction primitive |
| pointwise CUDA/SFU | local/fragment/scalar_state | direct global/SMEM 未建模，必须拒绝 |
| reduction | shared/dynamic_shared/local/fragment | 只覆盖当前 reduction primitive 合同 |

`scalar_state` 表示循环或控制状态，不是独立 memory service。direct-global
contraction/reduction、direct-SMEM pointwise 和未知 scope 都由同一个闭包规则拒绝，
没有 kernel-family 特例。

transfer 的 request/read/write bytes 与 source/target scope 只在
`AccessProjectionSet` 中形成事实；component 从该 facet 生成 calibration key。
`LogicalWorkSpec.bytes` 目前作为 TileSight Work ABI 的严格一致性镜像保留，若与
access request 不同则 fail-closed。

## 4. 其他边界加固

- 定义了 typed `SynchronizationWork`；在正式 synchronization cost projection
  与 component 实现完成前，任何出现的 synchronization facet 都会 fail-closed，
  descriptor 也不得伪声明已经消费；
- atomic 不再复用 copy interpreter/component；在正式 atomic workload 与
  calibration 完成前返回 `DAG_WORK_ATOMIC_COMPONENT_UNAVAILABLE`；
- exact `AccessProjectionSet` 验证 scopes 和 byte totals 必须与 footprints 一致；
- official TileSight `Work.attrs` 由 `CostBindingDescriptor` 投影 facet-derived key，
  不重新读取或复制 semantic attrs；
- scanner 保存 operation 级 `work_facet_audit`，包含 status、value、evidence ID、
  diagnostic code 和 unresolved access ID；gate 直接消费这些字段。

## 5. 回归与反例

新增的长期合同测试覆盖：

1. transfer Work/access 数量不一致必须拒绝；
2. direct-SMEM pointwise 不得被 CUDA/SFU component 静默接收；
3. direct-global contraction/reduction 不得绕过 access-service 闭包；
4. guarded alternatives 的 required facet 取交集；
5. incomplete access facet 的 public codec round-trip 与篡改拒绝；
6. complete synchronization facet；
7. atomic 不得归入 copy；
8. gate 必须读取直接 facet evidence，而非从日志文本推断。

本地完整回归：`551 passed, 71 skipped, 1 个既有 PytestCollectionWarning，230 subtests passed`。

H200 Stage 6 官方调用回归：`10 passed, 5 subtests passed`。其中 GEMM 与
persistent Attention 继续通过 official TileSight DAG 路径；含未建模 direct-SMEM
pointwise service 的 reduce/Conv2d1x1 被有理由地降为 not-ready。

## 6. 全仓 gate

全仓 gate 固定比较同一组 191 个真实 kernel class，并验证：

- class 集合完全一致；
- 没有新增 entry/semantic hard failure；
- 93 个原地址问题都有直接 access-facet evidence；
- readiness relief 不包含未建模 service；
- component gap、新增 partial 和 latency withdrawal 都落在
  `unmodeled_access_service` 集合内；
- 新 latency 不得包含未建模 service。

原始 observation 体积较大，不进入仓库。tracked summary 保存输入文件名、SHA-256、
完整关键集合、facet evidence 与所有 invariant。

最终 H200 结果：`191 passed, 17 warnings`。

独立审计后的最终加固还冻结了三项后置条件：phase canonical Work 必须与每个
guarded compute alternative 等价；不完整 access 必须保留显式 scope 与
unproved access ID；TileSight assembly 必须核对 kind/FLOPs/bytes 身份字段。
transfer 的 source/target scope 按 read/write access kind 推导，不依赖
footprint 顺序。扫描 gate 的 access-service policy 直接从内置 component registry
导出，不再维护第二份规则表。

| 指标 | W0 | W1 hardened |
|---|---:|---:|
| observed classes | 191 | 191 |
| readiness partial | 138 | 113 |
| address-affected classes | 93 | 93（直接 facet evidence 全保留） |
| component unregistered | — | 45 |
| latency classes | 6 | 1 |

36 个只含已消费 local/fragment service 的 class 解除误阻塞；11 个此前误判为 ready
的 class 因未建模 global/SMEM service 被主动降级。唯一保留的全仓 numeric anchor 是
`GQAFwdWsPersistentCausalKernel`。BMM、Conv2d1x1、BitwiseNot、GroupedGEMM 和
CBProducer 的旧 latency 均被撤回；它们不是数值回归，而是旧 service closure 不成立。

## 7. 后续边界

W2 处理 canonical expression semantics 与 Work taxonomy；W3 处理统一 symbolic
binding。direct-global/SMEM composite component 必须拥有正式 memory cost、
calibration 和 TileSight resource binding，不能为了恢复旧 latency 临时注册空壳。

## 8. 独立审计结论

两轮相互独立的只读审计均以反例和后置条件为准。第一轮发现并推动修复了
canonical/facet 漂移、incomplete access 绕过、transfer 方向及 provenance 问题；
第二轮继续收紧 synchronization 与 TileSight Work identity assembly 边界。最终审计
结论为 `CODE PASS`，未发现阻断、高或中等级问题。
