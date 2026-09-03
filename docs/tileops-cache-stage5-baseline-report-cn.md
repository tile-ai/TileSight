# Stage 5 TileOps 全仓缓存分析基线报告

> 状态：独立审阅已通过（REPORT PASS）
>
> 扫描日期：2026-09-02
>
> 本报告只记录基线事实和候选处理顺序。在本轮扫描结果冻结前，没有修改 semantic、schedule、cost、cache projection 或 TileSight 调用逻辑，也没有按 kernel 名称增加特殊分支。

## 1. 结论

这次扫描已经回答了 Stage 5 最核心的两个数量问题：

| 统计对象 | 数量 | 说明 |
|---|---:|---|
| 官方 concrete specialization | 191 | 每个已观察到的 kernel class 选择一个官方测试参数 |
| 能由正式入口输出 latency 的 kernel class | 132 | 分母不是 Op 数，也没有把 native/periodic request 重复算成多个 kernel |
| latency 中实际使用 cache/shared 分层成本的 kernel class | 115 | 占 132 个 latency class 的 87.12% |
| 能输出 latency 的 numeric request | 136 | request 级分母 |
| latency 中实际使用 cache/shared 分层成本的 request | 117 | 占 136 个 latency request 的 86.03% |

因此，当前 cache 模块已经能通过正式用户入口参与大多数现有 latency 结果，但 Stage 5 还不能宣告完成：

- 7 个 kernel 在 60 秒的单例分析预算内没有完成；其中 5 个在接入 cache 前能够输出 latency，所以目前还不能证明原有 137 个 latency class 全部保持可用；
- 19 个 request、涉及 18 个 latency class，明确返回 `cache_fallback`；其中 17 个 class 的所有 latency request 都没有消费 cache cost，`GemmKernel` 则同时拥有 approximate native request 和 fallback periodic request；
- 125 个可用 cache 结果全部是 `cache_approximate`，没有 `cache_complete`；
- 每一个可用 cache request 都至少产生一条低于默认 L2 命中率阈值的 finding，当前问题报告缺少区分度；
- TileSight evidence 中的 revision 是 `package:unknown`，不能单靠公开结果还原具体 TileSight 源码版本。

这些问题需要先由独立审阅确认责任边界和修改顺序，再进行系统修改。

## 2. 扫描范围和方法

### 2.1 冻结输入

- adapter 基线：`252462b147dbcbaf04b16e41fd2724a49dea7a59`；
- TileOps：`95ba6cae78856ec2f610535fde3d44df198d39e8`；
- GPU：183 服务器 GPU0，NVIDIA H200；
- 扫描期间时钟：SM 1500 MHz，HBM 3201 MHz；
- 样本清单：[tileops-kernel-dispatch-reconciliation-stage7.json](manifests/tileops-kernel-dispatch-reconciliation-stage7.json)；
- 每个 kernel class 只使用一个官方 concrete specialization；这不是全部 shape、dtype 和调度参数的穷举。

### 2.2 调用路径

每个官方测试运行到第一次真实 `Kernel.__call__` 边界后停止原 kernel 执行，并调用正式 profiling 入口：

```text
官方 TileOps test
→ 第一个真实 TileOps kernel 边界
→ TileOpsEntryProvider
→ profile_tilelang_kernel(..., ir_only=False)
→ semantic / physical / schedule / cost
→ TileSight numeric result
→ NumericRequestResult.memory_analysis
```

扫描器只读取公开 `NumericRequestResult.memory_analysis`，没有读取 cache provider、cost oracle 或 TileSight 内部对象。

### 2.3 两次运行

第一次运行沿用旧扫描器的单进程、无单例超时方式。第一个 `SparseMlaKernel` 连续分析 15 分钟仍未结束，且旧扫描器只有 session 结束时才写结果。该运行被 SIGINT 正常终止，并保存中断证据。

第二次运行增加扫描器级别的 60 秒单测试隔离。超时被记为 `profile_timeout`，随后继续扫描其他 kernel。它不被改写成 cache fallback，也不会修改产品支持判断。

最终结果：

```text
191 passed, 17 warnings in 1116.97s (18:36)
```

这里的 `passed` 表示 191 个 census 单元都得到明确 disposition；不表示每个 kernel 都输出了 latency。

## 3. 证据文件

| 文件 | SHA-256 | 内容 |
|---|---|---|
| [baseline-observation.json.gz](../artifacts/tileops-cache-stage5/baseline-observation.json.gz) | `87e7420e19a2d624c510c343ce76619b7e80cb9db45cb254c95db7e547ed94c7` | 25 MiB 原始 observation 的压缩版本；未压缩内容 digest 为 `4a481ab791c96a80ae4aa8ca0012431d1543ee2640c5c8a6776d79279e5bed1a` |
| [interrupted-observation.json.gz](../artifacts/tileops-cache-stage5/interrupted-observation.json.gz) | `2daf335f8ab5f0aaa467de245e06d43e31715431c42bfc19b8451073d41bde4f` | 第一次无界运行被中断后写出的证据 |
| [tileops-cache-stage5-baseline-summary.json](manifests/tileops-cache-stage5-baseline-summary.json) | `36df8e50513954dbb140b74d67166ad5609a6de112ec133f80c7e062aee9903a` | kernel/request 两套分母、每个样本的状态、原因和证据计数 |

结构化汇总没有发现公开合同错误：`contract_errors = {}`。

## 4. 状态分布

### 4.1 kernel 入口和最终状态

| 状态 | 数量 |
|---|---:|
| `profiled` | 165 |
| `builder_unavailable` | 19 |
| `profile_timeout` | 7 |
| 最终 `complete` | 124 |
| 最终 `partial` | 41 |
| 未进入 profiling | 26 |

165 个完成 profiling 的 class 中，132 个输出 latency，33 个没有输出 latency。

### 4.2 cache request

| cache 状态 | request 数量 | 是否进入相应 cost |
|---|---:|---|
| `cache_complete` | 0 | 是 |
| `cache_approximate` | 125 | 是，且公开近似条件 |
| `cache_fallback` | 19 | 否；保留原有 latency cost 路径 |
| `cache_failed` | 0 | 否 |

125 个 approximate request 中：

- 117 个自身输出了 latency；
- 8 个 cache cost 已准备好，但该 periodic request 因其他 cost 或 TileSight numeric 阶段失败而没有输出 latency；
- 28 个 request 带 shared-memory phase evidence，涉及 27 个 kernel class 和 68 个 shared-memory phase；
- 公开 evidence digest、phase binding、access demand 和 capacity provenance 均通过汇总器的后置条件检查。

### 4.3 近似条件

所有 125 个可用 cache request 都声明：

- 普通 global LD/ST 按理想合并访存服务计算；
- transaction 按理想 128-byte 对齐计算。

此外：

| 近似条件 | request 数量 |
|---|---:|
| semantic tree 没保留 block axis，使用 concrete launch 的 work-grid axis | 36 |
| 非 panel traversal 使用确定性的 row-major 顺序 | 6 |
| access allocation 没有有效 associativity domain，因此省略 L1.5 SDCM | 5 |
| shared-memory bank 按无冲突计算 | 28 |

请求级状态采用“只要任一被计入的 access 是 approximate，则整个 request 是 approximate”的保守规则。因此没有 complete 并不等于 TileSight cache 调用失败。

## 5. 问题清单

### S5-01：旧扫描器会被一个大型 kernel 阻塞

第一次运行在首个 `SparseMlaKernel` 上超过 15 分钟，且没有中间 checkpoint。它会让后续 190 个 kernel 完全不可见。

当前基线使用 60 秒单测试隔离完成普查，但这只是扫描基础设施的故障隔离，不是 adapter 的性能修复。后续应把每个 kernel 的开始、结束、用时和 timeout 写入稳定的 scan contract，并支持 checkpoint 后继续运行。

### S5-02：7 个 kernel 超过 60 秒分析预算

| kernel | 接入 cache 前是否属于 137 个 latency class |
|---|---|
| `attention.deepseek_dsa_decode.SparseMlaKernel` | 否 |
| `attention.gqa_fwd_ws.GQAFwdWsPersistentCausalKernel` | 是 |
| `convolution.Conv1dKernel` | 否 |
| `convolution.Conv2dKernel` | 是 |
| `convolution.Conv3dKernel` | 是 |
| `gemm_w4a16.GemmW4A16Kernel` | 是 |
| `gemm_w4a16_decode.GemmW4A16DecodeKernel` | 是 |

因此当前 132 与历史 137 的差值恰好是后五个 timeout，不能据此宣称 latency 回归，也不能宣称保持不变。审阅通过后，应先用更长但有限的预算单独重放这 5 个样本，并记录各阶段耗时；在取得证据前不修改产品逻辑。

### S5-03：19 个 kernel 没有进入单 PrimFunc 扫描，但原因分为三类

这 19 个 class 在正式 adapter 入口之前停止，不能计作 cache 或 TileSight 失败。不过旧 disposition `builder_unavailable` 把三类边界混在了一起。

11 个 `opaque` 才是没有恢复出可分析入口的 TileOps entry/materialization 问题：

```text
attention.deepseek_nsa_cmp_fwd.NSACmpFwdVarlenKernel
attention.deepseek_nsa_fwd.NSAFwdVarlenKernel
attention.deepseek_nsa_topk.NSATopkVarlenKernel
attention.gqa_decode_bs1.GQADecodeBs1Kernel
attention.gqa_decode_bs1_paged.GQADecodePagedBs1Kernel
attention.gqa_fwd.GQAPrefillPagedWithFP8KVCacheFwdKernel
attention.gqa_fwd.GQAPrefillPagedWithKVCacheFwdKernel
attention.gqa_fwd_fp8.GQAFwdFP8Fa3ContractPtxAccBN224WsTmaVKernel
attention.gqa_prefill_varlen_fwd.GQAPrefillVarlenFwdKernel
moe.moe_grouped_gemm_persistent_3wg_fused_act.MoeGroupedGemmPersistent3WGFusedActKernel
norm.rms_norm.RMSNormKernel
```

2 个 `multi_separable` 已经被 entry provider 正确识别为可分离多入口：

```text
gla.gla_fwd.GLAFwdKernel
moe.permute_nopad.MoePermuteNopadKernel
```

6 个 `multi_inseparable` 已经被正确识别为不可直接拆分的多入口：

```text
deltanet.deltanet_fwd.DeltaNetFwdKernel
gated_deltanet.gated_deltanet_fwd.GatedDeltaNetFwdKernel
gated_deltanet.gated_deltanet_prefill.GatedDeltaNetPrefillFwdKernel
moe.moe_grouped_gemm_nopad.MoeGroupedGemmNopadKernel
moe.moe_grouped_gemm_separate_act.MoeGroupedGemmSeparateActKernel
moe.shared_expert_mlp.SharedExpertMLPKernel
```

后 8 个不是 builder 缺失，而是明确超出本轮“单 PrimFunc、单 kernel”范围。它们不应被规划成 `TileOpsEntryProvider` 修复任务。只有前 11 个 opaque entry 继续进入入口接入工作；三类都不允许在 cache projection 中增加旁路。

### S5-04：33 个已 profiling kernel 仍没有 latency

这是 cache 接入之前就存在的通用 DAG/成本覆盖缺口。diagnostic 的 kernel incidence 可以重叠，主要分布为：

| diagnostic | kernel 数量 |
|---|---:|
| multiple launch domain/workload 尚未组装 | 10 |
| phase work 不完整 | 18 |
| structural proof 不完整 | 13 |
| pointwise workload 仍是 symbolic | 9 |
| access order 未解析 | 7 |
| expression/atomic/component 等较小缺口 | 1–5 |

此外有一个 `BmmFp8Kernel` 编译失败。Stage 5 cache 修改不应顺便修这些问题；本报告只保留它们，以免把“没有 latency”误报成 cache fallback。

### S5-05：19 个 latency request 发生 cache fallback

19 个 request 涉及 18 个 class，全部使用同一个稳定 reason code：

```text
CACHE_PROJECTION_INSUFFICIENT_EVIDENCE
one or more selected regions cannot be represented by the cache model
```

涉及的 class 为：

```text
attention.gqa_dense_prefill.GQAPrefillDenseFwdKernel
deltanet_recurrence.DeltaNetDecodeFP32Kernel
deltanet_recurrence.DeltaNetDecodeKernel
elementwise.AlibiFwdKernel
elementwise.MaskedFillTensorValueFwdKernel
elementwise.SinusoidalFwdKernel
engram.engram_decode.EngramDecodeKernel
gated_deltanet_recurrence.GatedDeltaNetDecodeFP32Kernel
gated_deltanet_recurrence.GatedDeltaNetDecodeKernel
gemm.GemmKernel
gla_recurrence.GLADecodeFP32Kernel
gla_recurrence.GLADecodeKernel
grouped_gemm.grouped_gemm.GroupedGemmKernel
mamba.ssd_chunk_state.SSDChunkStateFwdKernel
moe.permute_align.MoePermuteAlignKernel
norm.batch_norm.BatchNormBwdKernel
norm.batch_norm.BatchNormFwdInferKernel
norm.batch_norm.BatchNormFwdTrainKernel
```

这个 reason 足以安全 fallback，但不足以指导系统修改。下一步不应按这 18 个名称逐个修；应先让 cache projector 返回结构化 blocker，例如“哪个 selected region、哪项 access/traversal/loop 属性无法表达”，再按 blocker 类型扩展通用投影规则。

### S5-06：可用结果全部是 approximate

125 个 cache 成功 request 全部因普通 LD/ST 合并访存和 128-byte 对齐假设而成为 approximate。这可能是当前模型边界的正确表达，也可能说明状态粒度过粗。

需要审阅者明确：

- request 状态是否继续采用最保守聚合；
- 是否需要同时报告每个 access 的 complete/approximate，而不改变 request 总状态；
- 对显式 TMA + 普通 output store 的混合 workload，整体 approximate 是否符合用户预期。

在该语义没有被审定前，不应为了产生 `cache_complete` 数字而放宽状态。

### S5-07：默认 cache finding 缺少区分度

125 个可用 request 全部至少有一个 access 的 L2 hit rate 低于默认阈值 0.5：

- `predicted_issue` finding：460 条；
- `not_detected` finding：33 条；
- 含至少一条 `predicted_issue` 的 request：125/125。

这不代表 hit-rate 数值一定错误。原因是 finding 同时覆盖 aggregate 和每个 access，streaming output/store 很容易自然低于阈值。但如果每个可分析 kernel 都报告问题，该 finding 对用户几乎没有筛选作用。

审阅时需要决定报告语义：继续严格执行“任一 access 未过线即报告”，还是把 aggregate、input reuse 和不可复用 streaming access 分栏呈现。模型数值本身不应在这个决策中被修改。

### S5-08：TileSight revision 不能从公开 evidence 还原

所有可用 hierarchy evidence 的 `tilesight_revision` 都是：

```text
package:unknown
```

原因是本次使用本地中转的 TileSight source tree，而不是带 package metadata 的安装。evidence digest 仍然可验证内容，但不能唯一绑定 TileSight 源码版本。正式扫描必须由入口显式注入 TileSight source revision 或 source digest，不能依赖 `importlib.metadata` 猜测。

### S5-09：cache ready 不等于最终 latency ready

以下 8 个 periodic request 已得到 `cache_approximate`，但最终 numeric request 因其他成本或 TileSight 调用失败而没有 latency：

```text
DeltaNetDecodeFP32Kernel
DeltaNetDecodeKernel
GatedDeltaNetDecodeFP32Kernel
GatedDeltaNetDecodeKernel
GLADecodeFP32Kernel
GLADecodeKernel
GroupedGemmKernel
SSDChunkStateFwdKernel
```

因此 Stage 5 的成功分母必须继续限定为“自身已有 latency 的 request/class”，不能用所有 `cache_approximate` 数量替代。

### S5-10：当前扫描产物足以形成基线，但还不是正式发布 gate

独立审阅确认 191 条 observation 与 reconciliation 中的 191 个唯一 kernel class、191 个唯一 test 完全一致；当前统计没有因此失真。但扫描器和汇总器尚未把这些条件全部变成 fail-closed 合同：

- timeout 目前依靠 pytest 异常消息包含 `Timeout` 分类，应该改成稳定的 typed disposition 并补测试；
- 7 个 timeout 和 19 个未进入 profiling 的记录都丢失了 concrete specialization，违反 Stage 5 保存 specialization 的要求；
- 汇总器只检查 `pytest_exitstatus == 0`，还没有自动拒绝缺失、重复、额外 class/test 或非法 disposition；
- 即使汇总得到 `contract_errors`，工具目前仍会成功退出；正式 gate 必须 fail-closed；
- adapter revision 被汇总器硬编码为 `252462b...`，而不是来自受校验的 environment manifest；
- compact summary 只有 access 数量和 digest，没有 Stage 5 所需的 semantic access ID、phase、placement、occurrence scope 和 traversal provenance 表；
- “fallback 后保持旧 latency payload kind”目前由人工对照历史 manifest 验证，没有自动 gate；
- shared row 有 digest 的正向检查已经存在，但尚未反向证明“所有涉及 shared 的 phase 都有对应 shared row”。

这些都属于扫描/发布合同加固，不要求重新运行现有 observation 才能确认本报告数字。正式基线必须在它们实现后重新扫描。

## 6. 已验证的正面结果

- 191 个 census 单元全部有明确 disposition；
- 没有 `cache_failed`；
- 公开 memory-analysis 合同没有发现后置条件错误；
- 18 个含 fallback request 的 latency class 仍返回 latency payload；其中 17 个 class 完全依赖原 cost 路径，`GemmKernel` 的 native request 使用 cache、periodic request fallback；
- cache 成功结果都带非空 hierarchy demand、phase binding、capacity provenance 和 evidence digest；
- shared-memory evidence 与相应 request 一起公开，没有从内部 oracle 旁路读取；
- 这次扫描没有新增 kernel family 判断，也没有按失败 kernel 名称增加特殊处理。

## 7. 建议的后续实施顺序

独立审阅通过本报告后，按以下顺序执行：

1. **先闭合扫描证据**：实现 S5-10 的 fail-closed 检查、environment manifest、完整 specialization、access/traversal 表、shared 反向闭包、旧 latency manifest 对照、per-kernel checkpoint、阶段耗时和 typed finite timeout；对历史 137 个 latency class 中的 5 个 timeout 使用更长预算单独重放，确认 latency preservation。
2. **改善可诊断性**：为 cache projection 增加结构化 region blocker；把 TileSight source revision/digest 作为正式 provenance 输入。这两项不改变数值模型。
3. **按 blocker 做通用修改**：只扩展能够由现有 fact tree 证明的 access、traversal 和 region 投影；不按 kernel 或 Op 名称增加分支。
4. **审定报告语义**：明确 request-level approximate 聚合规则，以及 cache finding 的 aggregate/access 分栏规则。
5. **重新全仓扫描**：比较 191 个 class 的 disposition、历史 latency 集合、cache 状态迁移、fallback reason 和 evidence closure。
6. **独立复审实现**：审阅代码差异、CPU 回归、H200 全仓产物和“无 kernel-name hotfix”证明，直至 `CODE PASS`。

11 个 opaque entry、8 个范围外 multi-entry，以及既有的 33 个非 cache latency 缺口应保留在总表中，但不应混入这轮 cache projector 的修改范围。

## 8. 独立审阅需要回答的问题

1. 132/115 和 136/117 两套分母是否符合 Stage 5 合同？
2. 60 秒隔离是否只应作为 census budget，5 个历史 latency class 是否必须在更长预算下重放后才能进入实现阶段？
3. 是否同意仅把 11 个 opaque entry 交给入口接入工作，并把 2 个 multi-separable、6 个 multi-inseparable 明确列为本轮单 PrimFunc 扫描范围外？
4. 是否同意先增加结构化 projection blocker，再做通用 cache 投影扩展？
5. 所有成功 request 都是 approximate，是否符合当前模型声明，还是需要更细的 per-access 状态展示？
6. 125/125 request 都有低命中率 finding 时，报告应如何保留阈值规则又避免失去区分度？
7. TileSight revision/source digest 应由哪个正式边界提供？
8. 是否同意在上述问题审定前不修改产品逻辑？
9. S5-10 的扫描合同加固项是否足以构成正式重扫 gate？
