# TileOps 未完成模型 latency 清单（2026-09-16）

后续进展：[参数身份绑定验证](scalar-parameter-identity-binding-20260916-cn.md)新增 MHC Pre、MHA Decode 不分片两项完整输出，累计变为 **238/272**，剩余 **34** 项。MHA 分片版的绑定已修复，后续卡在工作量求值。下文保留修复前的 236/272 统计快照，不混写为一次新全仓扫描。GatedDeltaNet 六项按用户要求暂缓，等待其 refactor。

## 统计口径

修复已推送到 GitLab main：`379f90f`（输入比较）、`f724270`（模型 API JSON 边界）。固定 TileOps 源码为 `ec7637d9bc886aceb861a4c99782ac9b42c614cf`。

- 测试范围：272 个唯一 case ID；这是 kernel 测例，不是 272 个 Op。
- 累计得到完整模型 latency：**236**；尚未得到：**36**。
- 这 36 项对应 **27 个不同的 kernel 源码路径/符号组合**，不是 27 个实际 GPU launch。
- 测例表登记 **22 个不同的 Op 标签**，另有 4 项标为 `source_only`，没有证明属于某个 Op dispatch。标签是固定测试表中的归属，不代表这些 Op 的全部 kernel 均失败；例如 GemmFwdOp 的 WS GEMM 已成功，未完成的是 SmallBatchGemmKernel。
- 这是原全仓扫描与后续定向验证的合并清单，**没有在 f724270 上重跑全仓**。这里只统计模型端到端输出，不表示已跑通 NCU/CUPTI 或满足误差门限。

## 数据合并

原六批 CSV（model-results、candidate67、candidate134、candidate243、candidate266、final6）共 272 条唯一 case，212 complete、60 failed。随后 shuffle/async-copy 修复新增 3 项完整结果；输入比较重跑新增 0 项；JSON 边界重跑新增 21 项。因此为 212 + 3 + 21 = 236，未完成 36。

同一 case 优先使用最新定向验证。尤其两项 attention backward 的旧日志仍是语义错误，但 [A/B 阶段验证](source-semantic-closure-stage-a-20260915-cn.md) 已恢复其语义与 DAG，现应归入容量估算，而非旧 atomic 错误。

来源包括：[前轮发布记录](source-semantic-closure-release-20260916-cn.md)、[32 项入口重跑](tileops-entry-value-comparison-20260916-cn.md)、[23 项 JSON 边界重跑](source-entry-json-boundary-20260916-cn.md)。本机原始资料位于仓库外 `../semantic-failures-20260915/`、`../tileops-input-compare-results-20260916/`、`../source-json-boundary-results-20260916/`；没有覆盖或修改这些结果。

## 阻塞分类

| 当前阻塞 | 测例数 | 边界 |
|---|---:|---|
| 入口参数绑定 | 3 | 显式输入名未唯一对应到 IR 外部参数 |
| 入口触发编译或查询 GPU | 6 | 前四项 builder 意外进入编译；后两项上游导入查询 CUDA |
| 多个不兼容 launch domain | 9 | 当前单 kernel/launch 分析合同不支持；不直接等价于整个 Op 不支持 |
| 工作量或循环次数求值 | 5 | required workload count 无法确定，需沿表达式和输入绑定查证 |
| 依赖、状态控制或异步访问范围 | 5 | 依赖顺序、状态控制或有限同步/跨 CTA 访问范围证明未闭合 |
| 源层容量估算 | 5 | 模型报 source launch exceeds configured H200 capacity；不代表已证实硬件真实超限 |
| 语义调用或记录完整性 | 2 | MoE count 为 semantic_facts_partial；FP8 同时存在未注册调用、extern 和调用记录不一致 |
| TileSight 资源绑定 | 1 | PeriodicDAG phase resources 与 region Timing 不匹配 |

以上互斥归类为每个 case 最新已知的主要阻塞，总和为 36；修复一个阻塞后仍可能暴露下游问题。

## 逐项清单

源码链接指向固定 vendored 源码。GatedDeltaNetFwdOp 等名称沿用测试表，可能不是当前上游类名，不据此宣称完成了 dispatch 规范审计。

### 入口参数绑定（3）

| Case ID | 登记 Op | Kernel 源码入口 | 当前证据 |
|---|---|---|---|
| `mhc-pre` | MHCPreFwdOp | [MHCPreKernel](../../tools/tileops_cases/sources/src/tileops/kernels/mhc/mhc_pre.py) | 输入 alpha_post 等与 IR 外部参数身份不匹配；不能靠名称猜测绑定。 |
| `unmapped-mha-decode-nosplit-8192` | source_only | [MHADecodeKernel](../../tools/tileops_cases/sources/src/tileops/kernels/attention/mha_decode.py) | real_seqlen_kv 与 IR seqlen_kv 的绑定不匹配。 |
| `unmapped-mha-decode-split-8192` | source_only | [MHADecodeKernel](../../tools/tileops_cases/sources/src/tileops/kernels/attention/mha_decode.py) | input must identify one external parameter；尚未逐一定位参数身份。 |

### 入口触发编译或查询 GPU（6）

| Case ID | 登记 Op | Kernel 源码入口 | 当前证据 |
|---|---|---|---|
| `gdn-prefill-chunk-local-cumsum-bhtd-tl-s8192` | GatedDeltaNetPrefillBHTDFwdOp | [GatedDeltaNetPrefillFwdKernel](../../tools/tileops_cases/sources/src/tileops/kernels/linear_attention/gated_deltanet/gated_deltanet_prefill.py) | builder 在获得分析入口前触发编译；需修测试入口，不将其归为成本模型失败。 |
| `gdn-prefill-chunk-local-cumsum-bthd-tl-s8192` | GatedDeltaNetPrefillBTHDFwdOp | [GatedDeltaNetPrefillFwdKernel](../../tools/tileops_cases/sources/src/tileops/kernels/linear_attention/gated_deltanet/gated_deltanet_prefill.py) | builder 在获得分析入口前触发编译；需修测试入口，不将其归为成本模型失败。 |
| `gdn-prefill-blocksolve-A-bthd-tl-s8192` | GatedDeltaNetPrefillBTHDFwdOp | [GatedDeltaNetPrefillFwdKernel](../../tools/tileops_cases/sources/src/tileops/kernels/linear_attention/gated_deltanet/gated_deltanet_prefill.py) | builder 在获得分析入口前触发编译；需修测试入口，不将其归为成本模型失败。 |
| `gdn-production-blocksolve-no-gate` | GatedDeltaNetFwdOp | [GatedDeltaNetFwdProductionKernel](../../tools/tileops_cases/sources/src/tileops/kernels/linear_attention/gated_deltanet/gated_deltanet_fwd.py) | builder 在获得分析入口前触发编译；需修测试入口，不将其归为成本模型失败。 |
| `gdn-production-fused-gdr-s8192` | GatedDeltaNetFwdOp | [GatedDeltaNetFwdProductionKernel](../../tools/tileops_cases/sources/src/tileops/kernels/linear_attention/gated_deltanet/gated_deltanet_fwd.py) | 上游模块导入阶段查询 CUDA；隐藏 GPU 的纯源分析报 No CUDA GPUs are available。 |
| `gdn-production-chunk-offsets` | GatedDeltaNetFwdOp | [GatedDeltaNetFwdProductionKernel](../../tools/tileops_cases/sources/src/tileops/kernels/linear_attention/gated_deltanet/gated_deltanet_fwd.py) | 上游模块导入阶段查询 CUDA；隐藏 GPU 的纯源分析报 No CUDA GPUs are available。 |

### 多个不兼容 launch domain（9）

| Case ID | 登记 Op | Kernel 源码入口 | 当前证据 |
|---|---|---|---|
| `attention-decode-bs1-f16-k8192` | GroupedQueryAttentionDenseFwdOp | [GQADecodeBs1Kernel](../../tools/tileops_cases/sources/src/tileops/kernels/attention/gqa_decode_bs1.py) | 当前单 kernel/launch 分析合同不支持；不直接等价于整个 Op 不支持 |
| `attention-decode-bs1-rope-f16-k8192` | GroupedQueryAttentionDenseFwdOp | [GQADecodeBs1Kernel](../../tools/tileops_cases/sources/src/tileops/kernels/attention/gqa_decode_bs1.py) | 当前单 kernel/launch 分析合同不支持；不直接等价于整个 Op 不支持 |
| `attention-decode-split-f16-k8192` | GroupedQueryAttentionDenseFwdOp | [GQADecodeKernel](../../tools/tileops_cases/sources/src/tileops/kernels/attention/gqa_decode.py) | 当前单 kernel/launch 分析合同不支持；不直接等价于整个 Op 不支持 |
| `attention-mla-decode-split2-k8192` | MultiHeadLatentAttentionDecodeWithKVCacheFwdOp | [MLADecodeWsKernel](../../tools/tileops_cases/sources/src/tileops/kernels/attention/deepseek_mla_decode.py) | 当前单 kernel/launch 分析合同不支持；不直接等价于整个 Op 不支持 |
| `attention-paged-decode-bs1-k8192` | GroupedQueryAttentionDecodePagedWithKVCacheFwdOp | [GQADecodePagedBs1Kernel](../../tools/tileops_cases/sources/src/tileops/kernels/attention/gqa_decode_bs1_paged.py) | 当前单 kernel/launch 分析合同不支持；不直接等价于整个 Op 不支持 |
| `conv2d_symmetric_kernel-explicit-f16` | Conv2dFwdOp | [Conv2dSymmetricKernel](../../tools/tileops_cases/sources/src/tileops/kernels/convolution/conv2d.py) | 当前单 kernel/launch 分析合同不支持；不直接等价于整个 Op 不支持 |
| `conv3d_ndhwc_kernel-explicit-f16` | Conv3dFwdOp | [Conv3dNdhwcKernel](../../tools/tileops_cases/sources/src/tileops/kernels/convolution/conv3d.py) | 当前单 kernel/launch 分析合同不支持；不直接等价于整个 Op 不支持 |
| `engram-bwd` | EngramGateConvBwdOp | [EngramGateConvBwdKernel](../../tools/tileops_cases/sources/src/tileops/kernels/engram/engram_bwd.py) | 当前单 kernel/launch 分析合同不支持；不直接等价于整个 Op 不支持 |
| `unmapped-mha-decode-paged-ws-8192` | MultiHeadAttentionDecodePagedWithKVCacheFwdOp | [MHADecodePagedWsKernel](../../tools/tileops_cases/sources/src/tileops/kernels/attention/mha_decode_paged_ws.py) | 当前单 kernel/launch 分析合同不支持；不直接等价于整个 Op 不支持 |

### 工作量或循环次数求值（5）

| Case ID | 登记 Op | Kernel 源码入口 | 当前证据 |
|---|---|---|---|
| `fp8-lightning-indexer` | FP8LightningIndexerFwdOp | [FP8LightningIndexerKernel](../../tools/tileops_cases/sources/src/tileops/kernels/fp8_lightning_indexer.py) | required workload count 无法确定，需沿表达式和输入绑定查证 |
| `moe-grouped-gemm-tight` | FusedMoEExpertsFwdOp | [MoeGroupedGemmKernel](../../tools/tileops_cases/sources/src/tileops/kernels/moe/moe_grouped_gemm.py) | required workload count 无法确定，需沿表达式和输入绑定查证 |
| `attention-paged-decode-split-k8192` | GroupedQueryAttentionDecodePagedWithKVCacheFwdOp | [GQADecodePagedKernel](../../tools/tileops_cases/sources/src/tileops/kernels/attention/gqa_decode_paged.py) | required workload count 无法确定，需沿表达式和输入绑定查证 |
| `attention-mha-paged-decode-split-k8192` | MultiHeadAttentionDecodePagedWithKVCacheFwdOp | [MHADecodePagedKernel](../../tools/tileops_cases/sources/src/tileops/kernels/attention/mha_decode_paged.py) | required workload count 无法确定，需沿表达式和输入绑定查证 |
| `unmapped-gqa-ws-persistent-causal-8192` | source_only | [GQAFwdWsPersistentCausalKernel](../../tools/tileops_cases/sources/src/tileops/kernels/attention/gqa_fwd_ws.py) | 循环次数无法求值；已有诊断指向 div 区间求值缺口，仍待验证。 |

### 依赖、状态控制或异步访问范围（5）

| Case ID | 登记 Op | Kernel 源码入口 | 当前证据 |
|---|---|---|---|
| `attention-mla-decode-split1-k8192` | MultiHeadLatentAttentionDecodeWithKVCacheFwdOp | [MLADecodeWsKernel](../../tools/tileops_cases/sources/src/tileops/kernels/attention/deepseek_mla_decode.py) | unresolved_dependency_order；历史诊断同时发现 phase 压缩零距离环。 |
| `attention-dsa-ws-decode-q1-k8192` | DeepSeekSparseAttentionDecodeWithKVCacheFwdOp | [SparseMlaKernel](../../tools/tileops_cases/sources/src/tileops/kernels/attention/deepseek_dsa_decode.py) | unresolved_dependency_order；native 需要完整有限同步证明（本轮重跑）。 |
| `unmapped-gqa-ws-persistent-noncausal-8192` | source_only | [GQAFwdWsPersistentKernel](../../tools/tileops_cases/sources/src/tileops/kernels/attention/gqa_fwd_ws.py) | state_dependent_block_control / unsupported_execution_control，CTA 分组不能投影。 |
| `shared-expert-dense-gate-up` | SharedFusedMoE | [SharedExpertMLPKernel](../../tools/tileops_cases/sources/src/tileops/kernels/moe/shared_expert_mlp.py) | 显式异步操作未获得完整有限同步证明。 |
| `shared-expert-dense-down` | SharedFusedMoE | [SharedExpertMLPKernel](../../tools/tileops_cases/sources/src/tileops/kernels/moe/shared_expert_mlp.py) | access:0067 的 CTA 范围未知或越界，跨 CTA 访问证明未通过。 |

### 源层容量估算（5）

| Case ID | 登记 Op | Kernel 源码入口 | 当前证据 |
|---|---|---|---|
| `attention-bwd-f16-s8192-h16-kv16` | MultiHeadAttentionBwdOp | [GQABwdWgmmaPipelinedKernel](../../tools/tileops_cases/sources/src/tileops/kernels/attention/gqa_bwd.py) | 已修 tile atomic；最新阶段验证转为 H200 容量估算阻塞，不能继续按旧日志归为语义缺口。 |
| `attention-bwd-f16-s8192-h16-kv4` | GroupedQueryAttentionBwdOp | [GQABwdWgmmaPipelinedKernel](../../tools/tileops_cases/sources/src/tileops/kernels/attention/gqa_bwd.py) | 已修 tile atomic；最新阶段验证转为 H200 容量估算阻塞。 |
| `deltanet-bwd-parallel-s8192` | DeltaNetAutogradOp | [DeltaNetBwdKernel](../../tools/tileops_cases/sources/src/tileops/kernels/linear_attention/deltanet/deltanet_bwd.py) | 模型报 source launch exceeds configured H200 capacity；不代表已证实硬件真实超限 |
| `gdn-bwd-parallel-tl-s8192` | GatedDeltaNetBwdOp | [GatedDeltaNetBwdKernel](../../tools/tileops_cases/sources/src/tileops/kernels/linear_attention/gated_deltanet/gated_deltanet_bwd.py) | 模型报 source launch exceeds configured H200 capacity；不代表已证实硬件真实超限 |
| `gla-bwd-fused-s8192` | GLABwdOp | [GLABwdKernel](../../tools/tileops_cases/sources/src/tileops/kernels/linear_attention/gla/gla_bwd.py) | 模型报 source launch exceeds configured H200 capacity；不代表已证实硬件真实超限 |

### 语义调用或记录完整性（2）

| Case ID | 登记 Op | Kernel 源码入口 | 当前证据 |
|---|---|---|---|
| `moe-align-count` | MoePermuteAlignFwdOp | [MoePermuteAlignKernel](../../tools/tileops_cases/sources/src/tileops/kernels/moe/permute_align.py) | semantic_facts_partial；本轮已成功写出报告但完整时间仍为 null。 |
| `attention-dense-fp8-s8192` | GroupedQueryAttentionDenseFwdOp | [GQADenseFP8Kernel](../../tools/tileops_cases/sources/src/tileops/kernels/attention/gqa_fwd_fp8.py) | call occurrence/payload 不一致，并有 descriptor/access_ptr/mbarrier/extern 未注册语义；不能全归因于 extern。 |

### TileSight 资源绑定（1）

| Case ID | 登记 Op | Kernel 源码入口 | 当前证据 |
|---|---|---|---|
| `gemv-smallbatch-m2-n2048-k8192` | GemmFwdOp | [SmallBatchGemmKernel](../../tools/tileops_cases/sources/src/tileops/kernels/gemm/dense.py) | PeriodicDAG phase resources 与 region Timing 不匹配 |

## 建议下一步

先解决 3 项参数绑定与 6 项构建/导入入口问题，清除测试桥接阻塞；然后分别研究 workload 求值和依赖/同步，不按 kernel 名添加规则。9 项多 launch domain 沿用当前不支持范围。容量估算、FP8 extern/记录一致性、GEMV 资源绑定各自独立诊断。本次仅统计，未修改实现或输入。
