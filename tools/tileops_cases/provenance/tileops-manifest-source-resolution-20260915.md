# 23 条 manifest 源码关联未解析项：独立只读核对

日期：2026-09-15。固定 TileOps：`ec7637d9bc886aceb861a4c99782ac9b42c614cf`。

范围：核对 `inventory.py` 的 23 条 `source_mapping_unresolved`，只读原始源码及 import、类定义、factory 和参数声明。不执行 Op.forward、类构造、TileLang 编译或 GPU；不修改 inventory、case、上游或产品代码。本记录是后续工具修改依据，不是已完成运行的证据。

## 结论

23 条关联对应 **21 个真实类定义，均能在快照中找到**。`unresolved` 不等于缺少 kernel 源码，更不等于模型不支持。

| 原因 | 关联数 | 含义 |
|---|---:|---|
| manifest 的主文件并不定义所有关联类 | 11 | Attention 6、W4A16 1、线性 Attention backward 2、FusedMoEExperts 2 |
| `source.kernel` 是文件列表，inventory 只接受字符串 | 2 | GroupedGemm 的两个实现，原 manifest 路径没有丢失，是工具转换成了 null |
| manifest 指向复合 Op，由子 Op 间接引用 kernel | 9 | Mamba2 5、FusedMoe 4；不能把复合调用算成一个 kernel |
| 类定义在 `ops/`，不在当前扫描根 `kernels/` | 1 | `_ContiguousPostPermuteKernel`，原 manifest 路径正确 |

以下表内路径均相对快照 `src/tileops/`。因此 `kernels/...` 的完整快照路径为 `src/tileops/kernels/...`，`ops/...` 同理。行号按冻结源码计。

## 逐条关联台账

“入口”对应下一节的 F 编号，不表示已成功得到 TIR。重复类仍保留不同 Op 的关联行。

| # | manifest Op / registration key | manifest 原 kernel 路径 | 真实定义路径、符号与行号 | 入口 |
|---|---|---|---|---|
| 1 | GroupedQueryAttentionDenseFwdOp / gqa_dense_decode | kernels/attention/gqa_dense.py | kernels/attention/gqa_decode.py:592 `GQADecodeKernel` | F1 |
| 2 | GroupedQueryAttentionDenseFwdOp / gqa_dense_decode_bs1 | kernels/attention/gqa_dense.py | kernels/attention/gqa_decode_bs1.py:536 `GQADecodeBs1Kernel` | F2 |
| 3 | GroupedQueryAttentionDenseFwdOp / gqa_dense_fp8 | kernels/attention/gqa_dense.py | kernels/attention/gqa_fwd_fp8.py:949 `GQADenseFP8Kernel` | F3 |
| 4 | GroupedQueryAttentionDenseFwdOp / gqa_dense_decode_long_context | kernels/attention/gqa_dense.py | kernels/attention/gqa_decode.py:867 `GQADecodeLongContextKernel` | F1；继承 GQADecodeKernel |
| 5 | GroupedQueryAttentionDecodePagedWithKVCacheFwdOp / gqa_decode_paged_bs1_kernel | kernels/attention/gqa_decode_paged.py | kernels/attention/gqa_decode_bs1_paged.py:177 `GQADecodePagedBs1Kernel` | F4 |
| 6 | GroupedQueryAttentionPrefillVarlenFwdOp / gqa_prefill_varlen_fwd_kernel | kernels/attention/gqa_fwd.py | kernels/attention/gqa_prefill_varlen_fwd.py:288 `GQAPrefillVarlenFwdKernel` | F5 |
| 7 | GemmW4A16FwdOp / gemm_w4a16_decode_kernel | kernels/gemm/w4a16.py | kernels/gemm/w4a16_decode.py:135 `GemmW4A16DecodeKernel` | F6 |
| 8 | GroupedGemmFwdOp / grouped_gemm_persistent | 文件列表，见下文；不是缺少路径 | kernels/grouped_gemm/grouped_gemm_persistent.py:14 `GroupedGemmPersistentKernel` | F7 |
| 9 | GroupedGemmFwdOp / grouped_gemm_kernel | 同一文件列表 | kernels/grouped_gemm/grouped_gemm.py:187 `GroupedGemmKernel` | F8 |
| 10 | GatedDeltaNetAutogradOp / GatedDeltaNetBwdKernel | kernels/linear_attention/gated_deltanet/gated_deltanet_fwd.py | kernels/linear_attention/gated_deltanet/gated_deltanet_bwd.py:1181 `GatedDeltaNetBwdKernel` | F9 |
| 11 | DeltaNetAutogradOp / DeltaNetBwdKernel | kernels/linear_attention/deltanet/deltanet_fwd.py | kernels/linear_attention/deltanet/deltanet_bwd.py:422 `DeltaNetBwdKernel` | F10 |
| 12 | Mamba2FwdOp / da_cumsum_fwd | ops/mamba/mamba2_fwd.py | kernels/mamba/da_cumsum.py:306 `DaCumsumFwdKernel` | F11 |
| 13 | Mamba2FwdOp / cb_producer | ops/mamba/mamba2_fwd.py | kernels/mamba/cb_producer.py:214 `CBProducerKernel` | F12 |
| 14 | Mamba2FwdOp / ssd_chunk_state_fwd | ops/mamba/mamba2_fwd.py | kernels/mamba/ssd_chunk_state.py:327 `SSDChunkStateFwdKernel` | F13 |
| 15 | Mamba2FwdOp / ssd_state_passing_fwd | ops/mamba/mamba2_fwd.py | kernels/mamba/ssd_state_passing.py:276 `SSDStatePassingFwdKernel` | F14 |
| 16 | Mamba2FwdOp / ssd_chunk_scan_fwd | ops/mamba/mamba2_fwd.py | kernels/mamba/ssd_chunk_scan.py:537 `SSDChunkScanFwdKernel` | F15 |
| 17 | FusedMoEExpertsFwdOp / contiguous | kernels/moe/moe_grouped_gemm.py | kernels/moe/permute_contiguous.py:333 `MoePrePermuteContiguousKernel` | F16 |
| 18 | FusedMoEExpertsFwdOp / unpermute_kernel | kernels/moe/moe_grouped_gemm.py | kernels/moe/unpermute.py:78 `MoeUnpermuteKernel` | F17 |
| 19 | FusedMoeFwdOp / fused_topk_kernel | ops/moe/fused_moe.py | kernels/moe/fused_topk.py:306 `FusedTopKKernel` | F18 |
| 20 | FusedMoeFwdOp / contiguous | ops/moe/fused_moe.py | kernels/moe/permute_contiguous.py:333 `MoePrePermuteContiguousKernel` | F16 |
| 21 | FusedMoeFwdOp / grouped_gemm | ops/moe/fused_moe.py | kernels/moe/moe_grouped_gemm.py:14 `MoeGroupedGemmKernel` | F7；经 GemmTemplate |
| 22 | FusedMoeFwdOp / unpermute_kernel | ops/moe/fused_moe.py | kernels/moe/unpermute.py:78 `MoeUnpermuteKernel` | F17 |
| 23 | MoePostPermuteFwdOp / contiguous | ops/moe/staged.py | ops/moe/staged.py:53 `_ContiguousPostPermuteKernel` | F17；类的 `inner` 委托 |

## 定义关联的源码证据

- Attention：`ops/attention/gqa.py:7` 显式从 `tileops.kernels.attention` 引入上述类；`kernels/attention/__init__.py` 再导入各实际文件。类定义不在 manifest 给出的单一主文件里。
- W4A16：`ops/gemm/gemm.py:15` 从 `kernels.gemm.w4a16_decode` 导入 decode 类，`:486` 的 map 明确注册它。
- GroupedGemm：`manifest/gemm.yaml` 的 `GroupedGemmFwdOp.source.kernel` 实际是 `tileops/kernels/grouped_gemm/grouped_gemm_persistent.py` 与 `tileops/kernels/grouped_gemm/grouped_gemm.py` 两项列表。`ops/gemm/grouped_gemm.py:5` 经包导出导入两类，`:65–66` 注册。当前 inventory 将非字符串路径变为 null，属于工具缺口。
- 线性 Attention：`ops/linear_attention/deltanet.py:7`、`ops/linear_attention/gated_deltanet.py:9` 导入 backward 类，Autograd map 分别在 `:399`、`:915` 注册。沿 `kernels/linear_attention` 包导出可到 backward 文件，而不是 forward 文件。
- Mamba2：`ops/mamba/mamba2_fwd.py:36–40` 导入 CBProducer、DaCumsum、SSDChunkScan、SSDChunkState、SSDStatePassing 五个子 Op。对应的 `ops/mamba/{cb_producer,da_cumsum,ssd_chunk_scan,ssd_chunk_state,ssd_state_passing}.py` 引用对应 kernel。此处是组合关系，不是一个可直接调用的联合 PrimFunc。
- FusedMoe：`ops/moe/fused_moe.py:22–24` 引用 `FusedTopKOp` 与 `FusedMoEExpertsFwdOp`。后者实际位于 `ops/moe/routed_expert/fused_routed_expert.py:29`，`:24` 引用 staged 子 Op；`ops/moe/staged.py` 导入真实 pre-permute、grouped GEMM 和 unpermute 实现。应记录这条依赖链，不能声称 manifest 主文件直接定义这几个 kernel。
- `_ContiguousPostPermuteKernel`：`ops/moe/staged.py:53` 就是真实定义，`:69` 构造 `MoeUnpermuteKernel`，`:90` 附近的 forward 委托 `self.inner`。其类位于 `ops/` 并非导入失效；测试实际 leaf 应指向 F17，同时保留 wrapper 来源关系。

## 独立 source builder 与当前 fixture 缺口

下面的 factory 都来自原源码，除特别注明外返回 JIT；取得对象后应调用 `get_tir`，不能调用 JIT 去编译。参数和条件必须写入显式 case，不复制 Op dispatch 逻辑。

| 入口 | 原 factory（路径与上表同文件，除特别说明） | 内层 JIT 配置 / 构造条件 | 需要补齐的 fixture 或边界 |
|---|---|---|---|
| F1 | `_gqa_decode_no_split_kernel`:47；`_gqa_decode_split_kernel`:248 | factory 输入 batch/heads/groups/dim/scale/softcap/dtype；JIT block_H/block_N/stages/threads，split 另需 num_split | Q/K/V 形状及运行时 KV 长度；split 另需 glse、Output_partial 缓冲。no-split 可作为独立首例；split 是否多 launch domain 须真实 TIR 验证，不把整个类当单 leaf |
| F2 | `_gqa_decode_bs1_ctx_kernel`:346 | block_M/block_N/ctx_splits/threads | batch=1 相容场景、KV 长度、glse/Output_partial；关闭 rope 不需 cos/sin，但仍需精确原 ABI。多域情况保留待运行结果 |
| F3 | `_gqa_fwd_fp8_bn224_tma_v_kernel`:65 | 明确 batch/heads/heads_kv/seq_len_q/seq_len_kv/dim/out_dtype/causal/scale/softcap/write_lse/num_sms；内层 `func()` 无参数 | FP8 Q/K/V 与 FP32 descale；源码 compile_flags 含 helper header，必须保留原依赖。现有 fixture dtype 仅FP16/BF16/FP32，不可伪装FP8；call extern 等限制按正式分析结果记录 |
| F4 | `_gqa_decode_paged_bs1_ctx_kernel`:38 | 含 seqlen_kv/page_size；JIT block_M/block_N/ctx_splits/threads | int32 real_seqlen_kv/block_table，页表与KV实际布局一致，glse/partial缓冲；工具当前整数输入配方需扩充 |
| F5 | `_gqa_prefill_varlen_fwd_kernel`:33 | batch/heads/heads_kv/total_q/total_kv/dim/causal等；JIT block_m/block_n/stages/threads | int32 cu_seqlens_q/kv；显式 scalar max_seqlen_q/kv，输出索引[7,8]。工具需支持将真正标量参数传给compiled，而不是只在receipt中声称其值；不能把max长度当tensor形状推断的隐式参数 |
| F6 | `_gemm_w4a16_decode_kernel`:25 | n/k/dtype；JIT block_n/block_k/threads/stages；decode M=1 | uint8 packed_weight/zero、FP32 scale，group size及packed布局；大输入按N/K选择8192以上，不要求M=8192。当前uint8输入未支持 |
| F7 | `kernels/grouped_gemm/template.py:694` `_grouped_gemm_kernel(spec: GroupedGemmSpec)` | 原 GroupedGemmPersistentKernel 与 MoeGroupedGemmKernel 都委托 GemmTemplate；需显式spec字段，返回零参数JIT | 需要外置shim把JSON明确字段构造成原spec，不调用GemmTemplate.forward推断；输入包括整数grouped layout与显式output，`out_idx=[]`。必须把输出buffer作为实参准备；零自动输出本身不构成已确认阻塞，见下文 |
| F8 | `_grouped_gemm_kernel`:33 | batch_sum/batch_count/N/K/transpose_a/transpose_b/dtype | batch_sizes/offsets/padded_offsets整数输入，分组关系须一致；明确转置决定buffer形状。不能直接给随机整数作合法分组元数据 |
| F9 | `_bwd_parallel_tl`:34、`_dh_recurrence_bwd_tl`:339、`_reduce_dh_recurrence_partials_tl`:491、`_merge_bwd_outputs_tl`:556、`_dh_correction_from_carry_tl`:613、`_dh_segment_summary_tl`:731、`_dh_segment_boundary_scan_tl`:812、`_dh_segment_local_carry_tl`:880 | batch/head/seq_len/chunk_size/dim_k/dim_v/dtype及block_v、segment_chunks等；分别建立leaf case | Backward wrapper组合多个kernel；do/q/k/v/g/beta/S和各阶段中间结果需各自完整fixture，不能把wrapped custom op当独立JIT。分段与非分段不必同一次执行 |
| F10 | `_bwd_parallel_tl`:35、`_dh_recurrence_bwd_tl`:205 | batch/head/seq_len/chunk_size/dim_k/dim_v/dtype，分别JIT | do/q/k/v/beta/S/Aw/Au/w/u以及中间导数buffer；按独立leaf构造输入，不运行上游forward来补入口 |
| F11 | `_da_cumsum_fwd_kernel`:143 | batch/num_chunks/chunk_len/n_heads/seq_len/dtype、dt_softplus/has_dt_bias、dt_min/max；JIT block_h/threads | dt、A、dt_bias 的原ABI均是FP32；可关闭bias但ABI仍保留缓冲；双输出。dt_max默认inf不能原样写有限JSON，可明确有限测试值 |
| F12 | `_cb_producer_kernel`:37 | batch/num_chunks/n_groups/chunk_len/d_state/dtype；JIT block_l/block_s/block_n/threads | C_mat/B_mat两个匹配形状输入，cb由out_idx[-1]分配；无需执行Mamba复合Op |
| F13 | `_ssd_chunk_state_fwd_kernel`:81 | batch/chunks/chunk_len/heads/d_head/d_state/groups/has_seq_idx/dtype/dt_dtype；JIT block_n/block_p/block_l/threads/stages | x/Bmat/dt/dA_cumsum/seq_idx；即使has_seq_idx=False，PrimFunc ABI仍声明int32 seq_idx，需提供，不可省略 |
| F14 | `_ssd_state_passing_fwd_kernel`:65 | batch/chunks/heads/d_state/has_initial_states/dtype；JIT block_d/threads/vectorize | states、dA_chunk_cumsum、initial_states；后两者FP32，两个自动输出。explicit初始状态与累计衰减场景避免数值溢出 |
| F15 | `_ssd_chunk_scan_fwd_kernel`:68 | batch/chunks/chunk_len/heads/d_head/d_state/groups/dtype/diagonal_microtile_size；JIT block_l/block_p/block_n/block_s/threads/stages | x/cb/dA_cumsum/C_mat/prev_states/dt六输入，FP32与原dtype混合；独立输入可确定性合成，但须写清不是整条Mamba运行得到的中间值 |
| F16 | `_make_tight_scan`:15、`_make_parallel_tight_scan`:72、`_make_aligned_per_row_scan`:189、`_make_gather`:280 | 单scan、平行count/prefix/scatter与gather是不同leaf；parallel factory返回多个JIT，需显式选择返回成员的外置shim | 整数expert IDs、计数、offset、permuted/inverse indices与容量必须一致；均有out_idx=[]显式输出。类forward组合多个leaf，不可直接计作一个kernel |
| F17 | `kernels/moe/unpermute.py:27` `_make_unpermute_kernel` | num_tokens/top_k/hidden_size/materialized_rows/dtype/threads/scaling；零参数JIT | expert_output、int32 inverse_indices、FP32 topk_weights以及显式output；索引必须合法，out_idx=[]须按显式buffer输入方式核对。#23仅委托这一实现，不新增虚构leaf |
| F18 | `_fused_topk_kernel`:44 | tokens/experts/top_k/scoring_func/input_dtype/correction_bias/renormalize；JIT TOKENS_PER_BLOCK | gating、可选FP32bias、显式weights及int32ids输出；out_idx=[]。选有效top_k<=experts；源级不同算法分支仍用明确参数固定 |

`out_idx=[]` 的核对结果：本地 TileLang v0.1.12 `tilelang/jit/adapter/tvm_ffi.py:290–292` 返回空输出列表，现有 ncu 接线可以将它解析为零个自动输出。因此不能断言这些case必定因返回None失败。需要确认实际backend返回形式，并在fixture中提供全部显式输出buffer；若后端确实返回None，现有mapper会把它当一个输出而拒绝，这才是待验证的兼容边界。

## 建议统一处理方式（本次不实施）

1. source path列表逐项解析；单主文件关联经真实 import/子Op引用确定定义。保存manifest原关联与resolved definition两者，不静默改写原文件。
2. 类扫描覆盖 `src/tileops/ops` 中的Kernel子类，但将委托wrapper与实际JIT leaf分开记录。23条关联修复不应增加23个可执行kernel分母；其中类有重复，wrapper有共享leaf。
3. 入口恢复与fixture准备分开：找到定义后改为“来源已解决、fixture待补”，不要继续将它列为模型语义不完整。
4. 扩大dtype、显式scalar ABI和多JIT factory选择属于通用测试工具能力；零自动输出先按实际backend核对，不先假定需要修复。需要修改的部分一次性实现并做少量合同测试，不为每个Op单独绕过。
5. 整数索引、长度、分组和中间buffer通过显式输入表提供；无法确认合法关系时保留具体缺口。对于复合Op，只将实际被测leaf计入运行覆盖。

验收边界：本审计证明23条源码关联有可解释来源，并列出了独立source入口候选。没有证明所有factory已被TileLang加载、所有fixture能编译、或任何新增case已得到latency。
