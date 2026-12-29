# Tile programs

Each module contains the tile program of one kernel and can be run directly:

```bash
python -m tilesight.examples.gemm
```

The programs contain no latencies or service times. The tests compare their operation and byte counts
with closed-form values. If a tile does not fit in the shared memory of a GPU, `analyze` reports an
error. Use a smaller tile or fewer stages in this case.

GPUs: A = A100, H = H200, B = B200, P = RTX PRO 6000 (B6000), M = MI210. TileLang paths are relative to `tilelang/examples/`.

| Module (`python -m tilesight.examples.<module>`) | Operator and builders | GPUs | Kernel source | Features |
| --- | --- | --- | --- | --- |
| `gemm` | GEMM: `gemm_program` | A H B P M | TileLang `gemm/example_gemm.py`, CUTLASS SM90 and CK by `mapper=`, `unit_pipeline=` | staged SMEM ring, carried accumulator, launch order (swizzle) |
| `gemm_sm100` | GEMM with one or two SMs per tile: `gemm_sm100_program` | B | CUTLASS `sm100_gemm_tma_warpspecialized.hpp` | TMEM accumulator, `tcgen05`, cluster as one work unit |
| `gemm_persistent` | persistent GEMM: `gemm_persistent_program` | H B | TileLang `gemm/example_gemm_persistent.py`, CUTLASS SM90 cooperative | persistent launch, warp specialization, `kb.sync`, prefetch into the next tile |
| `gemm_splitk` | parallel split-K: `gemm_splitk_program` | A H B P M | CUTLASS `GemmSplitKParallel`, `ReduceSplitK` | two launches, workspace tensor |
| `gemm_batched` | batched and equal-size grouped GEMM: `gemm_batched_program` | A H B P M | TileLang `grouped_gemm/example_grouped_gemm_fwd.py` | batch as a work axis, one shared operand |
| `gemm_quantized` | int8: `gemm_int8_program` | A H P M | TileLang `gemm/example_gemm.py` with int8 | integer accumulator |
| | FP8 with block scales: `gemm_fp8_blockscaled_program` | H B | TileLang `deepseek_deepgemm/example_deepgemm_fp8_2xAcc.py` | second accumulator, scaling between MMAs |
| | packed 2/4-bit weights: `gemm_packed_weight_program` | H P | TileLang `bitnet-1.58b/.../tilelang_bitnet_158_int8xint2_prefill.py` | unpacking on chip |
| `gemm_fused_epilogue` | GEMM + bias + ReLU: `gemm_bias_relu_program` | A H B P M | CUTLASS `12_gemm_bias_relu` | fused epilogue against two launches |
| `conv2d` | convolution as GEMM: `conv2d_im2col_program` | A H B P M | TileLang `convolution/example_convolution.py` | nested loops, `im2col` |
| | depthwise: `conv2d_depthwise_program` | A H B P M | CUTLASS `46_depthwise_simt_conv2dfprop` | halo tiles, CUDA cores |
| `elementwise_add` | binary: `elementwise_add_program` | A H B P M | TileLang `elementwise/example_elementwise_add.py` | dtype conversion, tail tiles |
| `elementwise_ops` | ReLU, GELU: `elementwise_unary_program`, bias: `add_bias_program` | A H B P M | loop of `example_elementwise_add.py` | SFU work, broadcast operand |
| `reductions` | row sum: `reduce_sum_program`, RMSNorm: `rms_norm_program` | A H B P M | TileLang `norm/rms_norm.py` | carried reduction, two loops |
| `normalization` | softmax: `softmax_program`, LayerNorm: `layer_norm_program` | A H B P M | TileLang `online_softmax/online_softmax.py`, `norm/layernorm.py` | carried log-sum-exp, two passes |
| `gemv` | GEMV: `gemv_program` | A H B P M | TileLang `gemv/example_gemv.py::splitk_gemv` | reduction across threads |
| `fa2` | attention with `mma.sync`: `fa2_program` | A H B P M | TileLang `flash_attention/example_mha_fwd_bshd.py` | program order, causal, GQA |
| `fa3` | attention, Hopper: `fa3_program` | H | TileLang `flash_attention/example_mha_fwd_bhsd.py` | carried softmax state, causal work groups |
| `fa3_ws` | the same with its warpgroups: `fa3_ws_program` | H | flash-attention `hopper/` (2e53092) | one actor per warpgroup, tensor-core order |
| `fa4_ts` | attention, Blackwell: `fa4_program` | B | TileLang `flash_attention_sm100/mha_fwd_bshd.py`, `variant="ts"` | TMEM loads and stores |
| `fa4_wasp` | warp-specialised: `fa4_wasp_program` | B | `flashattn_wasp` in the same file | shared K/V ring, aliased buffers |
| `fa4_sm100` | production kernel: `fa4_sm100_program` | B | flash-attention `cute/flash_fwd_sm100.py` (eaf806d) | two Q stages, longest-first order |
| `flashmla_decode` | MLA decode: `flashmla_decode_program`, `flashmla_combine_program` | H (combine: H P) | TileLang `deepseek_mla/example_mla_decode.py` | split K/V, main and combine launches |
| `mamba2` | chunk state, chunk scan: `mamba2_chunk_state_program`, `mamba2_chunk_scan_program` | A H B P (state: also M) | TileLang `linear_attention/example_mamba_chunk_{state,scan}.py` | GEMM in the prologue, causal trip counts |
| `distributed_gemm` | all-gather + GEMM: `tk_ag_gemm`, GEMM + reduce-scatter: `tk_gemm_rs` | 8 x H, 8 x B | ThunderKittens `kernels/parallel/{ag_gemm,gemm_rs}` | communication attached to a tensor, rows that become ready, DVFS |
| `ulysses` | Ulysses attention: `tilesight.distributed.Ulysses` | 8 x H, 8 x B | ThunderKittens `kernels/parallel/ulysses_attn` | kernel sequence, all-to-all |
| `collectives` | all-reduce, all-gather, reduce-scatter, all-to-all | 8 x H, 8 x B | ThunderKittens `kernels/parallel` | NVLink and NVLS alone |

## Schedule view

`tilesight.program.swimlane` draws the schedule of a pipelined loop as an HTML page, with one lane per
actor and per resource:

```bash
python -m tilesight.program.swimlane --example fa3_ws_program --arch h200 --kw head_dim=64 -o fa3.html
```

`sight.export_perfetto(result, "trace.json")` writes the timeline of the whole kernel for
[Perfetto](https://ui.perfetto.dev).

## Cost of an operation

```python
result = sight.analyze(program, arch, options=sight.Options(cache="fast", ii_mode="periodic_best"))
print(sight.format_op_table(sight.op_table(result)))      # one line per operation
row = sight.op_metrics(result, "load_K")                  # one operation
row["count"], row["in_flight_share"], row["traffic"]
```

`in_flight_share` is the share of the tile time during which the operation runs. The shares add up to
more than 100% because operations overlap.
