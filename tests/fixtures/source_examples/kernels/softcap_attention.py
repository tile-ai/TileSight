"""Import-safe TileLang softcap Attention DAG specimen.

The adapter consumes the recovered primitive graph; this file does not label
the resulting graph as an Attention family or attach a special frontend.
"""

from __future__ import annotations


def build_kernel(
    batch: int = 1,
    heads: int = 64,
    kv_heads: int | None = None,
    seq_q: int = 256,
    seq_kv: int = 256,
    head_dim: int = 64,
    block_m: int = 64,
    block_n: int = 64,
    num_stages: int = 2,
    threads: int = 128,
    softcap: float = 50.0,
):
    kv_heads = heads if kv_heads is None else kv_heads
    if (
        min(
            batch,
            heads,
            kv_heads,
            seq_q,
            seq_kv,
            head_dim,
            block_m,
            block_n,
            num_stages,
            threads,
        )
        <= 0
    ):
        raise ValueError(
            "Attention shapes, tiles, stages, and threads must be positive"
        )
    if softcap <= 0.0:
        raise ValueError("softcap must be positive")
    if heads % kv_heads:
        raise ValueError("heads must be divisible by kv_heads")
    if seq_q % block_m or seq_kv % block_n:
        raise ValueError("the specimen requires complete Q and KV tiles")

    import tilelang
    import tilelang.language as T

    scale = (1.0 / head_dim) ** 0.5 * 1.44269504
    dtype = T.float16
    accum_dtype = T.float32

    @tilelang.jit(out_idx=[3])
    def flashattn():
        @T.prim_func
        def main(
            Q: T.Tensor((batch, heads, seq_q, head_dim), dtype),
            K: T.Tensor((batch, kv_heads, seq_kv, head_dim), dtype),
            V: T.Tensor((batch, kv_heads, seq_kv, head_dim), dtype),
            Output: T.Tensor((batch, heads, seq_q, head_dim), dtype),
        ):
            with T.Kernel(T.ceildiv(seq_q, block_m), heads, batch, threads=threads) as (
                bx,
                by,
                bz,
            ):
                q_shared = T.alloc_shared((block_m, head_dim), dtype)
                k_shared = T.alloc_shared((block_n, head_dim), dtype)
                v_shared = T.alloc_shared((block_n, head_dim), dtype)
                o_shared = T.alloc_shared((block_m, head_dim), dtype)
                acc_s = T.alloc_fragment((block_m, block_n), accum_dtype)
                acc_s_cast = T.alloc_fragment((block_m, block_n), dtype)
                acc_o = T.alloc_fragment((block_m, head_dim), accum_dtype)
                scores_max = T.alloc_fragment((block_m,), accum_dtype)
                scores_max_prev = T.alloc_fragment((block_m,), accum_dtype)
                scores_scale = T.alloc_fragment((block_m,), accum_dtype)
                scores_sum = T.alloc_fragment((block_m,), accum_dtype)
                logsum = T.alloc_fragment((block_m,), accum_dtype)
                kv_head = by // (heads // kv_heads)

                T.copy(Q[bz, by, bx * block_m : (bx + 1) * block_m, :], q_shared)
                T.fill(acc_o, 0)
                T.fill(logsum, 0)
                T.fill(scores_max, -T.infinity(accum_dtype))

                for ko in T.Pipelined(
                    T.ceildiv(seq_kv, block_n), num_stages=num_stages
                ):
                    T.copy(
                        K[bz, kv_head, ko * block_n : (ko + 1) * block_n, :],
                        k_shared,
                    )
                    for i, j in T.Parallel(block_m, block_n):
                        acc_s[i, j] = 0
                    T.gemm(
                        q_shared,
                        k_shared,
                        acc_s,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    for i, j in T.Parallel(block_m, block_n):
                        acc_s[i, j] = T.tanh(acc_s[i, j] / softcap) * softcap

                    T.copy(scores_max, scores_max_prev)
                    T.fill(scores_max, -T.infinity(accum_dtype))
                    T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                    for i in T.Parallel(block_m):
                        scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
                    for i in T.Parallel(block_m):
                        scores_scale[i] = T.exp2(
                            scores_max_prev[i] * scale - scores_max[i] * scale
                        )
                    for i, j in T.Parallel(block_m, block_n):
                        acc_s[i, j] = T.exp2(
                            acc_s[i, j] * scale - scores_max[i] * scale
                        )
                    T.reduce_sum(acc_s, scores_sum, dim=1)
                    for i in T.Parallel(block_m):
                        logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
                    T.copy(acc_s, acc_s_cast)
                    for i, j in T.Parallel(block_m, head_dim):
                        acc_o[i, j] *= scores_scale[i]

                    T.copy(
                        V[bz, kv_head, ko * block_n : (ko + 1) * block_n, :],
                        v_shared,
                    )
                    T.gemm(
                        acc_s_cast,
                        v_shared,
                        acc_o,
                        policy=T.GemmWarpPolicy.FullRow,
                    )

                for i, j in T.Parallel(block_m, head_dim):
                    acc_o[i, j] /= logsum[i]
                T.copy(acc_o, o_shared)
                T.copy(
                    o_shared,
                    Output[bz, by, bx * block_m : (bx + 1) * block_m, :],
                )

        return main

    # Return TileLang's lazy builder.  The adapter calls get_tir() on this
    # object; calling flashattn() here would compile CUDA before analysis.
    return flashattn
