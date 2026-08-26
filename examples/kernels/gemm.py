"""TileLang GEMM specimen shared by analysis and measurement runners."""

from __future__ import annotations


def build_kernel(m: int, n: int, k: int):
    import tilelang
    import tilelang.language as T

    @tilelang.jit
    def kernel(
        A,
        B,
        block_M: int,
        block_N: int,
        block_K: int,
        num_stages: int,
        thread_num: int,
        enable_rasteration: bool,
    ):
        dtype = T.float16
        accum_dtype = T.float32
        A: T.Tensor((m, k), dtype)
        B: T.Tensor((n, k), dtype)
        C = T.empty((m, n), dtype)
        with T.Kernel(
            T.ceildiv(n, block_N),
            T.ceildiv(m, block_M),
            threads=thread_num,
        ) as (bx, by):
            a_shared = T.alloc_shared((block_M, block_K), dtype)
            b_shared = T.alloc_shared((block_N, block_K), dtype)
            c_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            c_shared = T.alloc_shared((block_M, block_N), dtype)
            T.use_swizzle(panel_size=10, enable=enable_rasteration)
            T.clear(c_local)
            for ko in T.Pipelined(T.ceildiv(k, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], a_shared)
                T.copy(B[bx * block_N, ko * block_K], b_shared)
                T.gemm(a_shared, b_shared, c_local, transpose_B=True)
            T.copy(c_local, c_shared)
            T.copy(c_shared, C[by * block_M, bx * block_N])
        return C

    return kernel
