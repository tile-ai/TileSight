"""Import-safe TileLang elementwise/reduction specimen."""

from __future__ import annotations


def build_kernel(rows: int = 128, columns: int = 128, threads: int = 128):
    if min(rows, columns, threads) <= 0:
        raise ValueError("rows, columns, and threads must be positive")

    import tilelang
    import tilelang.language as T

    @tilelang.jit
    def kernel(A):
        A: T.Tensor((rows, columns), T.float32)
        O = T.empty((rows,), T.float32)
        with T.Kernel(1, threads=threads):
            a_local = T.alloc_fragment((rows, columns), T.float32)
            scores = T.alloc_fragment((rows, columns), T.float32)
            row_max = T.alloc_fragment((rows,), T.float32)
            T.copy(A, a_local)
            for i, j in T.Parallel(rows, columns):
                scores[i, j] = T.tanh(a_local[i, j] / 50.0) * 50.0
            T.reduce_max(scores, row_max, dim=1, clear=True)
            T.copy(row_max, O)
        return O

    return kernel
