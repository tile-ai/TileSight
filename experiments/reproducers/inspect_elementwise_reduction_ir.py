"""Print a real TileLang elementwise + reduction semantic TIR specimen."""

from __future__ import annotations


def main() -> None:
    import tilelang
    import tilelang.language as T

    @tilelang.jit
    def kernel(A):
        A: T.Tensor((128, 128), T.float32)
        O = T.empty((128,), T.float32)
        with T.Kernel(1, threads=128):
            A_local = T.alloc_fragment((128, 128), T.float32)
            scores = T.alloc_fragment((128, 128), T.float32)
            row_max = T.alloc_fragment((128,), T.float32)
            T.copy(A, A_local)
            for i, j in T.Parallel(128, 128):
                scores[i, j] = T.tanh(A_local[i, j] / 50.0) * 50.0
            T.reduce_max(scores, row_max, dim=1, clear=True)
            T.copy(row_max, O)
        return O

    prim_func = kernel.get_tir()
    print(prim_func.script())


if __name__ == "__main__":
    main()
