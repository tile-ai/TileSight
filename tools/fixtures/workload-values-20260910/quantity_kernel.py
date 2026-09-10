"""Public-entry fixture: values determine work, input matrix contents do not."""
import tilelang.language as T


def build(capacity=8192):
    @T.prim_func
    def main(A: T.Tensor((capacity,), "float32"), B: T.Tensor((capacity,), "float32"), count: T.int32):
        with T.Kernel(1, threads=128):
            for i in T.Parallel(count):
                B[i] = A[i] + 1.0

    return main
