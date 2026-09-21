"""CPU-only manifest input-identity fixture; factory values need not specialize IR."""


def build_scalar(alpha=3, factory_only=9):
    import tilelang.language as T

    @T.prim_func
    def kernel(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32"), alpha: T.int32):
        with T.Kernel(1, threads=128):
            for i in T.Parallel(128):
                B[i] = A[i] + alpha

    return kernel
