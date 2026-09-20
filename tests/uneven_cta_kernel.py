"""Real TileLang regression input: the heaviest CTA is not an endpoint.

Four independent output tiles execute [1, 2, 7, 4] matrix products.  The
producer/consumer protocol is identical; only the loop extent differs.
This fixture is analysis-only in the tests; no compiled artifact is consulted.
"""


def build_uneven_cta_kernel():
    import tilelang
    import tilelang.language as T

    @tilelang.jit(out_idx=[2], pass_configs={"tl.disable_warp_specialized": True})
    def build():
        @T.prim_func
        def uneven(
            A: T.Tensor((4, 64, 64), "float16"),
            B: T.Tensor((4, 64, 64), "float16"),
            C: T.Tensor((4, 64, 64), "float32"),
        ):
            with T.Kernel(4, threads=256) as bx:
                a = T.alloc_shared((64, 64), "float16")
                b = T.alloc_shared((64, 64), "float16")
                c = T.alloc_fragment((64, 64), "float32")
                full = T.alloc_barrier([128])
                empty = T.alloc_barrier([128])
                rounds = T.if_then_else(bx == 2, 7, bx + 1)
                tx = T.get_thread_binding()
                if tx < 128:
                    for k in T.serial(rounds):
                        T.barrier_wait(empty[0], (k % 2) ^ 1)
                        T.tma_copy(A[bx, :, :], a, barrier=full[0])
                        T.tma_copy(B[bx, :, :], b, barrier=full[0])
                        T.barrier_arrive(full[0])
                else:
                    T.clear(c)
                    for k in T.serial(rounds):
                        T.barrier_wait(full[0], k % 2)
                        T.wgmma_gemm(a, b, c, policy=T.GemmWarpPolicy.FullRow)
                        T.wait_wgmma(0)
                        T.warpgroup_fence_operand(c, num_regs=32)
                        T.barrier_arrive(empty[0])
                    for i, j in T.Parallel(64, 64):
                        C[bx, i, j] = c[i, j]
        return uneven
    return build
