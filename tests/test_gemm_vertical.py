from __future__ import annotations

import unittest


try:
    import tilelang
    import tilelang.language as T

    HAVE_TILELANG = True
except ImportError:
    HAVE_TILELANG = False


def build_kernel():
    m = n = k = 1024

    @tilelang.jit
    def kernel(A, B, block_M, block_N, block_K, num_stages, thread_num):
        A: T.Tensor((m, k), T.float16)
        B: T.Tensor((n, k), T.float16)
        C = T.empty((m, n), T.float16)
        with T.Kernel(T.ceildiv(n, block_N), T.ceildiv(m, block_M), threads=thread_num) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), T.float16)
            B_shared = T.alloc_shared((block_N, block_K), T.float16)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            C_shared = T.alloc_shared((block_M, block_N), T.float16)
            T.use_swizzle(panel_size=10)
            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(k, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[bx * block_N, ko * block_K], B_shared)
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            T.copy(C_local, C_shared)
            T.copy(C_shared, C[by * block_M, bx * block_N])
        return C

    return kernel


@unittest.skipUnless(HAVE_TILELANG, "TileLang is not importable")
class GemmVerticalTest(unittest.TestCase):
    def setUp(self):
        self.specialization = {
            "block_M": 128,
            "block_N": 128,
            "block_K": 32,
            "num_stages": 3,
            "thread_num": 128,
        }
        self.kernel = build_kernel()

    def test_kernel_plan(self):
        from tilesight_for_tilelang import analyze_primfunc
        from tilesight_for_tilelang.models import MatmulOp

        prim_func = self.kernel.get_tir(**self.specialization)
        _, census, plan = analyze_primfunc(
            prim_func,
            kernel_id="test_gemm",
            target_arch="sm_80",
            specialization=self.specialization,
        )
        self.assertEqual(plan.launch.grid, (8, 8, 1))
        self.assertEqual(plan.launch.block, (128, 1, 1))
        self.assertEqual(census.call_op_counts["tl.tileop.gemm"], 1)
        self.assertEqual(plan.coverage.total_components, 6)
        self.assertTrue(plan.coverage.semantic_complete)
        matmul = next(item for item in plan.operations if isinstance(item, MatmulOp))
        self.assertEqual((matmul.m, matmul.n, matmul.k), (1024, 1024, 1024))
        self.assertEqual((matmul.tile_m, matmul.tile_n, matmul.tile_k), (128, 128, 32))
        self.assertEqual((matmul.warp_m, matmul.warp_n, matmul.warp_k), (64, 64, 32))
        self.assertEqual(matmul.stage_num, 3)
        self.assertEqual(matmul.mma_type, "wmma")

    def test_decoder_registry(self):
        from tilesight_for_tilelang.decoder_registry import registered_tileop_names

        self.assertEqual(
            registered_tileop_names(),
            ("tl.tileop.copy", "tl.tileop.fill", "tl.tileop.gemm"),
        )

    def test_tilesight_profile(self):
        try:
            import tilesight  # noqa: F401
        except ImportError as error:
            self.skipTest(f"TileSight is not importable: {error}")
        from tilesight_for_tilelang import profile_tilelang_kernel
        from tilesight_for_tilelang.models import ProfileStatus

        _, _, plan, outcome = profile_tilelang_kernel(
            self.kernel,
            specialization=self.specialization,
            kernel_id="test_gemm",
            target_arch="sm_90a",
            tilesight_arch="h200",
        )
        self.assertTrue(plan.coverage.semantic_complete)
        self.assertEqual(outcome.status, ProfileStatus.COMPLETE)
        self.assertEqual(outcome.model_input["op_shape"], [1024, 1024, 1024])
        self.assertEqual(outcome.model_input["mma_type"], "wgmma")
        self.assertGreater(outcome.metrics["total_latency"], 0)

    def test_h100_pcie_arch_profile(self):
        try:
            import tilesight  # noqa: F401
        except ImportError as error:
            self.skipTest(f"TileSight is not importable: {error}")
        from tilesight_for_tilelang.tilesight_bridge import make_tilesight_arch

        arch = make_tilesight_arch("h100_pcie", calibration="microbench")
        self.assertEqual(type(arch).__name__, "H100_PCIE")
        self.assertEqual(arch.sm_count, 114)
        self.assertAlmostEqual(arch.fp16_tensor_flops / 1e12, 662.96, places=2)
        self.assertEqual(arch.get_tensor_core_minimum_ptx(2), (8, 8, 16))
        self.assertEqual(
            arch.tilesight_compat_shims,
            ("hopper_tensor_core_minimum_ptx", "hopper_ddr_wave_bytes"),
        )
        self.assertEqual(arch.ddr_wave_bytes, 8196)
        self.assertFalse(arch.apply_dram_wave_quantization)


if __name__ == "__main__":
    unittest.main()
