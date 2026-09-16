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


    def test_semantic_handler_registry(self):
        # Importing the producer installs only the vNext built-ins.  The legacy
        # decoder registry is intentionally no longer a production side effect.
        from tilesight_for_tilelang import semantic_extractor as _semantic_extractor
        from tilesight_for_tilelang.semantic_handler_registry import (
            registered_semantic_tileop_names,
        )

        self.assertIsNotNone(_semantic_extractor)
        self.assertEqual(
            registered_semantic_tileop_names(),
            (
                "tl.tileop.async_copy",
                "tl.tileop.atomicadd",
                "tl.tileop.copy",
                "tl.tileop.fill",
                "tl.tileop.gemm",
                "tl.tileop.reduce",
                "tl.tileop.tma_copy",
                "tl.tileop.wgmma_gemm",
            ),
        )

    def test_h100_pcie_arch_profile(self):
        try:
            import tilesight  # noqa: F401
        except ImportError as error:
            self.skipTest(f"TileSight is not importable: {error}")
        from tilesight_for_tilelang.architecture import make_tilesight_arch

        arch = make_tilesight_arch("h100_pcie", calibration="microbench")
        self.assertEqual(type(arch).__name__, "H100_PCIE")
        self.assertEqual(arch.sm_count, 114)
        self.assertAlmostEqual(arch.fp16_tensor_flops / 1e12, 662.96, places=2)
        self.assertEqual(arch.get_tensor_core_minimum_ptx(2), (8, 8, 16))
        self.assertTrue(
            {
                "hopper_tensor_core_minimum_ptx",
                "hopper_ddr_wave_bytes",
            }.issubset(set(arch.tilesight_compat_shims))
        )
        self.assertEqual(arch.ddr_wave_bytes, 8196)
        self.assertFalse(arch.apply_dram_wave_quantization)



if __name__ == "__main__":
    unittest.main()
