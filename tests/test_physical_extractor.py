from __future__ import annotations

from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tilesight_for_tilelang.physical_extractor import (
    PhysicalArchLimits,
    estimate_residency_from_physical_facts,
    extract_cuda_physical_facts,
)


class PhysicalExtractorTest(unittest.TestCase):
    def test_extracts_wgmma_fingerprint_without_expanding_instructions(self):
        from tilesight_for_tilelang.physical_extractor import (
            extract_cuda_physical_facts,
        )

        source = """
        extern "C" __global__ void __launch_bounds__(128, 1) kernel() {
          tl::wgmma_ss<tl::DataType::kFloat16, tl::DataType::kFloat16,
            tl::DataType::kFloat32, 64, 128, 16, false>(0, 0, 0, 1);
          tl::warpgroup_wait<0>();
        }
        """
        facts = extract_cuda_physical_facts(source)
        self.assertEqual(len(facts.instruction_groups), 1)
        group = facts.instruction_groups[0]
        self.assertEqual(group.operation, "wgmma")
        self.assertEqual(group.operand_mode, "shared_shared")
        self.assertEqual(group.instruction_shape, (64, 128, 16))
        self.assertEqual(group.wait_group, 0)

    def test_real_tilelang_hopper_cuda(self):
        source = (REPO_ROOT / "tests" / "fixtures" / "hopper_gemm_kernel.cu").read_text(
            encoding="utf-8"
        )
        facts = extract_cuda_physical_facts(
            source,
            physical_grid=(1, 114, 1),
            dynamic_smem_bytes=49152,
        )
        self.assertEqual(facts.physical_block, (256, 1, 1))
        self.assertEqual(
            [(group.role, group.threads, group.registers_per_thread) for group in facts.thread_groups],
            [("producer", 128, 24), ("consumer", 128, 240)],
        )
        occupancy = estimate_residency_from_physical_facts(
            facts,
            PhysicalArchLimits(
                max_threads_per_sm=2048,
                max_ctas_per_sm=32,
                registers_per_sm=65536,
                shared_memory_bytes_per_sm=227328,
            ),
        )
        self.assertEqual(occupancy.resident_ctas_per_sm, 1)
        self.assertEqual(occupancy.limiting_resources, ("registers",))
        self.assertEqual(occupancy.resource_limits["registers"], 1)

    def test_unknown_structure_is_not_silently_guessed(self):
        facts = extract_cuda_physical_facts(
            "__global__ void __launch_bounds__(256, 1) k() { "
            "tl::warpgroup_reg_alloc<240>(); }"
        )
        self.assertEqual(facts.physical_block, (256, 1, 1))
        self.assertEqual(facts.thread_groups, ())
        self.assertIn(
            "cuda_setmaxnreg_role_unknown",
            {item.code for item in facts.diagnostics},
        )
        coverage = facts.extensions[
            "tilesight_for_tilelang.extraction_coverage"
        ]
        self.assertTrue(coverage["launch_bounds"])
        self.assertFalse(coverage["thread_groups"])


if __name__ == "__main__":
    unittest.main()
