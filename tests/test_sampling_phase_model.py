"""Contract, native geometry, and held-out replay tests for the sampling example."""

import unittest

from examples.sampling.phase_model import (
    Scenario, Workload, branch_for, calibrated_extra_us, interpolate, io_program, per_cta_io,
)
from examples.sampling.run import HERE, PROFILE, h200_io, read_json, refit_topp, replay


class SamplingPhaseModelTests(unittest.TestCase):
    def test_last_partial_wave_and_cluster_geometry(self):
        work = Workload("topk_topp", 61, 32_768, "float16", 1024)
        self.assertEqual(work.geometry(60)["waves"], 2)
        self.assertEqual(work.geometry(60)["tail_units"], 1)
        cluster = Workload("topk_topp", 64, 32_768, "float16", 256, parts=4, cluster_size=4)
        self.assertEqual(cluster.geometry(132)["ctas"], 256)
        self.assertEqual(cluster.geometry(132)["work_units"], 64)
        self.assertEqual(cluster.geometry(132)["tail_units"], 31)
        with self.assertRaisesRegex(ValueError, "rank-aware"):
            io_program(cluster)

    def test_unknown_and_explicit_branches(self):
        topk = Workload("topk", 1, 32_768, "float32", 1024)
        fused = Workload("topk_topp", 1, 32_768, "float32", 1024)
        self.assertEqual(branch_for(topk, None), "conditional")
        self.assertEqual(branch_for(topk, 50), "regular")
        self.assertEqual(branch_for(topk, 32_768), "bypass")
        self.assertEqual(branch_for(fused, 32_768), "weighted_only")

    def test_topp_rereads_and_exchange(self):
        work = Workload("topp", 4, 4096, "float32", 512, parts=2, passes=4,
                        streamed_elements=1024, grid_barriers=9)
        expected_read = (4096 * 4 + 4) / 2 + 1024 * 4 * 5 / 2 + 2 * 4 * (1 + 256 * 4)
        expected_write = 4096 * 4 / 2 + 4 * (1 + 256 * 4)
        self.assertEqual(per_cta_io(work), (expected_read, expected_write))
        h200 = h200_io()
        self.assertEqual(h200["geometry"]["ctas"], 256)
        self.assertGreater(h200["analytical_io_us"], 0)

    def test_refuses_cross_architecture_and_width_extrapolation(self):
        work = Workload("topk_topp", 64, 65536, "float32", 1024)
        profile = read_json(PROFILE)
        with self.assertRaisesRegex(ValueError, "architecture"):
            calibrated_extra_us(work, Scenario(), profile, "nvidia_h200", 50)
        with self.assertRaisesRegex(ValueError, "Bind k"):
            calibrated_extra_us(work, Scenario(), profile, profile["architecture"], None)
        with self.assertRaisesRegex(ValueError, "range"):
            interpolate(10, {"32": 1.0, "64": 2.0})
        dataset = read_json(HERE / "s5000_validation.json")
        dataset["kernel_source_commit"] = "another_revision"
        with self.assertRaisesRegex(ValueError, "kernel revision"):
            replay(profile, dataset)

    def test_reproduces_frozen_predictions_and_refit(self):
        profile = read_json(PROFILE)
        dataset = read_json(HERE / "s5000_validation.json")
        results = replay(profile, dataset)
        self.assertEqual(len(results["rows"]), 14)
        self.assertEqual(sum(x["below_20_pct"] for x in results["summary"]), 14)
        for actual, archived in zip(results["rows"], dataset["cases"]):
            self.assertAlmostEqual(actual["predicted_us"], archived["expected_us"], places=7)
        fitted = refit_topp(profile, read_json(HERE / "s5000_topp_training.json"))
        for expected, actual in zip(profile["rates"]["topp_fp32"], fitted["rates"]["topp_fp32"]):
            self.assertAlmostEqual(expected, actual, places=7)
