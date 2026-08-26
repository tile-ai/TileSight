from __future__ import annotations

import unittest

from tilesight_for_tilelang.calibration_registry import default_calibration_registry
from tilesight_for_tilelang.gpu_registry import DEFAULT_GPU_REGISTRY
from tilesight_for_tilelang.models import DeviceInfo
from tilesight_for_tilelang.workload_models import (
    CalibrationApplicability,
    CompatibilityConstraints,
    TmaPeriodicResourceBundleComponent,
    WorkloadExecutionKey,
)


class RegistryTest(unittest.TestCase):
    def test_gpu_alias_and_device_validation(self):
        profile = DEFAULT_GPU_REGISTRY.resolve("H200-SXM")
        self.assertEqual(profile.compile_target, "sm_90a")
        diagnostics = DEFAULT_GPU_REGISTRY.validate_device(
            profile,
            DeviceInfo(0, "NVIDIA H200", (9, 0), 132, 141_000_000_000),
        )
        self.assertEqual(diagnostics, ())

    def test_real_pack_payload_digests_and_exact_matching(self):
        registry = default_calibration_registry()
        pack = registry.resolve("h200-sm90a-1500mhz-v1")
        qk = next(entry for entry in pack.entries if entry.entry_id.startswith("wgmma.ss") and entry.key["instructions_per_iteration"] == 8)
        match = registry.match(pack, "wgmma", qk.key)
        self.assertEqual(match.status, "exact")
        self.assertEqual(match.entry.entry_id, qk.entry_id)

        changed = dict(qk.key, operand_mode="register_shared")
        rs_match = registry.match(pack, "wgmma", changed)
        self.assertEqual(rs_match.status, "exact")
        self.assertTrue(rs_match.entry.entry_id.startswith("wgmma.rs"))
        missing = registry.match(pack, "wgmma", dict(qk.key, instruction_n=64))
        self.assertEqual(missing.status, "missing")

    def test_v2_component_key_applicability_and_projection(self):
        registry = default_calibration_registry()
        self.assertEqual(
            registry.pack_ids(),
            ("h200-sm90a-1500mhz-v1", "h200-sm90a-1500mhz-v2"),
        )
        pack = registry.resolve("h200-sm90a-1500mhz-v2")
        self.assertEqual(pack.replaces, ("h200-sm90a-1500mhz-v1",))
        self.assertEqual(DEFAULT_GPU_REGISTRY.resolve("h200").default_calibration_pack, pack.pack_id)

        key = WorkloadExecutionKey(
            "1",
            "tma_periodic_resource_bundle",
            workload={
                "request_bytes": (8192, 8192),
                "requests_per_iteration": 2,
                "pipeline_stages": 3,
                "request_pattern": "actor_issue_sequence",
                "consumer_shared_bytes_per_iteration": 16384,
            },
            implementation={
                "producer_threads": 128,
                "producer_execution_scope": "warpgroup",
                "consumer_warpgroups_per_cta": 1,
            },
        )
        context = CalibrationApplicability(
            "cuda",
            "sm_90a",
            sm_clock_mhz=1500,
            clock_lock_state="locked",
            resident_ctas_per_sm=1,
            wave_kind="full",
            active_ctas=132,
            compatibility=CompatibilityConstraints(
                tilelang_versions=("0.1.12",),
                component_versions=("1",),
            ),
        )
        match = registry.match_workload(
            pack,
            "tma_periodic_resource_bundle/v1",
            key,
            context,
        )
        self.assertEqual(match.status, "exact")
        self.assertEqual(match.entry.payload_digest, "877b192da1203f05ccdd9c29ca57a3e709d683a68aae39d4d33d3157cdd6fee5")
        observation = TmaPeriodicResourceBundleComponent().decode_calibration(match.entry)
        self.assertEqual(observation.metrics["phase_projection"], (0.5, 0.5))

        wrong_clock = CalibrationApplicability(
            "cuda",
            "sm_90a",
            sm_clock_mhz=1499,
            clock_lock_state="locked",
            resident_ctas_per_sm=1,
            wave_kind="full",
            active_ctas=132,
            compatibility=context.compatibility,
        )
        self.assertEqual(
            registry.match_workload(
                pack,
                "tma_periodic_resource_bundle/v1",
                key,
                wrong_clock,
            ).status,
            "missing",
        )

        changed_key = WorkloadExecutionKey(
            "1",
            "tma_periodic_resource_bundle",
            workload={**dict(key.workload), "pipeline_stages": 4},
            implementation=dict(key.implementation),
        )
        self.assertEqual(
            registry.match_workload(
                pack,
                "tma_periodic_resource_bundle/v1",
                changed_key,
                context,
            ).status,
            "missing",
        )

    def test_v2_reuses_raw_payload_digests_and_adds_capacity(self):
        registry = default_calibration_registry()
        v1 = registry.resolve("h200-sm90a-1500mhz-v1")
        v2 = registry.resolve("h200-sm90a-1500mhz-v2")
        v1_x4 = next(entry for entry in v1.entries if entry.entry_id.endswith("x4"))
        v2_x4 = next(entry for entry in v2.entries if entry.component_schema == "wgmma_dependency_chain/v1")
        self.assertEqual(v1_x4.payload_digest, v2_x4.payload_digest)
        v1_tma = next(entry for entry in v1.entries if "full-smem" in entry.entry_id)
        v2_tma = next(entry for entry in v2.entries if entry.component_schema == "tma_periodic_resource_bundle/v1")
        self.assertEqual(v1_tma.payload_digest, v2_tma.payload_digest)
        capacity = next(entry for entry in v2.entries if entry.component_schema == "resource_capacity/v1")
        self.assertAlmostEqual(capacity.payload["capacity_per_second"], 744.3290966546638e12)


if __name__ == "__main__":
    unittest.main()
