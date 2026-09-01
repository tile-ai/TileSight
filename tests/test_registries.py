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
    def test_legacy_registry_ignores_foreign_work_profile_schema(self):
        registry = default_calibration_registry()
        self.assertEqual(registry.pack_ids(), ("h200-sm90a-1500mhz-v3",))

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
        pack = registry.resolve("h200-sm90a-1500mhz-v3")
        qk = next(
            entry
            for entry in pack.entries
            if entry.entry_id.startswith("wgmma-dependency-chain.ss")
            and entry.key["workload"]["instructions_per_iteration"] == 8
        )
        match = registry.match(pack, "wgmma", qk.key)
        self.assertEqual(match.status, "exact")
        self.assertEqual(match.entry.entry_id, qk.entry_id)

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
        qk_component_match = registry.match_workload(
            pack,
            "wgmma_dependency_chain/v1",
            qk.key,
            context,
        )
        self.assertEqual(qk_component_match.status, "exact")
        self.assertEqual(qk_component_match.entry.entry_id, qk.entry_id)

        changed = {
            **qk.key,
            "implementation": {
                **qk.key["implementation"],
                "operand_mode": "register_shared",
            },
        }
        rs_match = registry.match(pack, "wgmma", changed)
        self.assertEqual(rs_match.status, "exact")
        self.assertTrue(rs_match.entry.entry_id.startswith("wgmma-dependency-chain.rs"))
        self.assertEqual(
            registry.match_workload(
                pack,
                "wgmma_dependency_chain/v1",
                changed,
                context,
            ).status,
            "exact",
        )
        missing_key = {
            **qk.key,
            "workload": {
                **qk.key["workload"],
                "instruction_shape": [64, 64, 16],
            },
        }
        missing = registry.match(pack, "wgmma", missing_key)
        self.assertEqual(missing.status, "missing")

        softmax = next(
            entry for entry in pack.entries if entry.entry_id == "softmax.online.single-wg.64x128"
        )
        self.assertIsNone(softmax.component_schema)
        self.assertEqual(registry.match(pack, "softmax", softmax.key).status, "exact")

    def test_v3_component_key_applicability_and_projection(self):
        registry = default_calibration_registry()
        self.assertEqual(registry.pack_ids(), ("h200-sm90a-1500mhz-v3",))
        pack = registry.resolve("h200-sm90a-1500mhz-v3")
        self.assertEqual(
            pack.replaces,
            ("h200-sm90a-1500mhz-v1", "h200-sm90a-1500mhz-v2"),
        )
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

    def test_v3_unifies_gemm_attention_and_capacity_payloads(self):
        registry = default_calibration_registry()
        pack = registry.resolve("h200-sm90a-1500mhz-v3")
        wgmma = [
            entry
            for entry in pack.entries
            if entry.component_schema == "wgmma_dependency_chain/v1"
        ]
        self.assertEqual(len(wgmma), 3)
        self.assertEqual(
            {entry.payload_digest for entry in wgmma},
            {
                "94b0102f79da3499d6a885aeecac8b43f577d4e32bd9c2a3d3197cacfaab2fa4",
                "40df12244af7032fc4a8988c2d864cfd375b7123d0496dee8ac16fdc6d0329a0",
                "c0603533de9c786b9433dec911902dfa0137895c901a434caff2b45fce123161",
            },
        )
        tma = next(
            entry
            for entry in pack.entries
            if entry.component_schema == "tma_periodic_resource_bundle/v1"
        )
        self.assertEqual(
            tma.payload_digest,
            "877b192da1203f05ccdd9c29ca57a3e709d683a68aae39d4d33d3157cdd6fee5",
        )
        self.assertEqual(
            len([entry for entry in pack.entries if entry.primitive == "softmax"]),
            2,
        )
        capacity = next(
            entry for entry in pack.entries if entry.component_schema == "resource_capacity/v1"
        )
        self.assertAlmostEqual(capacity.payload["capacity_per_second"], 744.3290966546638e12)


if __name__ == "__main__":
    unittest.main()
