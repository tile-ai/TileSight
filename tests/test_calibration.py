from __future__ import annotations

import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType


class _Arch:
    sm_count = 132
    fp16_tensor_flops = 900.0
    fp8_tensor_flops = 1800.0
    int8_tensor_flops = 1800.0
    fp32_cuda_core_flops = 50.0
    fp16_cuda_core_flops = 50.0
    sfu_flops = 4.0
    ddr_bandwidth = 4200.0
    l2_bandwidth = 11000.0
    l1_5_bandwidth = 12000.0
    smem_bandwidth = 27000.0
    compute_max_util = 0.9
    ddr_max_util = 0.9
    l2_max_util = 0.9
    l1_max_util = 0.9
    l1_5_max_util = 0.9


class CalibrationTest(unittest.TestCase):
    def test_registered_manifest_entries_are_deeply_immutable(self):
        from tilesight_for_tilelang.calibration_registry import (
            CalibrationManifest,
            CalibrationManifestEntry,
            default_calibration_registry,
        )
        from tilesight_for_tilelang.contracts import content_digest

        registry = default_calibration_registry()
        pack_id = registry.pack_ids()[0]
        pack = registry.resolve(pack_id)
        entry = pack.entries[0]
        key = dict(entry.key)
        before = registry.match(pack, entry.primitive, key)
        self.assertEqual(before.status, "exact")
        with self.assertRaises(TypeError):
            entry.key["__audit_forged__"] = True  # type: ignore[index]
        nested_mapping = next(
            (value for value in entry.payload.values() if hasattr(value, "__setitem__")),
            None,
        )
        if nested_mapping is not None:
            with self.assertRaises(TypeError):
                nested_mapping["__audit_forged__"] = True
        after = registry.match(pack, entry.primitive, key)
        self.assertEqual(after.status, "exact")
        forged = {**key, "__audit_forged__": True}
        self.assertEqual(registry.match(pack, entry.primitive, forged).status, "missing")

        class StringSubclass(str):
            pass

        class IntegerSubclass(int):
            pass

        subclass_key = {StringSubclass(name): value for name, value in key.items()}
        with self.assertRaisesRegex(TypeError, "exact strings"):
            registry.match(pack, entry.primitive, subclass_key)
        with self.assertRaisesRegex(TypeError, "plain dict"):
            registry.match(
                pack,
                entry.primitive,
                MappingProxyType(dict(key)),
            )

        def replace_integer(value):
            if type(value) is int:
                return IntegerSubclass(value), True
            if isinstance(value, Mapping):
                replaced = {}
                changed = False
                for name, child in value.items():
                    replacement, child_changed = replace_integer(child)
                    replaced[name] = replacement
                    changed = changed or child_changed
                return replaced, changed
            if type(value) in {list, tuple}:
                replaced_items = []
                changed = False
                for child in value:
                    replacement, child_changed = replace_integer(child)
                    replaced_items.append(replacement)
                    changed = changed or child_changed
                return replaced_items, changed
            return value, False

        numeric_entry = None
        primitive_subclass_key = None
        for candidate in pack.entries:
            replacement, changed = replace_integer(dict(candidate.key))
            if changed:
                numeric_entry = candidate
                primitive_subclass_key = replacement
                break
        self.assertIsNotNone(numeric_entry)
        with self.assertRaisesRegex(TypeError, "not JSON data"):
            registry.match(
                pack,
                numeric_entry.primitive,
                primitive_subclass_key,
            )

        workload_entry = next(
            (
                candidate
                for candidate in pack.entries
                if candidate.component_schema is not None
                and candidate.applicability is not None
            ),
            None,
        )
        if workload_entry is not None:
            workload_key = dict(workload_entry.key)
            self.assertEqual(
                registry.match_workload(
                    pack,
                    workload_entry.component_schema,
                    workload_key,
                    workload_entry.applicability,
                ).status,
                "exact",
            )
            with self.assertRaisesRegex(TypeError, "plain dict"):
                registry.match_workload(
                    pack,
                    workload_entry.component_schema,
                    MappingProxyType(workload_key),
                    workload_entry.applicability,
                )
            with self.assertRaisesRegex(TypeError, "exact strings"):
                registry.match_workload(
                    pack,
                    workload_entry.component_schema,
                    {
                        StringSubclass(name): value
                        for name, value in workload_key.items()
                    },
                    workload_entry.applicability,
                )
            workload_subclass_key, changed = replace_integer(workload_key)
            self.assertTrue(changed)
            with self.assertRaisesRegex(TypeError, "not JSON data"):
                registry.match_workload(
                    pack,
                    workload_entry.component_schema,
                    workload_subclass_key,
                    workload_entry.applicability,
                )

        class EvilManifest(CalibrationManifest):
            def __eq__(self, other):
                return True

        forged_payload = {"forged": True}
        evil = EvilManifest(
            schema_version=pack.schema_version,
            pack_id=pack.pack_id + "-evil",
            gpu_profile=pack.gpu_profile,
            target_arch=pack.target_arch,
            manifest_digest=pack.manifest_digest,
            entries=(
                CalibrationManifestEntry(
                    "forged-entry",
                    "forged-primitive",
                    {"audit": "forged"},
                    forged_payload,
                    content_digest(forged_payload),
                    {},
                ),
            ),
            source_path=pack.source_path,
        )
        with self.assertRaisesRegex(TypeError, "exact CalibrationManifest"):
            registry.register(evil)

        forged_entry_payload = {"forged": True}
        forged_same_id = CalibrationManifest(
            schema_version=pack.schema_version,
            pack_id=pack.pack_id,
            gpu_profile=pack.gpu_profile,
            target_arch=pack.target_arch,
            manifest_digest=pack.manifest_digest,
            entries=(
                CalibrationManifestEntry(
                    "forged-same-id-entry",
                    entry.primitive,
                    key,
                    forged_entry_payload,
                    content_digest(forged_entry_payload),
                    {},
                ),
            ),
            source_path=pack.source_path,
        )
        authoritative = registry.match(forged_same_id, entry.primitive, key)
        self.assertEqual(authoritative.status, "exact")
        self.assertEqual(authoritative.entry.entry_id, entry.entry_id)

        unregistered = CalibrationManifest(
            schema_version=pack.schema_version,
            pack_id=pack.pack_id + "-unregistered",
            gpu_profile=pack.gpu_profile,
            target_arch=pack.target_arch,
            manifest_digest=pack.manifest_digest,
            entries=pack.entries,
            source_path=pack.source_path,
        )
        self.assertEqual(
            registry.match(unregistered, entry.primitive, key).status,
            "missing",
        )

    def test_wgmma_profile_round_trip_keeps_latency_distinct(self):
        from dataclasses import asdict

        from tilesight_for_tilelang.calibration import (
            CalibrationProvenance,
            WgmmaWorkloadCalibration,
            WgmmaWorkloadKey,
            wgmma_workload_calibration_from_mapping,
        )

        profile = WgmmaWorkloadCalibration(
            key=WgmmaWorkloadKey(
                architecture="h200",
                instruction_m=64,
                instruction_n=128,
                instruction_k=16,
                instructions_per_iteration=4,
                operand_mode="shared_shared",
                input_dtype="float16",
                accumulator_dtype="float32",
                consumer_warpgroups_per_cta=1,
                active_ctas=132,
                resident_ctas_per_sm=1,
                wait_group=0,
            ),
            dependent_latency_s_per_iteration=206.6e-9,
            fitted_intercept_s=4.4e-6,
            r_squared=0.99999,
            fit_iteration_min=8,
            fit_iteration_max=256,
            repetitions_per_point=20,
            statistic="average",
            provenance=CalibrationProvenance(
                "local_workload_microbenchmark",
                "WGMMA chain",
                timing_source="CUPTI activity",
            ),
        )
        self.assertEqual(
            wgmma_workload_calibration_from_mapping(asdict(profile)),
            profile,
        )

    def test_tma_stream_profile_round_trip_keeps_intercept_separate(self):
        from dataclasses import asdict

        from tilesight_for_tilelang.calibration import (
            CalibrationProvenance,
            TmaStreamCalibration,
            TmaStreamWorkloadKey,
            tma_stream_calibration_from_mapping,
        )

        profile = TmaStreamCalibration(
            key=TmaStreamWorkloadKey(
                architecture="h200",
                bytes_per_request=8192,
                requests_per_iteration=2,
                private_requests_per_iteration=1,
                active_ctas=132,
                resident_ctas_per_sm=1,
                pipeline_stages=3,
                producer_threads=128,
                consumer_threads=128,
            ),
            steady_service_s_per_iteration=354.4e-9,
            fitted_intercept_s=1.67e-6,
            r_squared=0.9999,
            fit_iteration_min=16,
            fit_iteration_max=512,
            repetitions_per_point=20,
            statistic="average",
            provenance=CalibrationProvenance(
                "local_workload_microbenchmark",
                "TMA stream",
                timing_source="CUPTI activity",
            ),
        )
        restored = tma_stream_calibration_from_mapping(asdict(profile))
        self.assertEqual(restored, profile)
        self.assertAlmostEqual(
            restored.effective_total_bandwidth_bytes_per_s,
            132 * 16384 / 354.4e-9,
        )
        self.assertNotEqual(
            restored.fitted_intercept_s,
            restored.steady_service_s_per_iteration,
        )

    def test_gemm_workload_overrides_only_tensor_capacity(self):
        from tilesight_for_tilelang.calibration import (
            CalibrationProvenance,
            ResourceCapacity,
            bind_profile_to_tilesight_arch,
            gemm_tensor_calibration,
            profile_from_tilesight_arch,
        )

        observation = gemm_tensor_calibration(
            m=16,
            n=32,
            k=64,
            duration_s=2.0,
            repetitions=20,
            statistic="average",
            provenance=CalibrationProvenance(
                "local_workload_microbenchmark",
                "cuBLAS GEMM",
                timing_source="CUPTI activity",
            ),
        )
        self.assertEqual(observation.work_amount, 2 * 16 * 32 * 64)
        override = ResourceCapacity.from_workload(observation)
        profile = profile_from_tilesight_arch(
            _Arch(), architecture="h200", overrides=(override,)
        )
        self.assertEqual(
            profile.capacity("tensor.fp16").capacity_per_s,
            observation.capacity_per_s,
        )
        self.assertEqual(
            profile.capacity("tensor.fp16").provenance.kind,
            "local_workload_microbenchmark",
        )
        self.assertEqual(
            profile.capacity("memory.ddr").provenance.kind,
            "upstream_fallback",
        )
        bound = bind_profile_to_tilesight_arch(profile, _Arch())
        self.assertEqual(bound.fp16_tensor_flops, observation.capacity_per_s)
        self.assertEqual(bound.ddr_bandwidth, _Arch.ddr_bandwidth)
        self.assertEqual(bound.compute_max_util, 1.0)
        self.assertEqual(_Arch.compute_max_util, 0.9)

    def test_nsys_summary_and_k_sweep_fit(self):
        from tilesight_for_tilelang.gemm_validation import (
            CuptiSweepPoint,
            fit_cupti_k_sweep,
            read_nsys_kernel_summary,
        )

        content = (
            "Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),"
            "Max (ns),StdDev (ns),Name\n"
            "20,2000,20,100,99,95,105,3,kernel_kernel\n"
            "80,8000,20,400,400,390,410,5,flush_kernel\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.csv"
            path.write_text(content, encoding="utf-8")
            parsed = read_nsys_kernel_summary(path, k=1024, block_k=32)
        self.assertEqual(parsed.iterations, 32)
        self.assertAlmostEqual(parsed.average_s, 100e-9)

        points = tuple(
            CuptiSweepPoint(
                k=iterations * 32,
                block_k=32,
                average_s=(10.0 + 2.5 * iterations) * 1e-9,
                median_s=(10.0 + 2.5 * iterations) * 1e-9,
                minimum_s=0.0,
                maximum_s=0.0,
                standard_deviation_s=0.0,
                instances=20,
                source="synthetic",
            )
            for iterations in (32, 64, 128, 256)
        )
        fit = fit_cupti_k_sweep(points)
        self.assertAlmostEqual(fit.intercept_s, 10e-9, places=15)
        self.assertAlmostEqual(fit.slope_s_per_iteration, 2.5e-9, places=15)
        self.assertAlmostEqual(fit.r_squared, 1.0)


if __name__ == "__main__":
    unittest.main()
