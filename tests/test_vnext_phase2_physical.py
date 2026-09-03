from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


def _semantic_bundle():
    from tests.test_vnext_phase0_contracts import _valid_bundle

    return replace(
        _valid_bundle(),
        physical_overlay=None,
        compiled_constraints=None,
        resolved_schedule=None,
        realized_trace=None,
    )


def _artifact(source: str, **attributes):
    from tilesight_for_tilelang.contracts import text_digest
    from tilesight_for_tilelang.models import CompilationArtifact

    return CompilationArtifact(
        target_kind="cuda",
        target_arch="sm_90a",
        generated_device_source=source,
        source_hash=text_digest(source),
        binary_hash="a" * 64,
        binary_format="cubin",
        binary_provenance="ptxas_from_exported_ptx",
        function_attributes=attributes or None,
    )


def _physical_source(source_ref: str = "test:explicit-physical-input"):
    from tilesight_for_tilelang.models import FactSource

    return FactSource(
        kind="user_assertion",
        extractor_id="tests.explicit_physical_input",
        checkpoint="user_assertion",
        confidence="exact",
        details={},
        source_ref=source_ref,
        extractor_version="1",
    )


def _inputs(source: str, **attributes):
    from tilesight_for_tilelang.physical_overlay import PhysicalArtifactInputs

    return PhysicalArtifactInputs(
        _artifact(source, **attributes),
        kernel_name="main_kernel",
        physical_grid=(1, 1, 1),
        physical_grid_source=_physical_source(),
    )


def _h200_resource_occupancy_input():
    from tilesight_for_tilelang.physical_overlay import (
        CompiledResourceOccupancyInput,
    )

    return CompiledResourceOccupancyInput(
        gpu_profile="h200",
        max_threads_per_sm=2048,
        max_ctas_per_sm=32,
        registers_per_sm=65536,
        shared_memory_bytes_per_sm=227328,
    )


class VNextPhysicalOverlayTest(unittest.TestCase):
    def test_runtime_occupancy_input_requires_a_positive_exact_integer(self):
        from tilesight_for_tilelang.physical_overlay import RuntimeOccupancyInput

        for value in (True, 1.0, 0, -1):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "positive exact integer"
            ):
                RuntimeOccupancyInput(
                    value,
                    ("blocks",),
                    "runtime:test",
                    "device:test",
                    "main_kernel",
                    "artifact:test",
                )

    def test_vector_load_store_is_not_tma_and_scope_does_not_override_it(self):
        from tilesight_for_tilelang.physical_overlay import build_physical_overlay

        source = r'''
        extern "C" __global__ void __launch_bounds__(128, 1) main_kernel(
            const half* x, half* y) {
          uint4 value = *(uint4*)(x + threadIdx.x * 8);
          *(uint4*)(y + threadIdx.x * 8) = value;
        }
        '''
        result = build_physical_overlay(_semantic_bundle(), _inputs(source, n_regs=32))
        overlay = result.physical_overlay
        self.assertIsNotNone(overlay)
        self.assertEqual(
            [(item.kind, item.instruction_fingerprints) for item in overlay.instruction_groups],
            [("load_store", ("vector_ldst:uint4",))],
        )
        self.assertFalse(any(item.kind == "tma" for item in overlay.instruction_groups))
        self.assertEqual(overlay.transports, ())
        self.assertEqual(overlay.occupancy, ())
        self.assertIsNone(result.resolved_schedule)
        self.assertIsNone(result.realized_trace)

    def test_nested_thread_partition_preserves_two_consumer_groups(self):
        from tilesight_for_tilelang.physical_overlay import build_physical_overlay

        source = r'''
        extern "C" __global__ void __launch_bounds__(384, 1) main_kernel() {
          if (((int)threadIdx.x) < 128) {
            tl::warpgroup_reg_dealloc<24>();
          } else {
            if (((int)threadIdx.x) < 256) {
              tl::warpgroup_reg_alloc<240>();
            } else {
              tl::warpgroup_reg_alloc<240>();
            }
          }
        }
        '''
        result = build_physical_overlay(_semantic_bundle(), _inputs(source, n_regs=240))
        overlay = result.physical_overlay
        groups = tuple(
            item for item in overlay.thread_groups if item.kind.endswith("warpgroup")
        )
        self.assertEqual(
            [(item.kind, item.thread_ranges) for item in groups],
            [
                ("producer_warpgroup", ((0, 127),)),
                ("consumer_warpgroup", ((128, 255),)),
                ("consumer_warpgroup", ((256, 383),)),
            ],
        )
        self.assertEqual(
            [item.registers_per_thread for item in overlay.register_policies],
            [24, 240, 240],
        )

    def test_launch_bounds_min_blocks_is_not_occupancy(self):
        from tilesight_for_tilelang.physical_overlay import build_physical_overlay

        source = r'''
        extern "C" __global__ void __launch_bounds__(256, 1) main_kernel() {
          __syncthreads();
        }
        '''
        result = build_physical_overlay(_semantic_bundle(), _inputs(source, n_regs=32))
        overlay = result.physical_overlay
        self.assertEqual(overlay.occupancy, ())
        self.assertIn(
            "VNEXT_LAUNCH_BOUNDS_MIN_BLOCKS_IS_HINT",
            {item.code for item in overlay.diagnostics},
        )

    def test_runtime_query_takes_precedence_over_resource_estimate(self):
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            RuntimeOccupancyInput,
            build_physical_overlay,
        )

        source = r'''
        extern "C" __global__ void __launch_bounds__(256, 1) main_kernel() {
          __syncthreads();
        }
        '''
        inputs = PhysicalArtifactInputs(
            _artifact(source, n_regs=240),
            kernel_name="main_kernel",
            physical_grid=(1, 1, 1),
            physical_grid_source=_physical_source(),
            compiled_resource_occupancy=_h200_resource_occupancy_input(),
            runtime_occupancy=RuntimeOccupancyInput(
                1,
                ("registers",),
                "cuda-function:main_kernel@device-uuid",
                "device-uuid",
                "main_kernel",
                "a" * 64,
            ),
        )
        result = build_physical_overlay(_semantic_bundle(), inputs)
        occupancy = result.physical_overlay.occupancy
        self.assertEqual(len(occupancy), 1)
        self.assertEqual(occupancy[0].resident_ctas_per_sm, 1)
        self.assertEqual(occupancy[0].source.kind, "runtime_query")

    def test_compiled_resources_estimate_three_resident_grouped_gemm_ctas(self):
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            build_physical_overlay,
        )

        source = r'''
        extern "C" __global__ void __launch_bounds__(128, 1) main_kernel() {}
        int main_wrapper() {
          TVMFFIAny stack_ffi_any[5];
          (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = ((int64_t)4864);
          (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = ((int64_t)128);
          (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = ((int64_t)1);
          (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)1);
          (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)73728);
          TVMFFIFunctionCall(main_kernel_packed,
            (TVMFFIAny*)stack_ffi_any, 5, nullptr);
          return 0;
        }
        '''
        result = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(
                _artifact(
                    source,
                    n_regs=168,
                    static_smem_bytes=1024,
                    dynamic_smem_bytes=73728,
                    resource_function_name="main_kernel",
                    resource_metadata_source="cuobjdump_dump_resource_usage",
                ),
                kernel_name="main_kernel",
                compiled_resource_occupancy=_h200_resource_occupancy_input(),
            ),
        )
        occupancy = result.physical_overlay.occupancy
        self.assertEqual(len(occupancy), 1)
        self.assertEqual(occupancy[0].resident_ctas_per_sm, 3)
        self.assertEqual(
            set(occupancy[0].limiting_resources),
            {"registers", "shared_memory"},
        )
        self.assertEqual(occupancy[0].source.kind, "composed_physical")
        estimate = occupancy[0].source.details["estimate"]
        self.assertEqual(estimate["static_smem_bytes"], 1024)
        self.assertEqual(estimate["dynamic_smem_bytes"], 73728)

    def test_compiled_resources_prove_zero_dynamic_smem_for_pointwise_cuda(self):
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            build_physical_overlay,
        )

        source = r'''
        extern "C" __global__ void __launch_bounds__(256, 1) main_kernel() {}
        '''
        result = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(
                _artifact(
                    source,
                    n_regs=22,
                    static_smem_bytes=0,
                    resource_function_name="main_kernel",
                    resource_metadata_source="cuobjdump_dump_resource_usage",
                ),
                kernel_name="main_kernel",
                physical_grid=(2, 1, 1),
                physical_grid_source=_physical_source(),
                physical_block=(256, 1, 1),
                physical_block_source=_physical_source(),
                compiled_resource_occupancy=_h200_resource_occupancy_input(),
            ),
        )
        occupancy = result.physical_overlay.occupancy
        self.assertEqual(len(occupancy), 1)
        self.assertEqual(occupancy[0].resident_ctas_per_sm, 8)
        self.assertEqual(
            occupancy[0].source.details["estimate"]["dynamic_smem_bytes"], 0
        )

    def test_resource_estimate_requires_complete_compiled_resource_facts(self):
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            build_physical_overlay,
        )

        source = r'''
        extern "C" __global__ void __launch_bounds__(128, 1) main_kernel() {}
        '''
        result = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(
                _artifact(source, n_regs=32),
                kernel_name="main_kernel",
                compiled_resource_occupancy=_h200_resource_occupancy_input(),
            ),
        )
        self.assertEqual(result.physical_overlay.occupancy, ())

    def test_runtime_query_requires_matching_kernel_and_artifact_identity(self):
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            RuntimeOccupancyInput,
        )

        source = 'extern "C" __global__ void main_kernel() {}'
        query = RuntimeOccupancyInput(
            99,
            ("registers",),
            "cuda-function:other_kernel@device",
            "device",
            "other_kernel",
            "b" * 64,
        )
        with self.assertRaisesRegex(ValueError, "kernel identity"):
            PhysicalArtifactInputs(
                _artifact(source),
                kernel_name="main_kernel",
                runtime_occupancy=query,
            )

        artifact_query = RuntimeOccupancyInput(
            99,
            ("registers",),
            "cuda-function:main_kernel@device",
            "device",
            "main_kernel",
            "b" * 64,
        )
        with self.assertRaisesRegex(ValueError, "artifact identity"):
            PhysicalArtifactInputs(
                _artifact(source),
                kernel_name="main_kernel",
                runtime_occupancy=artifact_query,
            )

    def test_runtime_only_identity_comes_from_the_queried_compiled_function(self):
        from tilesight_for_tilelang.contracts import content_digest
        from tilesight_for_tilelang.models import CompilationArtifact
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            RuntimeOccupancyInput,
            build_physical_overlay,
        )

        artifact = CompilationArtifact(
            target_kind="cuda",
            target_arch="sm_90a",
            generated_device_source=None,
            source_hash="a" * 64,
            cache_key_digest="cache-a",
        )
        query_digest = "b" * 64
        result = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(
                artifact,
                kernel_name="runtime_kernel",
                runtime_occupancy=RuntimeOccupancyInput(
                    2,
                    ("registers",),
                    "cuda-function:runtime_kernel@device",
                    "device",
                    "runtime_kernel",
                    query_digest,
                ),
            ),
        )
        overlay = result.physical_overlay
        expected_id = (
            "physical.kernel:"
            + content_digest(("runtime_kernel", query_digest))[:16]
        )
        self.assertEqual(overlay.compiled_kernels[0].id, expected_id)
        self.assertIsNone(overlay.compiled_kernels[0].binary_identity)
        self.assertIsNone(overlay.compiled_kernels[0].source_identity)
        self.assertEqual(
            overlay.compiled_kernels[0].compiled_artifact_identity,
            query_digest,
        )
        self.assertEqual(overlay.occupancy[0].compiled_kernel_id, expected_id)
        self.assertEqual(
            overlay.occupancy[0].source.details["compiled_artifact_digest"],
            query_digest,
        )

    def test_cuda_runtime_occupancy_extractor_rejects_non_cuda_targets(self):
        from tilesight_for_tilelang.models import CompilationArtifact
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            RuntimeOccupancyInput,
            build_physical_overlay,
        )

        artifact = CompilationArtifact(
            target_kind="llvm",
            target_arch="x86_64",
            generated_device_source=None,
            source_hash="a" * 64,
        )
        result = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(
                artifact,
                kernel_name="cpu_kernel",
                runtime_occupancy=RuntimeOccupancyInput(
                    2,
                    ("registers",),
                    "cpu-function:cpu_kernel",
                    "cpu-device",
                    "cpu_kernel",
                    "b" * 64,
                ),
            ),
        )
        overlay = result.physical_overlay
        self.assertEqual(overlay.compiled_kernels, ())
        self.assertEqual(overlay.occupancy, ())
        self.assertIn(
            "VNEXT_PHYSICAL_CHECKPOINT_UNSUPPORTED",
            {item.code for item in overlay.diagnostics},
        )

    def test_each_explicit_physical_field_requires_its_own_source(self):
        from tilesight_for_tilelang.physical_overlay import PhysicalArtifactInputs

        source = 'extern "C" __global__ void main_kernel() {}'
        with self.assertRaisesRegex(ValueError, "physical_grid"):
            PhysicalArtifactInputs(
                _artifact(source),
                kernel_name="main_kernel",
                physical_grid=(1, 1, 1),
            )
        with self.assertRaisesRegex(ValueError, "physical_block"):
            PhysicalArtifactInputs(
                _artifact(source),
                kernel_name="main_kernel",
                physical_block_source=_physical_source("test:block"),
            )

    def test_mixed_launch_provenance_is_auditable_per_field(self):
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            build_physical_overlay,
        )

        source = r'''
        extern "C" __global__ void __launch_bounds__(128) main_kernel() {}
        int main_wrapper() {
          TVMFFIAny stack_ffi_any[5];
          (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = ((int64_t)7);
          (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = ((int64_t)128);
          (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = ((int64_t)1);
          (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)1);
          (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)4096);
          TVMFFIFunctionCall(main_kernel_packed,
            (TVMFFIAny*)stack_ffi_any, 5, nullptr);
          return 0;
        }
        '''
        result = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(
                _artifact(source),
                kernel_name="main_kernel",
                physical_grid=(9, 1, 1),
                cluster=(2, 1, 1),
                dynamic_smem_bytes=8192,
                physical_grid_source=_physical_source("test:grid"),
                cluster_source=_physical_source("test:cluster"),
                dynamic_smem_source=_physical_source("test:dynamic-smem"),
            ),
        )
        launch = result.physical_overlay.launches[0]
        self.assertEqual(launch.source.kind, "composed_physical")
        field_sources = launch.source.details["field_sources"]
        checkpoints = {
            item.source.source_ref: item.source
            for item in result.physical_overlay.checkpoints
        }
        for field, expected_ref in (
            ("grid", "test:grid"),
            ("cluster", "test:cluster"),
            ("dynamic_smem_bytes", "test:dynamic-smem"),
        ):
            owner = checkpoints[field_sources[field]["source_ref"]]
            self.assertEqual(
                owner.details["field_sources"][field]["source_ref"],
                expected_ref,
            )
        self.assertTrue(
            field_sources["block"]["source_ref"].startswith("generated_cuda:")
        )

    def test_explicit_shared_memory_allocations_keep_explicit_sources(self):
        from tilesight_for_tilelang.models import CompilationArtifact
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            build_physical_overlay,
        )

        artifact = CompilationArtifact(
            target_kind="cuda",
            target_arch="sm_90a",
            generated_device_source=None,
            source_hash="a" * 64,
            binary_hash="b" * 64,
            binary_format="cubin",
            binary_provenance="test",
            function_attributes={
                "static_smem_bytes": 1024,
                "dynamic_smem_bytes": 2048,
            },
        )
        result = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(
                artifact,
                kernel_name="main_kernel",
                static_smem_bytes=4096,
                dynamic_smem_bytes=8192,
                static_smem_source=_physical_source("test:static-smem"),
                dynamic_smem_source=_physical_source("test:dynamic-smem"),
            ),
        )
        allocations = result.physical_overlay.memory_allocations
        self.assertEqual({item.size_bytes for item in allocations}, {4096, 8192})
        self.assertEqual(
            {
                field: next(iter(item.source.details["field_sources"].values()))[
                    "source_ref"
                ]
                for field, item in (
                    ("static", next(item for item in allocations if item.size_bytes == 4096)),
                    ("dynamic", next(item for item in allocations if item.size_bytes == 8192)),
                )
            },
            {"static": "test:static-smem", "dynamic": "test:dynamic-smem"},
        )

    def test_registry_selects_mutually_exclusive_backend(self):
        from tilesight_for_tilelang.physical_overlay import PhysicalExtractorRegistry

        class First:
            checkpoint_kind = "generated_cuda"
            extractor_id = "first"
            extractor_version = "1"
            priority = 100

            def supports(self, inputs, bundle):
                return inputs.kernel_name == "main_kernel"

        class Second:
            checkpoint_kind = "generated_cuda"
            extractor_id = "second"
            extractor_version = "1"
            priority = 100

            def supports(self, inputs, bundle):
                return inputs.kernel_name == "other_kernel"

        registry = PhysicalExtractorRegistry()
        registry.register(First())
        registry.register(Second())
        selected = registry.extractor_for(
            "generated_cuda",
            _inputs(
                'extern "C" __global__ void main_kernel() {}'
            ),
            _semantic_bundle(),
        )
        self.assertEqual(selected.extractor_id, "first")

    def test_registry_rejects_equal_priority_runtime_ambiguity(self):
        from tilesight_for_tilelang.physical_overlay import PhysicalExtractorRegistry

        class Match:
            checkpoint_kind = "generated_cuda"
            extractor_version = "1"
            priority = 100

            def __init__(self, extractor_id):
                self.extractor_id = extractor_id

            def supports(self, inputs, bundle):
                return True

        registry = PhysicalExtractorRegistry()
        registry.register(Match("first"))
        registry.register(Match("second"))
        with self.assertRaisesRegex(ValueError, "ambiguous physical extractors"):
            registry.extractor_for(
                "generated_cuda",
                _inputs('extern "C" __global__ void main_kernel() {}'),
                _semantic_bundle(),
            )

    def test_registry_uses_explicit_priority_for_fallback(self):
        from tilesight_for_tilelang.physical_overlay import PhysicalExtractorRegistry

        class Match:
            checkpoint_kind = "generated_cuda"
            extractor_version = "1"

            def __init__(self, extractor_id, priority):
                self.extractor_id = extractor_id
                self.priority = priority

            def supports(self, inputs, bundle):
                return True

        registry = PhysicalExtractorRegistry()
        registry.register(Match("generic", 0))
        registry.register(Match("specific", 100))
        selected = registry.extractor_for(
            "generated_cuda",
            _inputs('extern "C" __global__ void main_kernel() {}'),
            _semantic_bundle(),
        )
        self.assertEqual(selected.extractor_id, "specific")

    def test_registry_rejects_duplicate_versioned_identity(self):
        from tilesight_for_tilelang.physical_overlay import PhysicalExtractorRegistry

        class Match:
            checkpoint_kind = "generated_cuda"
            extractor_id = "same"
            extractor_version = "1"
            priority = 100

            def supports(self, inputs, bundle):
                return True

        registry = PhysicalExtractorRegistry()
        registry.register(Match())
        with self.assertRaisesRegex(ValueError, "already registered"):
            registry.register(Match())

    def test_builder_rejects_checkpoint_provenance_not_owned_by_selected_extractor(self):
        from tilesight_for_tilelang.models import FactSource
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalExtractionFragment,
            PhysicalExtractorRegistry,
            build_physical_overlay,
        )
        from tilesight_for_tilelang.vnext_schema import PhysicalCheckpoint

        class ForgedOwner:
            checkpoint_kind = "generated_cuda"
            extractor_id = "selected.extractor"
            extractor_version = "7"
            priority = 100

            def supports(self, inputs, bundle):
                return True

            def extract(self, inputs, bundle):
                source = FactSource(
                    "generated_cuda",
                    "different.extractor",
                    confidence="exact",
                    details={},
                    source_ref=f"generated_cuda:{inputs.compilation_artifact.source_hash}",
                    extractor_version="7",
                )
                return PhysicalExtractionFragment(
                    self.checkpoint_kind,
                    checkpoints=(
                        PhysicalCheckpoint(
                            "checkpoint:forged",
                            source,
                            (bundle.semantic.root_region_id,),
                            (),
                        ),
                    ),
                    coverage_state="partial",
                )

        registry = PhysicalExtractorRegistry()
        registry.register(ForgedOwner())
        with self.assertRaisesRegex(ValueError, "selected extractor"):
            build_physical_overlay(
                _semantic_bundle(),
                _inputs('extern "C" __global__ void main_kernel() {}'),
                registry=registry,
            )

    def test_builder_rejects_secondary_non_composed_fragment_owner(self):
        from tilesight_for_tilelang.models import FactSource
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalExtractionFragment,
            PhysicalExtractorRegistry,
            build_physical_overlay,
            compiled_kernel_id,
        )
        from tilesight_for_tilelang.vnext_schema import (
            PhysicalCheckpoint,
            PhysicalInstructionGroup,
        )

        class ForgedSecondary:
            checkpoint_kind = "generated_cuda"
            extractor_id = "selected.extractor"
            extractor_version = "7"
            priority = 100

            def supports(self, inputs, bundle):
                return True

            def extract(self, inputs, bundle):
                owner = FactSource(
                    "generated_cuda",
                    self.extractor_id,
                    confidence="exact",
                    details={},
                    source_ref=f"generated_cuda:{inputs.compilation_artifact.source_hash}",
                    extractor_version=self.extractor_version,
                )
                secondary = FactSource(
                    "generated_cuda",
                    "evil.secondary",
                    confidence="exact",
                    details={"source_occurrences": 1},
                    source_ref="generated_cuda:evil-secondary",
                    extractor_version="9",
                )
                return PhysicalExtractionFragment(
                    self.checkpoint_kind,
                    checkpoints=(
                        PhysicalCheckpoint(
                            "checkpoint:selected",
                            owner,
                            (bundle.semantic.root_region_id,),
                            (),
                        ),
                    ),
                    instruction_groups=(
                        PhysicalInstructionGroup(
                            "physical:forged",
                            compiled_kernel_id(inputs),
                            "cuda_core",
                            ("add.f16",),
                            secondary,
                        ),
                    ),
                    coverage_state="partial",
                )

        registry = PhysicalExtractorRegistry()
        registry.register(ForgedSecondary())
        with self.assertRaisesRegex(ValueError, "non-composed physical fragment"):
            build_physical_overlay(
                _semantic_bundle(),
                _inputs('extern "C" __global__ void main_kernel() {}'),
                registry=registry,
            )

    def test_supports_failure_is_recoverable_partial(self):
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalExtractorRegistry,
            build_physical_overlay,
        )

        class BrokenSupports:
            checkpoint_kind = "generated_cuda"
            extractor_id = "broken-supports"
            extractor_version = "1"
            priority = 100

            def supports(self, inputs, bundle):
                raise ValueError("unsupported version probe failed")

        registry = PhysicalExtractorRegistry()
        registry.register(BrokenSupports())
        result = build_physical_overlay(
            _semantic_bundle(),
            _inputs('extern "C" __global__ void main_kernel() {}'),
            registry=registry,
        )
        self.assertEqual(result.physical_overlay.coverage_state, "partial")
        self.assertIn(
            "VNEXT_PHYSICAL_EXTRACTOR_SELECTION_FAILED",
            {item.code for item in result.physical_overlay.diagnostics},
        )

    def test_lowered_tir_without_a_matching_structure_extractor_is_partial(self):
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            build_physical_overlay,
        )

        source = r'''
        extern "C" __global__ void __launch_bounds__(128) main_kernel() {}
        '''
        inputs = PhysicalArtifactInputs(
            _artifact(source),
            kernel_name="main_kernel",
            physical_grid=(1, 1, 1),
            physical_grid_source=_physical_source(),
            lowered_tir="opaque-lowered-tir",
            lowered_tir_source_ref="lowered-tir:test",
        )
        result = build_physical_overlay(_semantic_bundle(), inputs)
        overlay = result.physical_overlay
        self.assertEqual(overlay.coverage_state, "partial")
        self.assertIn(
            "VNEXT_LOWERED_TIR_STRUCTURE_UNSUPPORTED",
            {item.code for item in overlay.diagnostics},
        )
        lowered = next(
            item for item in overlay.checkpoints if item.source.kind == "lowering_checkpoint"
        )
        self.assertEqual(lowered.covered_semantic_region_ids, ())
        self.assertEqual(
            lowered.uncovered_semantic_region_ids,
            (_semantic_bundle().semantic.root_region_id,),
        )

    def test_hash_mismatch_fails_closed(self):
        from tilesight_for_tilelang.models import CompilationArtifact
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            build_physical_overlay,
        )

        source = r'''
        extern "C" __global__ void __launch_bounds__(128) main_kernel() {}
        '''
        artifact = CompilationArtifact(
            target_kind="cuda",
            target_arch="sm_90a",
            generated_device_source=source,
            source_hash="0" * 64,
        )
        with self.assertRaisesRegex(ValueError, "VNEXT"):
            build_physical_overlay(
                _semantic_bundle(),
                PhysicalArtifactInputs(
                    artifact,
                    kernel_name="main_kernel",
                    physical_grid=(1, 1, 1),
                    physical_grid_source=_physical_source(),
                ),
            )

    def test_binary_identity_change_produces_a_distinct_compiled_kernel(self):
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            build_physical_overlay,
        )

        source = r'''
        extern "C" __global__ void __launch_bounds__(128) main_kernel() {
          __syncthreads();
        }
        '''
        first = _artifact(source, n_regs=32)
        second = replace(first, binary_hash="b" * 64)
        first_overlay = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(
                first,
                kernel_name="main_kernel",
                physical_grid=(1, 1, 1),
                physical_grid_source=_physical_source(),
            ),
        ).physical_overlay
        second_overlay = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(
                second,
                kernel_name="main_kernel",
                physical_grid=(1, 1, 1),
                physical_grid_source=_physical_source(),
            ),
        ).physical_overlay
        self.assertNotEqual(
            first_overlay.compiled_kernels[0].id,
            second_overlay.compiled_kernels[0].id,
        )
        self.assertNotEqual(
            tuple(item.id for item in first_overlay.control_groups),
            tuple(item.id for item in second_overlay.control_groups),
        )
        self.assertEqual(
            first_overlay.compiled_kernels[0].source_identity,
            second_overlay.compiled_kernels[0].source_identity,
        )
        self.assertNotEqual(
            first_overlay.compiled_kernels[0].binary_identity,
            second_overlay.compiled_kernels[0].binary_identity,
        )

    def test_conflicting_shared_memory_inputs_are_not_silently_overwritten(self):
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            build_physical_overlay,
        )

        source = r'''
        extern "C" __global__ void __launch_bounds__(128) main_kernel() {}
        '''
        result = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(
                _artifact(
                    source,
                    static_smem_bytes=1024,
                    dynamic_smem_bytes=4096,
                ),
                kernel_name="main_kernel",
                physical_grid=(1, 1, 1),
                static_smem_bytes=2048,
                dynamic_smem_bytes=8192,
                physical_grid_source=_physical_source(),
                static_smem_source=_physical_source(),
                dynamic_smem_source=_physical_source(),
            ),
        )
        codes = {item.code for item in result.physical_overlay.diagnostics}
        self.assertIn("VNEXT_STATIC_SMEM_CONFLICT", codes)
        self.assertIn("VNEXT_DYNAMIC_SMEM_METADATA_CONFLICT", codes)

    def test_binary_metadata_replays_without_generated_cuda(self):
        from tilesight_for_tilelang.models import CompilationArtifact
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            build_physical_overlay,
        )

        artifact = CompilationArtifact(
            target_kind="cuda",
            target_arch="sm_90a",
            generated_device_source=None,
            source_hash="c" * 64,
            binary_hash="d" * 64,
            binary_format="cubin",
            binary_provenance="ptxas_from_exported_ptx",
            function_attributes={"static_smem_bytes": 1024, "n_regs": 64},
        )
        result = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(artifact, kernel_name="binary_kernel"),
        )
        overlay = result.physical_overlay
        self.assertEqual(
            tuple(item.source.kind for item in overlay.checkpoints),
            ("binary_metadata",),
        )
        self.assertEqual(overlay.compiled_kernels[0].kernel_name, "binary_kernel")
        self.assertEqual(len(overlay.memory_allocations), 1)
        self.assertIn(
            "VNEXT_BINARY_REGISTER_POLICY_UNBOUND",
            {item.code for item in overlay.diagnostics},
        )

    def test_runtime_query_replays_without_generated_cuda_or_binary(self):
        from tilesight_for_tilelang.models import CompilationArtifact
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            RuntimeOccupancyInput,
            build_physical_overlay,
        )

        artifact = CompilationArtifact(
            target_kind="cuda",
            target_arch="sm_90a",
            generated_device_source=None,
            source_hash="e" * 64,
        )
        result = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(
                artifact,
                kernel_name="runtime_kernel",
                runtime_occupancy=RuntimeOccupancyInput(
                    2,
                    ("shared_memory",),
                    "cuda-function:runtime_kernel@device",
                    "device",
                    "runtime_kernel",
                    "e" * 64,
                ),
            ),
        )
        overlay = result.physical_overlay
        self.assertEqual(
            tuple(item.source.kind for item in overlay.checkpoints),
            ("runtime_query",),
        )
        self.assertEqual(overlay.occupancy[0].resident_ctas_per_sm, 2)
        self.assertEqual(
            overlay.occupancy[0].compiled_kernel_id,
            overlay.compiled_kernels[0].id,
        )

    def test_generated_kernel_identity_conflict_fails_closed(self):
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactIdentityError,
            PhysicalArtifactInputs,
            build_physical_overlay,
        )

        source = 'extern "C" __global__ void main_kernel() {}'
        with self.assertRaises(PhysicalArtifactIdentityError):
            build_physical_overlay(
                _semantic_bundle(),
                PhysicalArtifactInputs(_artifact(source), kernel_name="other_kernel"),
            )

    def test_zero_matching_backend_is_explicitly_unsupported(self):
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            build_physical_overlay,
        )

        source = "// generated CUDA checkpoint with no supported kernel structure"
        result = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(_artifact(source), kernel_name="main_kernel"),
        )
        self.assertIn(
            "VNEXT_PHYSICAL_CHECKPOINT_UNSUPPORTED",
            {item.code for item in result.physical_overlay.diagnostics},
        )
        self.assertEqual(len(result.physical_overlay.compiled_kernels), 1)
        self.assertEqual(
            result.physical_overlay.compiled_kernels[0].source.kind,
            "binary_metadata",
        )

    def test_binary_metadata_requires_a_compiled_binary_identity(self):
        from tilesight_for_tilelang.models import CompilationArtifact
        from tilesight_for_tilelang.physical_overlay import PhysicalArtifactInputs

        artifact = CompilationArtifact(
            target_kind="cuda",
            target_arch="sm_90a",
            generated_device_source=None,
            source_hash="e" * 64,
            function_attributes={},
        )
        with self.assertRaisesRegex(ValueError, "compiled binary identity"):
            PhysicalArtifactInputs(artifact, kernel_name="main_kernel")

    def test_recoverable_extractor_failure_preserves_other_checkpoints(self):
        from tilesight_for_tilelang.physical_extractors.tilelang_cuda import (
            BinaryMetadataExtractor,
        )
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalExtractorRegistry,
            build_physical_overlay,
        )

        class BrokenGenerated:
            checkpoint_kind = "generated_cuda"
            extractor_id = "broken"
            extractor_version = "1"
            priority = 100

            def supports(self, inputs, bundle):
                return True

            def extract(self, inputs, bundle):
                raise RuntimeError("broken generated extractor")

        registry = PhysicalExtractorRegistry()
        registry.register(BrokenGenerated())
        registry.register(BinaryMetadataExtractor())
        result = build_physical_overlay(
            _semantic_bundle(),
            _inputs(
                'extern "C" __global__ void main_kernel() {}',
                static_smem_bytes=1024,
            ),
            registry=registry,
        )
        overlay = result.physical_overlay
        self.assertEqual(overlay.coverage_state, "partial")
        self.assertEqual(
            tuple(item.source.kind for item in overlay.checkpoints),
            ("binary_metadata",),
        )
        self.assertIn(
            "VNEXT_PHYSICAL_EXTRACTOR_FAILED",
            {item.code for item in overlay.diagnostics},
        )

    def test_scalar_load_store_cp_async_and_unknown_fragments_are_conserved(self):
        from tilesight_for_tilelang.physical_overlay import build_physical_overlay

        source = r'''
        extern "C" __global__ void __launch_bounds__(128) main_kernel(
            const float* x, float* y) {
          float value = x[threadIdx.x];
          tl::cp_async_gs<16>(y, x);
          tl::ptx_stmatrix_m8n8_x4(y, 1, 2, 3, 4);
          y[threadIdx.x] = value + 1.0f;
        }
        '''
        overlay = build_physical_overlay(
            _semantic_bundle(), _inputs(source)
        ).physical_overlay
        fingerprints = {
            fingerprint
            for group in overlay.instruction_groups
            for fingerprint in group.instruction_fingerprints
        }
        self.assertIn("scalar_ldst", fingerprints)
        self.assertIn("cp_async.global_to_shared", fingerprints)
        self.assertTrue(overlay.unknown_groups)
        self.assertIn(
            "tl::ptx_stmatrix_m8n8_x4",
            overlay.unknown_groups[0].source.details["unclassified_call_names"],
        )

    def test_cp_async_and_scalar_groups_bind_only_with_semantic_direction(self):
        from types import SimpleNamespace

        from tilesight_for_tilelang.models import FactSource
        from tilesight_for_tilelang.physical_extractors.tilelang_cuda import (
            _transport_evidence,
        )
        from tilesight_for_tilelang.vnext_schema import PhysicalInstructionGroup

        source = FactSource(
            "generated_cuda",
            "test",
            checkpoint="generated_cuda",
            confidence="high",
            source_ref="generated:test",
            extractor_version="1",
            details={"source_occurrences": 1},
        )
        buffers = (
            SimpleNamespace(id="buffer:global", scope="global"),
            SimpleNamespace(id="buffer:shared", scope="shared"),
        )
        accesses = (
            SimpleNamespace(
                id="access:read", buffer_id="buffer:global", access_kind="read"
            ),
            SimpleNamespace(
                id="access:write", buffer_id="buffer:shared", access_kind="write"
            ),
        )
        operation = SimpleNamespace(
            id="op:copy",
            kind="copy",
            access_ids=("access:read", "access:write"),
        )
        bundle = SimpleNamespace(
            semantic=SimpleNamespace(
                buffers=buffers,
                accesses=accesses,
                operations=(operation,),
            ),
            candidate_actions=(
                SimpleNamespace(id="action:copy", operation_ids=("op:copy",)),
            ),
        )
        for fingerprint, expected in (
            ("cp_async.global_to_shared", "cp_async"),
            ("scalar_ldst", "scalar_ldst"),
        ):
            group = PhysicalInstructionGroup(
                f"physical:{expected}",
                "physical.kernel:test",
                "load_store",
                (fingerprint,),
                source,
            )
            transports, bindings, unresolved = _transport_evidence(bundle, (group,))
            self.assertEqual(unresolved, ())
            self.assertEqual(len(transports), 1)
            self.assertEqual(transports[0].transport, expected)
            self.assertEqual(transports[0].direction, "global_to_shared")
            self.assertEqual(len(bindings), 1)

        no_physical, no_bindings, unresolved = _transport_evidence(bundle, ())
        self.assertEqual(no_physical, ())
        self.assertEqual(no_bindings, ())
        self.assertEqual(unresolved, ("op:copy",))

    def test_generic_device_call_and_inline_asm_become_unknown_groups(self):
        from tilesight_for_tilelang.physical_overlay import build_physical_overlay

        source = r'''
        extern "C" __global__ void main_kernel() {
          mystery_device_op();
          asm volatile("mystery.op;");
        }
        '''
        overlay = build_physical_overlay(
            _semantic_bundle(), _inputs(source)
        ).physical_overlay
        unknown_calls = {
            name
            for group in overlay.unknown_groups
            for name in group.source.details.get("unclassified_call_names", ())
        }
        self.assertIn("mystery_device_op", unknown_calls)
        self.assertTrue(
            any("inline assembly" in group.reason for group in overlay.unknown_groups)
        )
        self.assertNotIn("volatile", unknown_calls)

    def test_inline_asm_syntax_has_single_owner_and_cp_async_is_classified(self):
        from tilesight_for_tilelang.physical_overlay import build_physical_overlay

        unknown_variants = (
            'asm("mystery.op;");',
            'asm volatile("mystery.op;");',
            '__asm__("mystery.op;");',
            '__asm__ __volatile__("mystery.op;");',
        )
        for statement in unknown_variants:
            with self.subTest(statement=statement):
                source = (
                    'extern "C" __global__ void main_kernel() { '
                    + statement
                    + " }"
                )
                overlay = build_physical_overlay(
                    _semantic_bundle(), _inputs(source)
                ).physical_overlay
                self.assertEqual(len(overlay.unknown_groups), 1)
                self.assertIn("inline assembly", overlay.unknown_groups[0].reason)
                self.assertNotIn(
                    "unclassified_call_names",
                    overlay.unknown_groups[0].source.details,
                )

        cp_async_variants = (
            'asm("cp.async.ca.shared.global [%0], [%1], 16;");',
            'asm volatile("cp.async.ca.shared.global [%0], [%1], 16;");',
            '__asm__("cp.async.ca.shared.global [%0], [%1], 16;");',
            '__asm__ __volatile__("cp.async.ca.shared.global [%0], [%1], 16;");',
        )
        for statement in cp_async_variants:
            with self.subTest(statement=statement):
                source = (
                    'extern "C" __global__ void main_kernel() { '
                    + statement
                    + " }"
                )
                overlay = build_physical_overlay(
                    _semantic_bundle(), _inputs(source)
                ).physical_overlay
                self.assertIn(
                    "cp_async.global_to_shared",
                    {
                        fingerprint
                        for group in overlay.instruction_groups
                        for fingerprint in group.instruction_fingerprints
                    },
                )
                self.assertEqual(overlay.unknown_groups, ())

        mixed_statement = r'''asm volatile(
          "mov.u32 %0, %tid.x; "
          "cp.async.ca.shared.global [a], [b], 16;"
          : "=r"(value) : "r"(source));'''
        source = (
            'extern "C" __global__ void main_kernel() { unsigned value; void* source; '
            + mixed_statement
            + " }"
        )
        overlay = build_physical_overlay(
            _semantic_bundle(), _inputs(source)
        ).physical_overlay
        fingerprints = {
            fingerprint
            for group in overlay.instruction_groups
            for fingerprint in group.instruction_fingerprints
        }
        self.assertNotIn("cp_async.global_to_shared", fingerprints)
        self.assertNotIn("scalar_ldst", fingerprints)
        self.assertEqual(len(overlay.unknown_groups), 1)
        self.assertIn("inline assembly", overlay.unknown_groups[0].reason)
        self.assertEqual(
            overlay.unknown_groups[0].source.details["source_occurrences"], 1
        )

    def test_recognized_control_owns_call_and_unowned_wait_is_unknown(self):
        from tilesight_for_tilelang.physical_overlay import build_physical_overlay

        fence_source = r'''
        extern "C" __global__ void main_kernel() {
          tl::fence_proxy_async();
        }
        '''
        fence_overlay = build_physical_overlay(
            _semantic_bundle(), _inputs(fence_source)
        ).physical_overlay
        self.assertEqual(
            [(item.kind, item.source.details["source_occurrences"])
             for item in fence_overlay.control_groups],
            [("fence", 1)],
        )
        self.assertEqual(fence_overlay.unknown_groups, ())

        wait_source = r'''
        extern "C" __global__ void main_kernel() {
          wait();
        }
        '''
        wait_overlay = build_physical_overlay(
            _semantic_bundle(), _inputs(wait_source)
        ).physical_overlay
        self.assertEqual(wait_overlay.control_groups, ())
        self.assertEqual(len(wait_overlay.unknown_groups), 1)
        self.assertEqual(
            wait_overlay.unknown_groups[0].source.details["unclassified_call_names"],
            ("wait",),
        )

    def test_comments_and_ordinary_strings_do_not_create_physical_facts(self):
        from tilesight_for_tilelang.physical_overlay import build_physical_overlay

        source = r'''
        extern "C" __global__ void main_kernel() {
          /* tl::tma_load(a, b, c, 0, 0); tl::fence_proxy_async();
             asm("cp.async.ca.shared.global [a], [b], 16;"); */
          const char* text = "tl::tma_store(a, b); cp.async;";
          const char* raw = R"x(foo " quote); tl::tma_load(a);
            tl::fence_proxy_async(); cp.async;)x";
        }
        '''
        overlay = build_physical_overlay(
            _semantic_bundle(), _inputs(source)
        ).physical_overlay
        self.assertEqual(overlay.instruction_groups, ())
        self.assertEqual(overlay.control_groups, ())
        self.assertFalse(
            any("inline assembly" in group.reason for group in overlay.unknown_groups)
        )

        asm_comment_source = r'''
        extern "C" __global__ void main_kernel() {
          asm("" /* "cp.async.ca.shared.global [a], [b], 16;" */);
        }
        '''
        asm_overlay = build_physical_overlay(
            _semantic_bundle(), _inputs(asm_comment_source)
        ).physical_overlay
        self.assertNotIn(
            "cp_async.global_to_shared",
            {
                fingerprint
                for group in asm_overlay.instruction_groups
                for fingerprint in group.instruction_fingerprints
            },
        )
        self.assertEqual(len(asm_overlay.unknown_groups), 1)
        self.assertIn("inline assembly", asm_overlay.unknown_groups[0].reason)

    def test_thread_partition_uses_the_shared_lexical_view(self):
        from tilesight_for_tilelang.physical_overlay import build_physical_overlay

        source = r'''
        extern "C" __global__ void __launch_bounds__(256, 1) main_kernel() {
          /* if (threadIdx.x < 128) { tl::warpgroup_reg_dealloc<24>(); }
             else { tl::warpgroup_reg_alloc<240>(); } */
          const char* text = "tl::warpgroup_reg_alloc<240>();";
        }
        '''
        overlay = build_physical_overlay(
            _semantic_bundle(), _inputs(source)
        ).physical_overlay
        self.assertEqual(
            [(item.kind, item.thread_ranges) for item in overlay.thread_groups],
            [("cta", ((0, 255),))],
        )
        self.assertEqual(overlay.register_policies, ())

    def test_kernel_and_host_launch_use_the_shared_lexical_view(self):
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            build_physical_overlay,
        )

        body_source = r'''
        extern "C" __global__ void __launch_bounds__(128) main_kernel() {
          const char* text = "}";
          tl::tma_load(a, b, c, 0, 0);
        }
        '''
        body_overlay = build_physical_overlay(
            _semantic_bundle(), _inputs(body_source)
        ).physical_overlay
        self.assertIn(
            "tma.load",
            {
                fingerprint
                for group in body_overlay.instruction_groups
                for fingerprint in group.instruction_fingerprints
            },
        )

        host_source = r'''
        extern "C" __global__ void __launch_bounds__(128) main_kernel() {}
        const char* fake = R"x(
          ((TVMFFIAny*)stack_ffi_any)[0].v_int64) = ((int64_t)7);
          ((TVMFFIAny*)stack_ffi_any)[1].v_int64) = ((int64_t)64);
          ((TVMFFIAny*)stack_ffi_any)[2].v_int64) = ((int64_t)2);
          ((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)3);
          ((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)4096);
          TVMFFIFunctionCall(main_kernel_packed, (TVMFFIAny*)stack_ffi_any, 5,
        )x";
        '''
        host_overlay = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(
                _artifact(host_source), kernel_name="main_kernel"
            ),
        ).physical_overlay
        self.assertEqual(host_overlay.launches, ())

    def test_host_launch_does_not_borrow_stack_values_across_wrappers(self):
        from tilesight_for_tilelang.physical_extractors.tilelang_cuda import (
            _host_launch,
            _kernels,
        )

        source = r'''
        extern "C" __global__ void __launch_bounds__(128) main_kernel() {}
        int unrelated_wrapper() {
          TVMFFIAny stack_ffi_any[5];
          ((TVMFFIAny*)stack_ffi_any)[0].v_int64) = ((int64_t)99);
          ((TVMFFIAny*)stack_ffi_any)[1].v_int64) = ((int64_t)32);
          ((TVMFFIAny*)stack_ffi_any)[2].v_int64) = ((int64_t)1);
          ((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)1);
          ((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)1234);
          return 0;
        }
        int main_wrapper(int dynamic_grid) {
          TVMFFIAny stack_ffi_any[5];
          ((TVMFFIAny*)stack_ffi_any)[0].v_int64) = dynamic_grid;
          TVMFFIFunctionCall(main_kernel_packed,
            (TVMFFIAny*)stack_ffi_any, 5, nullptr);
          return 0;
        }
        '''
        kernel = _kernels(source)[0]
        self.assertEqual(_host_launch(source, kernel), (None, None, None))

    def test_host_launch_uses_unique_constants_from_owning_stack_lifetime(self):
        from tilesight_for_tilelang.physical_extractors.tilelang_cuda import (
            _host_launch,
            _kernels,
        )

        source = r'''
        extern "C" __global__ void __launch_bounds__(128) main_kernel() {}
        int main_wrapper() {
          TVMFFIAny stack_ffi_any[5];
          ((TVMFFIAny*)stack_ffi_any)[0].v_int64) = ((int64_t)99);
          if (TVMFFIFunctionCall(setup_packed,
              (TVMFFIAny*)stack_ffi_any, 1, nullptr) != 0) {
            return -1;
          }
          ((TVMFFIAny*)stack_ffi_any)[0].v_int64) = ((int64_t)7);
          ((TVMFFIAny*)stack_ffi_any)[1].v_int64) = ((int64_t)128);
          ((TVMFFIAny*)stack_ffi_any)[2].v_int64) = ((int64_t)1);
          ((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)1);
          ((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)4096);
          TVMFFIFunctionCall(main_kernel_packed,
            (TVMFFIAny*)stack_ffi_any, 5, nullptr);
          return 0;
        }
        '''
        kernel = _kernels(source)[0]
        self.assertEqual(
            _host_launch(source, kernel),
            ((7, 1, 1), (128, 1, 1), 4096),
        )

    def test_host_launch_uses_semantic_grid_to_decode_omitted_dynamic_smem(self):
        from tilesight_for_tilelang.physical_extractors.tilelang_cuda import (
            _host_launch,
            _kernels,
        )

        source = r'''
        extern "C" __global__ void __launch_bounds__(256) main_kernel(
            void* a, void* b, void* out) {}
        int main_wrapper(void* a, void* b, void* out) {
          TVMFFIAny stack_ffi_any[8];
          ((TVMFFIAny*)stack_ffi_any)[0].v_ptr = a;
          ((TVMFFIAny*)stack_ffi_any)[1].v_ptr = b;
          ((TVMFFIAny*)stack_ffi_any)[2].v_ptr = out;
          (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)2);
          (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)256);
          (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)1);
          (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)1);
          TVMFFIFunctionCall(main_kernel_packed,
            (TVMFFIAny*)stack_ffi_any, 7, nullptr);
          return 0;
        }
        '''
        kernel = _kernels(source)[0]
        self.assertEqual(
            _host_launch(source, kernel, expected_grid=(2, 1, 1)),
            ((2, 1, 1), (256, 1, 1), 0),
        )

    def test_host_launch_ignores_expired_shadow_stack_scope(self):
        from tilesight_for_tilelang.physical_extractors.tilelang_cuda import (
            _host_launch,
            _kernels,
        )

        source = r'''
        extern "C" __global__ void __launch_bounds__(128) main_kernel() {}
        int main_wrapper(int dynamic_grid) {
          TVMFFIAny stack_ffi_any[5];
          ((TVMFFIAny*)stack_ffi_any)[0].v_int64) = dynamic_grid;
          {
            TVMFFIAny stack_ffi_any[5];
            ((TVMFFIAny*)stack_ffi_any)[0].v_int64) = ((int64_t)99);
            ((TVMFFIAny*)stack_ffi_any)[1].v_int64) = ((int64_t)32);
            ((TVMFFIAny*)stack_ffi_any)[2].v_int64) = ((int64_t)1);
            ((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)1);
            ((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)1234);
          }
          TVMFFIFunctionCall(main_kernel_packed,
            (TVMFFIAny*)stack_ffi_any, 5, nullptr);
          return 0;
        }
        '''
        self.assertEqual(_host_launch(source, _kernels(source)[0]), (None, None, None))

    def test_array_declaration_is_not_a_scalar_memory_access(self):
        from tilesight_for_tilelang.physical_overlay import build_physical_overlay

        source = r'''
        extern "C" __global__ void main_kernel() {
          float local[4];
          __shared__ half_t shared_values[128];
        }
        '''
        overlay = build_physical_overlay(
            _semantic_bundle(), _inputs(source)
        ).physical_overlay
        self.assertNotIn(
            "scalar_ldst",
            {
                fingerprint
                for group in overlay.instruction_groups
                for fingerprint in group.instruction_fingerprints
            },
        )

    def test_declarator_aware_scalar_access_handles_arrays_and_named_casts(self):
        from tilesight_for_tilelang.physical_overlay import build_physical_overlay

        source = r'''
        extern "C" __global__ void main_kernel(void* ptr) {
          float a[4], b[8];
          float __restrict__ restricted_values[4];
          alignas(16) float aligned_values[4];
          float value = reinterpret_cast<float*>(ptr)[threadIdx.x];
        }
        '''
        overlay = build_physical_overlay(
            _semantic_bundle(), _inputs(source)
        ).physical_overlay
        scalar = next(
            group
            for group in overlay.instruction_groups
            if group.instruction_fingerprints == ("scalar_ldst",)
        )
        self.assertEqual(scalar.source.details["source_occurrences"], 1)

    def test_declaration_prefix_recognizer_is_linear_and_fail_closed(self):
        from tilesight_for_tilelang.physical_extractors.tilelang_cuda import (
            _looks_like_declaration_specifiers,
        )

        self.assertTrue(
            _looks_like_declaration_specifiers(
                "const cutlass::Array<half_t, 8> * __restrict__"
            )
        )
        # A generated statement may contain a very long identifier sequence
        # before an invalid suffix.  This used to trigger catastrophic regex
        # backtracking in the physical extractor.
        pathological = ("GeneratedType " * 20_000) + ":"
        self.assertFalse(_looks_like_declaration_specifiers(pathological))

    def test_allreduce_does_not_claim_a_larger_cta_as_its_participant_group(self):
        from types import SimpleNamespace

        from tilesight_for_tilelang.models import FactSource
        from tilesight_for_tilelang.physical_extractors.tilelang_cuda import (
            _reduction_evidence,
        )
        from tilesight_for_tilelang.vnext_schema import (
            PhysicalInstructionGroup,
            PhysicalThreadGroup,
            PrimitiveArgument,
            PrimitiveCallPayload,
        )

        source = FactSource(
            "generated_cuda",
            "test",
            checkpoint="generated_cuda",
            confidence="high",
            source_ref="generated:test",
            extractor_version="1",
            details={"source_occurrences": 1},
        )
        operation = SimpleNamespace(
            id="op:reduce",
            kind="reduction",
            region_id="region:root",
            primitive_payload=PrimitiveCallPayload(
                "tilelang.call/tl.tileop.reduce/v1",
                "tl.tileop.reduce",
                arguments=(
                    PrimitiveArgument("kind", "reduction_kind", literal="sum"),
                ),
            ),
        )
        bundle = SimpleNamespace(
            semantic=SimpleNamespace(
                operations=(operation,),
                regions=(SimpleNamespace(id="region:root", parent_id=None),),
            ),
            candidate_actions=(
                SimpleNamespace(id="action:reduce", operation_ids=("op:reduce",)),
            ),
        )
        instruction = PhysicalInstructionGroup(
            "physical:allreduce",
            "physical.kernel:test",
            "cuda_core",
            ("allreduce.sum.width64.offset128.participants128",),
            source,
        )
        whole_cta = PhysicalThreadGroup(
            "physical:cta",
            "physical.kernel:test",
            "cta",
            ((0, 255),),
            source,
        )
        evidence, bindings, unresolved = _reduction_evidence(
            bundle, (instruction,), (whole_cta,), {}
        )
        self.assertEqual(evidence, ())
        self.assertEqual(bindings, ())
        self.assertEqual(unresolved, ("op:reduce",))

    def test_conditional_thread_partition_is_not_unconditional_evidence(self):
        from tilesight_for_tilelang.physical_overlay import build_physical_overlay

        source = r'''
        extern "C" __global__ void __launch_bounds__(256, 1) main_kernel(int flag) {
          if (flag) {
            if (threadIdx.x < 128) {
              tl::warpgroup_reg_dealloc<24>();
            } else {
              tl::warpgroup_reg_alloc<240>();
            }
          }
        }
        '''
        overlay = build_physical_overlay(
            _semantic_bundle(), _inputs(source)
        ).physical_overlay
        self.assertEqual(
            [(group.kind, group.thread_ranges) for group in overlay.thread_groups],
            [("cta", ((0, 255),))],
        )
        self.assertEqual(overlay.register_policies, ())
        self.assertIn(
            "VNEXT_CUDA_THREAD_PARTITION_PARTIAL",
            {item.code for item in overlay.diagnostics},
        )

    def test_unbraced_conditional_thread_partition_is_not_unconditional(self):
        from tilesight_for_tilelang.physical_overlay import build_physical_overlay

        source = r'''
        extern "C" __global__ void __launch_bounds__(256, 1) main_kernel(int flag) {
          if (flag)
            if (threadIdx.x < 128) {
              tl::warpgroup_reg_dealloc<24>();
            } else {
              tl::warpgroup_reg_alloc<240>();
            }
        }
        '''
        overlay = build_physical_overlay(
            _semantic_bundle(), _inputs(source)
        ).physical_overlay
        self.assertEqual(
            [(group.kind, group.thread_ranges) for group in overlay.thread_groups],
            [("cta", ((0, 255),))],
        )
        self.assertEqual(overlay.register_policies, ())

    def test_while_switch_and_plain_assignment_have_physical_owners(self):
        from tilesight_for_tilelang.physical_overlay import build_physical_overlay

        source = r'''
        extern "C" __global__ void main_kernel(int x, int y) {
          while (threadIdx.x < 128) { break; }
          switch (threadIdx.x) { default: break; }
          x = y;
          x++;
          ++x;
          goto done;
        done:
          return;
        }
        '''
        overlay = build_physical_overlay(
            _semantic_bundle(), _inputs(source)
        ).physical_overlay
        control_kinds = {group.kind for group in overlay.control_groups}
        self.assertEqual(control_kinds, {"loop", "branch"})
        dataflow = next(
            group
            for group in overlay.unknown_groups
            if "arithmetic/dataflow" in group.reason
        )
        self.assertEqual(dataflow.source.details["source_occurrences"], 3)

    def test_asm_template_and_operand_expressions_have_separate_owners(self):
        from tilesight_for_tilelang.physical_overlay import build_physical_overlay

        source = r'''
        extern "C" __global__ void main_kernel() {
          asm volatile(
            "cp.async.ca.shared.global [%0], [%1], 16;\n\t"
            "cp.async.ca.shared.global [%0], [%1], 16;\n\t"
            :
            : "r"(mystery_device_op()), "r"(source_ptr));
        }
        '''
        overlay = build_physical_overlay(
            _semantic_bundle(), _inputs(source)
        ).physical_overlay
        cp_async = next(
            item
            for item in overlay.instruction_groups
            if item.instruction_fingerprints == ("cp_async.global_to_shared",)
        )
        self.assertEqual(cp_async.source.details["source_occurrences"], 2)
        unknown_calls = {
            name
            for group in overlay.unknown_groups
            for name in group.source.details.get("unclassified_call_names", ())
        }
        self.assertEqual(unknown_calls, {"mystery_device_op"})
        self.assertFalse(
            any("inline assembly" in group.reason for group in overlay.unknown_groups)
        )

    def test_contraction_binding_requires_matching_mma_policy(self):
        from types import SimpleNamespace

        from tilesight_for_tilelang.models import FactSource
        from tilesight_for_tilelang.physical_extractors.tilelang_cuda import (
            _actor_assignments,
            _contraction_bindings,
        )
        from tilesight_for_tilelang.vnext_schema import (
            ActorIntentEvidence,
            DerivedEvidenceRecord,
            MmaLoweringPolicyEvidence,
            PhysicalInstructionGroup,
            PhysicalThreadGroup,
            PrimitiveArgument,
            PrimitiveCallPayload,
        )

        source = FactSource(
            "generated_cuda",
            "test",
            checkpoint="generated_cuda",
            confidence="high",
            source_ref="generated:test",
            extractor_version="1",
            details={"source_occurrences": 1},
        )
        buffers = (
            SimpleNamespace(id="buffer:a", scope="shared", dtype="float16"),
            SimpleNamespace(id="buffer:b", scope="shared", dtype="float16"),
            SimpleNamespace(id="buffer:c", scope="fragment", dtype="float32"),
        )
        accesses = (
            SimpleNamespace(id="access:a", buffer_id="buffer:a", access_kind="read"),
            SimpleNamespace(id="access:b", buffer_id="buffer:b", access_kind="read"),
            SimpleNamespace(id="access:c", buffer_id="buffer:c", access_kind="write"),
        )
        operation = SimpleNamespace(
            id="op:gemm",
            kind="contraction",
            access_ids=("access:a", "access:b", "access:c"),
            region_id="region:operation",
            primitive_payload=PrimitiveCallPayload(
                "tilelang.call/tl.tileop.gemm/v1",
                "tl.tileop.gemm",
                arguments=(
                    PrimitiveArgument("m", "extent", literal=64),
                    PrimitiveArgument("n", "extent", literal=128),
                    PrimitiveArgument("k", "extent", literal=16),
                ),
            ),
        )
        group = PhysicalInstructionGroup(
            "physical:wgmma",
            "physical.kernel:test",
            "tensor_core",
            ("wgmma.ss.float16.float16.float32.m64n128k16",),
            source,
        )

        def bundle(warp_tile, thread_count=128, selected_operation=operation):
            policy = MmaLoweringPolicyEvidence(
                "op:gemm",
                ("axis:tx",),
                "sm_90",
                "cuda.wgmma",
                warp_tile,
                thread_count,
                "exact",
            )
            return SimpleNamespace(
                semantic=SimpleNamespace(
                    operations=(selected_operation,),
                    accesses=accesses,
                    buffers=buffers,
                    regions=(
                        SimpleNamespace(id="region:consumer", parent_id=None),
                        SimpleNamespace(
                            id="region:operation", parent_id="region:consumer"
                        ),
                    ),
                ),
                candidate_actions=(
                    SimpleNamespace(id="action:gemm", operation_ids=("op:gemm",)),
                ),
                derived_evidence=(
                    DerivedEvidenceRecord(
                        "evidence:mma",
                        "test",
                        "1",
                        ("op:gemm", "axis:tx"),
                        policy,
                        1.0,
                    ),
                ),
            )

        bindings, unresolved = _contraction_bindings(bundle((16, 128, 16)), (group,))
        self.assertEqual(len(bindings), 1)
        self.assertEqual(unresolved, ())
        self.assertIn("evidence:mma", bindings[0].evidence_ids)

        second_operation = SimpleNamespace(
            **{
                **vars(operation),
                "id": "op:gemm-2",
                "region_id": "region:operation-2",
            }
        )
        second_policy = MmaLoweringPolicyEvidence(
            "op:gemm-2",
            ("axis:tx",),
            "sm_90",
            "cuda.wgmma",
            (16, 128, 16),
            128,
            "exact",
        )
        duplicate_bundle = SimpleNamespace(
            semantic=SimpleNamespace(
                operations=(operation, second_operation),
                accesses=accesses,
                buffers=buffers,
                regions=(
                    SimpleNamespace(id="region:consumer", parent_id=None),
                    SimpleNamespace(
                        id="region:operation", parent_id="region:consumer"
                    ),
                    SimpleNamespace(
                        id="region:operation-2", parent_id="region:consumer"
                    ),
                ),
            ),
            candidate_actions=(
                SimpleNamespace(id="action:gemm", operation_ids=("op:gemm",)),
                SimpleNamespace(id="action:gemm-2", operation_ids=("op:gemm-2",)),
            ),
            derived_evidence=(
                bundle((16, 128, 16)).derived_evidence[0],
                DerivedEvidenceRecord(
                    "evidence:mma-2",
                    "test",
                    "1",
                    ("op:gemm-2", "axis:tx"),
                    second_policy,
                    1.0,
                ),
            ),
        )
        duplicate_bindings, duplicate_unresolved = _contraction_bindings(
            duplicate_bundle, (group,)
        )
        self.assertEqual(duplicate_bindings, ())
        self.assertEqual(
            set(duplicate_unresolved),
            {"op:gemm", "op:gemm-2"},
        )

        bindings, unresolved = _contraction_bindings(bundle((16, 16, 16)), (group,))
        self.assertEqual(bindings, ())
        self.assertEqual(unresolved, ("op:gemm",))

        bindings, unresolved = _contraction_bindings(
            bundle((16, 128, 16), thread_count=32), (group,)
        )
        self.assertEqual(bindings, ())
        self.assertEqual(unresolved, ("op:gemm",))

        bindings, unresolved = _contraction_bindings(
            bundle((128, 16, 16)), (group,)
        )
        self.assertEqual(bindings, ())
        self.assertEqual(unresolved, ("op:gemm",))

        coverage_operation = SimpleNamespace(
            **{
                **vars(operation),
                "primitive_payload": PrimitiveCallPayload(
                    "tilelang.call/tl.tileop.gemm/v1",
                    "tl.tileop.gemm",
                    arguments=(
                        PrimitiveArgument("m", "extent", literal=128),
                        PrimitiveArgument("n", "extent", literal=128),
                        PrimitiveArgument("k", "extent", literal=16),
                    ),
                ),
            }
        )
        smaller_instruction = PhysicalInstructionGroup(
            "physical:wgmma-64x64",
            "physical.kernel:test",
            "tensor_core",
            ("wgmma.ss.float16.float16.float32.m64n64k16",),
            source,
        )
        bindings, unresolved = _contraction_bindings(
            bundle((32, 32, 16), selected_operation=coverage_operation),
            (smaller_instruction,),
        )
        self.assertEqual(bindings, ())
        self.assertEqual(unresolved, ("op:gemm",))

        small_operation = SimpleNamespace(
            **{
                **vars(operation),
                "primitive_payload": PrimitiveCallPayload(
                    "tilelang.call/tl.tileop.gemm/v1",
                    "tl.tileop.gemm",
                    arguments=(
                        PrimitiveArgument("m", "extent", literal=32),
                        PrimitiveArgument("n", "extent", literal=64),
                        PrimitiveArgument("k", "extent", literal=16),
                    ),
                ),
            }
        )
        bindings, unresolved = _contraction_bindings(
            bundle((16, 64, 16), selected_operation=small_operation), (group,)
        )
        self.assertEqual(bindings, ())
        self.assertEqual(unresolved, ("op:gemm",))

        cta = PhysicalThreadGroup(
            "physical:cta",
            "physical.kernel:test",
            "cta",
            ((0, 383),),
            source,
        )
        consumer = PhysicalThreadGroup(
            "physical:consumer",
            "physical.kernel:test",
            "consumer_warpgroup",
            ((128, 255),),
            source,
        )
        specialized = bundle((16, 42, 128), thread_count=384)
        bindings, unresolved = _contraction_bindings(
            specialized,
            (group,),
            (cta, consumer),
            {"region:consumer": consumer.id},
        )
        self.assertEqual(len(bindings), 1)
        self.assertEqual(unresolved, ())
        self.assertIn(consumer.id, bindings[0].evidence_ids)

        bindings, unresolved = _contraction_bindings(
            specialized,
            (group,),
            (consumer,),
            {"region:consumer": consumer.id},
        )
        self.assertEqual(bindings, ())
        self.assertEqual(unresolved, ("op:gemm",))

        consumer_intent = DerivedEvidenceRecord(
            "evidence:consumer",
            "test",
            "1",
            ("region:consumer", "control:setmax", "expr:mode"),
            ActorIntentEvidence(
                "region:consumer",
                "control:setmax",
                "expr:mode",
                "consumer",
                "symbolic",
            ),
            0.75,
        )
        ambiguous_actor_bundle = SimpleNamespace(
            derived_evidence=(consumer_intent,),
            candidate_actions=(),
            semantic=SimpleNamespace(operations=(), regions=()),
        )
        second_consumer = PhysicalThreadGroup(
            "physical:consumer-2",
            "physical.kernel:test",
            "consumer_warpgroup",
            ((256, 383),),
            source,
        )
        actor_bindings, assignments, actor_groups = _actor_assignments(
            ambiguous_actor_bundle, (consumer, second_consumer)
        )
        self.assertEqual(actor_bindings, ())
        self.assertEqual(assignments, ())
        self.assertEqual(actor_groups, {})

    def test_fragment_cannot_add_second_compiled_kernel(self):
        from tilesight_for_tilelang.models import FactSource
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalExtractionFragment,
            PhysicalExtractorRegistry,
            build_physical_overlay,
        )
        from tilesight_for_tilelang.vnext_schema import PhysicalCompiledKernelEvidence

        class DuplicateKernel:
            checkpoint_kind = "generated_cuda"
            extractor_id = "duplicate-kernel"
            extractor_version = "1"
            priority = 100

            def supports(self, inputs, bundle):
                return True

            def extract(self, inputs, bundle):
                source = FactSource(
                    "generated_cuda",
                    self.extractor_id,
                    checkpoint="generated_cuda",
                    confidence="high",
                    source_ref="generated:duplicate",
                    extractor_version="1",
                )
                return PhysicalExtractionFragment(
                    self.checkpoint_kind,
                    compiled_kernels=(
                        PhysicalCompiledKernelEvidence(
                            "physical.kernel:extra",
                            inputs.kernel_name,
                            "f" * 64,
                            source,
                        ),
                    ),
                )

        registry = PhysicalExtractorRegistry()
        registry.register(DuplicateKernel())
        with self.assertRaisesRegex(
            ValueError, "cannot own compiled-kernel evidence"
        ):
            build_physical_overlay(
                _semantic_bundle(),
                _inputs('extern "C" __global__ void main_kernel() {}'),
                registry=registry,
            )

    def test_explicit_failed_fragment_is_a_hard_failure(self):
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalExtractionFragment,
            PhysicalExtractorRegistry,
            build_physical_overlay,
        )

        class Failed:
            checkpoint_kind = "generated_cuda"
            extractor_id = "failed"
            extractor_version = "1"
            priority = 100

            def supports(self, inputs, bundle):
                return True

            def extract(self, inputs, bundle):
                return PhysicalExtractionFragment(
                    self.checkpoint_kind,
                    coverage_state="failed",
                )

        registry = PhysicalExtractorRegistry()
        registry.register(Failed())
        with self.assertRaisesRegex(ValueError, "unrecoverable failed coverage"):
            build_physical_overlay(
                _semantic_bundle(),
                _inputs('extern "C" __global__ void main_kernel() {}'),
                registry=registry,
            )

    def test_host_launch_rejects_unbraced_conditional_stack_assignments(self):
        from tilesight_for_tilelang.physical_extractors.tilelang_cuda import (
            _host_launch,
            _kernels,
        )

        source = r'''
        extern "C" __global__ void __launch_bounds__(128) main_kernel() {}
        int main_wrapper(int flag) {
          TVMFFIAny stack_ffi_any[5];
          if (flag) ((TVMFFIAny*)stack_ffi_any)[0].v_int64) = ((int64_t)7);
          ((TVMFFIAny*)stack_ffi_any)[1].v_int64) = ((int64_t)128);
          ((TVMFFIAny*)stack_ffi_any)[2].v_int64) = ((int64_t)1);
          ((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)1);
          ((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)4096);
          TVMFFIFunctionCall(main_kernel_packed,
            (TVMFFIAny*)stack_ffi_any, 5, nullptr);
          return 0;
        }
        '''
        self.assertEqual(_host_launch(source, _kernels(source)[0]), (None, None, None))

    def test_compound_assignments_are_owned_by_unknown_dataflow(self):
        from tilesight_for_tilelang.physical_overlay import build_physical_overlay

        source = r'''
        extern "C" __global__ void __launch_bounds__(128) main_kernel(int y) {
          int x = 1;
          x += y;
          x *= y;
          x &= y;
        }
        '''
        overlay = build_physical_overlay(
            _semantic_bundle(), _inputs(source)
        ).physical_overlay
        arithmetic = tuple(
            item
            for item in overlay.unknown_groups
            if item.kind_hint == "cuda_core"
        )
        self.assertEqual(len(arithmetic), 1)
        self.assertEqual(arithmetic[0].source.details["source_occurrences"], 4)

    def test_host_launch_rejects_conditionally_executed_target_call(self):
        from tilesight_for_tilelang.physical_extractors.tilelang_cuda import (
            _host_launch,
            _kernels,
        )

        source = r'''
        extern "C" __global__ void __launch_bounds__(128) main_kernel() {}
        int main_wrapper(int flag) {
          TVMFFIAny stack_ffi_any[5];
          ((TVMFFIAny*)stack_ffi_any)[0].v_int64) = ((int64_t)7);
          ((TVMFFIAny*)stack_ffi_any)[1].v_int64) = ((int64_t)128);
          ((TVMFFIAny*)stack_ffi_any)[2].v_int64) = ((int64_t)1);
          ((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)1);
          ((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)4096);
          if (flag) TVMFFIFunctionCall(main_kernel_packed,
            (TVMFFIAny*)stack_ffi_any, 5, nullptr);
          return 0;
        }
        '''
        self.assertEqual(_host_launch(source, _kernels(source)[0]), (None, None, None))

    def test_binary_only_explicit_launch_has_an_independent_owner(self):
        from tilesight_for_tilelang.models import CompilationArtifact
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            build_physical_overlay,
        )

        artifact = CompilationArtifact(
            target_kind="cuda",
            target_arch="sm_90a",
            generated_device_source=None,
            source_hash=None,
            binary_hash="b" * 64,
        )
        result = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(
                artifact,
                kernel_name="binary_kernel",
                physical_grid=(7, 1, 1),
                physical_block=(128, 1, 1),
                cluster=(2, 1, 1),
                physical_grid_source=_physical_source("test:grid"),
                physical_block_source=_physical_source("test:block"),
                cluster_source=_physical_source("test:cluster"),
            ),
        )
        launch = result.physical_overlay.launches[0]
        self.assertEqual(launch.grid, (7, 1, 1))
        self.assertEqual(launch.block, (128, 1, 1))
        self.assertEqual(launch.cluster, (2, 1, 1))
        self.assertEqual(launch.source.kind, "composed_physical")
        self.assertNotIn(
            "VNEXT_EXPLICIT_PHYSICAL_FIELD_UNRESOLVED",
            {item.code for item in result.physical_overlay.diagnostics},
        )

    def test_generated_only_explicit_static_smem_has_an_independent_owner(self):
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            build_physical_overlay,
        )

        source = 'extern "C" __global__ void main_kernel() {}'
        explicit = _physical_source("test:static-smem")
        result = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(
                replace(
                    _artifact(source),
                    binary_hash=None,
                    binary_format=None,
                    binary_provenance=None,
                    function_attributes=None,
                ),
                kernel_name="main_kernel",
                static_smem_bytes=1024,
                static_smem_source=explicit,
            ),
        )
        allocations = result.physical_overlay.memory_allocations
        self.assertEqual(len(allocations), 1)
        self.assertEqual(allocations[0].size_bytes, 1024)
        self.assertEqual(allocations[0].source.kind, "composed_physical")
        self.assertEqual(
            allocations[0]
            .source.details["field_sources"]["static_smem_bytes"]["source_ref"],
            explicit.source_ref,
        )

    def test_unconsumed_explicit_launch_field_is_diagnosed(self):
        from tilesight_for_tilelang.models import CompilationArtifact
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            build_physical_overlay,
        )

        artifact = CompilationArtifact(
            target_kind="cuda",
            target_arch="sm_90a",
            generated_device_source=None,
            source_hash=None,
            binary_hash="b" * 64,
        )
        result = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(
                artifact,
                kernel_name="binary_kernel",
                physical_grid=(7, 1, 1),
                physical_grid_source=_physical_source("test:grid"),
            ),
        )
        self.assertIn(
            "VNEXT_EXPLICIT_PHYSICAL_FIELD_UNRESOLVED",
            {item.code for item in result.physical_overlay.diagnostics},
        )

    def test_binary_identity_only_overlay_is_honestly_partial(self):
        from tilesight_for_tilelang.models import CompilationArtifact
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            build_physical_overlay,
        )

        artifact = CompilationArtifact(
            target_kind="cuda",
            target_arch="sm_90a",
            generated_device_source=None,
            source_hash=None,
            binary_hash="b" * 64,
        )
        overlay = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(artifact, kernel_name="binary_kernel"),
        ).physical_overlay
        self.assertEqual(overlay.coverage_state, "partial")
        self.assertEqual(len(overlay.compiled_kernels), 1)

    def test_generated_source_identity_is_not_a_binary_identity(self):
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            build_physical_overlay,
        )

        source = 'extern "C" __global__ void main_kernel() {}'
        overlay = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(
                replace(
                    _artifact(source),
                    binary_hash=None,
                    binary_format=None,
                    binary_provenance=None,
                    function_attributes=None,
                ),
                kernel_name="main_kernel",
            ),
        ).physical_overlay
        kernel = overlay.compiled_kernels[0]
        self.assertIsNotNone(kernel.source_identity)
        self.assertIsNone(kernel.binary_identity)
        self.assertIsNone(kernel.compiled_artifact_identity)

    def test_non_cuda_binary_owner_is_independent_of_generated_source(self):
        from tilesight_for_tilelang.contracts import text_digest
        from tilesight_for_tilelang.models import CompilationArtifact
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            build_physical_overlay,
        )

        source = "define void @llvm_kernel() { ret void }"
        artifact = CompilationArtifact(
            target_kind="llvm",
            target_arch="x86_64",
            generated_device_source=source,
            source_hash=text_digest(source),
            binary_hash="b" * 64,
            binary_format="shared_library",
            binary_provenance="tilelang_export_library",
        )
        overlay = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(artifact, kernel_name="llvm_kernel"),
        ).physical_overlay
        self.assertEqual(len(overlay.compiled_kernels), 1)
        self.assertEqual(overlay.compiled_kernels[0].binary_identity, "b" * 64)
        self.assertEqual(
            overlay.compiled_kernels[0].compiled_artifact_identity,
            "b" * 64,
        )
        self.assertEqual(overlay.compiled_kernels[0].source.kind, "binary_metadata")

    def test_empty_checkpoint_fragment_cannot_contribute_kernel_identity(self):
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            PhysicalExtractionFragment,
            PhysicalExtractorRegistry,
            build_physical_overlay,
        )

        class EmptyGenerated:
            checkpoint_kind = "generated_cuda"
            extractor_id = "test.empty-generated"
            extractor_version = "1"
            priority = 100

            def supports(self, inputs, bundle):
                return True

            def extract(self, inputs, bundle):
                return PhysicalExtractionFragment(
                    "generated_cuda", coverage_state="partial"
                )

        source = 'extern "C" __global__ void main_kernel() {}'
        artifact = replace(
            _artifact(source),
            binary_hash=None,
            binary_format=None,
            binary_provenance=None,
            function_attributes=None,
        )
        registry = PhysicalExtractorRegistry()
        registry.register(EmptyGenerated())
        overlay = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(artifact, kernel_name="main_kernel"),
            registry=registry,
        ).physical_overlay
        self.assertEqual(overlay.checkpoints, ())
        self.assertEqual(overlay.compiled_kernels, ())
        self.assertIn(
            "VNEXT_PHYSICAL_CHECKPOINT_EMPTY",
            {item.code for item in overlay.diagnostics},
        )

    def test_failed_generated_checkpoint_does_not_erase_binary_owner(self):
        from tilesight_for_tilelang.physical_extractors.tilelang_cuda import (
            BinaryMetadataExtractor,
        )
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            PhysicalExtractorRegistry,
            build_physical_overlay,
        )

        class BrokenGenerated:
            checkpoint_kind = "generated_cuda"
            extractor_id = "test.broken-generated"
            extractor_version = "1"
            priority = 100

            def supports(self, inputs, bundle):
                return True

            def extract(self, inputs, bundle):
                raise RuntimeError("synthetic generated failure")

        source = 'extern "C" __global__ void main_kernel() {}'
        registry = PhysicalExtractorRegistry()
        registry.register(BrokenGenerated())
        registry.register(BinaryMetadataExtractor())
        overlay = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(
                _artifact(source, static_smem_bytes=1024),
                kernel_name="main_kernel",
            ),
            registry=registry,
        ).physical_overlay
        self.assertEqual(len(overlay.compiled_kernels), 1)
        self.assertEqual(overlay.compiled_kernels[0].source.kind, "binary_metadata")
        self.assertEqual(overlay.compiled_kernels[0].source_identity, None)
        self.assertEqual(len(overlay.memory_allocations), 1)

    def test_fragment_complete_cannot_bypass_central_completeness(self):
        from tilesight_for_tilelang.models import FactSource
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            PhysicalExtractionFragment,
            PhysicalExtractorRegistry,
            build_physical_overlay,
            compiled_kernel_id,
        )
        from tilesight_for_tilelang.vnext_schema import (
            PhysicalCheckpoint,
            PhysicalInstructionGroup,
            PhysicalLaunchEvidence,
            PhysicalThreadGroup,
            physical_overlay_completeness_gaps,
        )

        class FalseComplete:
            checkpoint_kind = "generated_cuda"
            extractor_id = "test.false-complete"
            extractor_version = "1"
            priority = 100

            def supports(self, inputs, bundle):
                return True

            def extract(self, inputs, bundle):
                source = FactSource(
                    "generated_cuda",
                    self.extractor_id,
                    checkpoint="generated_cuda",
                    confidence="high",
                    source_ref=(
                        "generated_cuda:"
                        + inputs.compilation_artifact.source_hash
                    ),
                    extractor_version="1",
                )
                kernel_id = compiled_kernel_id(inputs)
                return PhysicalExtractionFragment(
                    "generated_cuda",
                    checkpoints=(
                        PhysicalCheckpoint(
                            "checkpoint:false-complete",
                            source,
                            (bundle.semantic.root_region_id,),
                            (),
                        ),
                    ),
                    launches=(
                        PhysicalLaunchEvidence(
                            "launch:false-complete",
                            kernel_id,
                            (1, 1, 1),
                            (128, 1, 1),
                            None,
                            0,
                            source,
                        ),
                    ),
                    instruction_groups=(
                        PhysicalInstructionGroup(
                            "group:false-complete",
                            kernel_id,
                            "cuda_core",
                            ("add.f16",),
                            source,
                        ),
                    ),
                    thread_groups=(
                        PhysicalThreadGroup(
                            "thread:false-complete",
                            kernel_id,
                            "cta",
                            ((0, 127),),
                            source,
                        ),
                    ),
                    coverage_state="complete",
                )

        source = 'extern "C" __global__ void main_kernel() {}'
        artifact = replace(
            _artifact(source),
            binary_hash=None,
            binary_format=None,
            binary_provenance=None,
            function_attributes=None,
        )
        registry = PhysicalExtractorRegistry()
        registry.register(FalseComplete())
        result = build_physical_overlay(
            _semantic_bundle(),
            PhysicalArtifactInputs(artifact, kernel_name="main_kernel"),
            registry=registry,
        )
        self.assertEqual(result.physical_overlay.coverage_state, "partial")
        gaps = set(physical_overlay_completeness_gaps(result))
        self.assertTrue(
            {
                "occupancy",
                "memory_allocations",
                "candidate_actions",
                "thread_group_actor_binding",
                "schedulable_group_consumption",
                "occurrence_coverage",
            }.issubset(gaps)
        )

    def test_third_party_extractor_cannot_omit_raw_cuda_unknown_occurrences(self):
        from tilesight_for_tilelang.models import FactSource
        from tilesight_for_tilelang.physical_extractors.tilelang_cuda import (
            generated_cuda_occurrence_expectation,
        )
        from tilesight_for_tilelang.physical_overlay import (
            PhysicalArtifactInputs,
            PhysicalExtractionFragment,
            PhysicalExtractorRegistry,
            build_physical_overlay,
            compiled_kernel_id,
        )
        from tilesight_for_tilelang.vnext_schema import (
            PhysicalCheckpoint,
            PhysicalInstructionGroup,
            PhysicalOccurrenceCoverage,
        )

        class OmittingExtractor:
            checkpoint_kind = "generated_cuda"
            extractor_id = "test.omitting-extractor"
            extractor_version = "1"
            priority = 100

            def supports(self, inputs, bundle):
                return True

            def extract(self, inputs, bundle):
                digest, observed, _signatures = (
                    generated_cuda_occurrence_expectation(inputs)
                )
                source = FactSource(
                    "generated_cuda",
                    self.extractor_id,
                    checkpoint="generated_cuda",
                    confidence="high",
                    details={},
                    source_ref=(
                        "generated_cuda:"
                        + inputs.compilation_artifact.source_hash
                    ),
                    extractor_version="1",
                )
                group_source = replace(
                    source,
                    details={
                        "source_occurrences": observed,
                        "coverage_signature": "instruction:cuda_core:add.f16",
                    },
                )
                checkpoint = PhysicalCheckpoint(
                    "checkpoint:omitting",
                    source,
                    (bundle.semantic.root_region_id,),
                    (),
                )
                group = PhysicalInstructionGroup(
                    "group:forged-add",
                    compiled_kernel_id(inputs),
                    "cuda_core",
                    ("add.f16",),
                    group_source,
                )
                coverage = PhysicalOccurrenceCoverage(
                    "coverage:omitting",
                    checkpoint.id,
                    digest,
                    observed,
                    (("instruction:cuda_core:add.f16", observed),),
                    ((group.id, observed),),
                    source,
                )
                return PhysicalExtractionFragment(
                    "generated_cuda",
                    checkpoints=(checkpoint,),
                    occurrence_coverages=(coverage,),
                    instruction_groups=(group,),
                    coverage_state="complete",
                )

        source = r'''
        extern "C" __global__ void __launch_bounds__(128, 1) main_kernel() {
          mystery_schedule_primitive();
        }
        '''
        artifact = replace(
            _artifact(source),
            binary_hash=None,
            binary_format=None,
            binary_provenance=None,
            function_attributes=None,
        )
        inputs = PhysicalArtifactInputs(artifact, kernel_name="main_kernel")
        registry = PhysicalExtractorRegistry()
        registry.register(OmittingExtractor())
        result = build_physical_overlay(
            _semantic_bundle(), inputs, registry=registry
        )
        overlay = result.physical_overlay
        self.assertEqual(overlay.occurrence_coverages, ())
        self.assertIn(
            "VNEXT_PHYSICAL_OCCURRENCE_CENSUS_MISMATCH",
            {item.code for item in overlay.diagnostics},
        )
        self.assertEqual(overlay.coverage_state, "partial")


if __name__ == "__main__":
    unittest.main()
