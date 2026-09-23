from __future__ import annotations

import importlib.util
import json
import math
import os
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from tilesight_for_tilelang.backends.tilesight_h200 import (
    EXPECTED_TILESIGHT_REVISION,
    TILESIGHT_SOURCE_ROOT_ENV,
    bind_source_memory_costs,
    bind_source_operation_costs,
    build_capability_ledger,
    capability_envelope,
    model_source_composite,
    model_source_native_latency,
    schedule_source_dag,
)
from tilesight_for_tilelang.entry import resolve_kernel_entry
from tilesight_for_tilelang.models import KernelEntry
from tilesight_for_tilelang.source_cli import main as source_cli_main
from tilesight_for_tilelang.source_dag import build_source_dag
from tilesight_for_tilelang.source_profile import (
    profile_source_file,
    profile_source_primfunc,
)
from tilesight_for_tilelang.vnext_codec import (
    decode_analysis_plan_bundle,
    encode_analysis_plan_bundle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LEDGER_PATH = REPO_ROOT / "tests/fixtures/historical-baselines/tilesight-h200-capability-ledger-v1.json"


@contextmanager
def _forbid_compilation_and_device_access():
    from tilelang.jit import JITImpl

    forbidden = RuntimeError("forbidden CUDA/lower-level path")
    targets = (
        "tilelang.lower",
        "tilelang.engine.lower",
        "torch.cuda.init",
        "torch.cuda._lazy_init",
        "torch.cuda.current_device",
        "torch.cuda.get_device_properties",
    )
    with ExitStack() as stack:
        probes = [("JITImpl.compile", stack.enter_context(
            patch.object(JITImpl, "compile", side_effect=forbidden)
        ))]
        probes.extend(
            (target, stack.enter_context(patch(target, side_effect=forbidden)))
            for target in targets
        )
        yield
        for target, probe in probes:
            if probe.call_count:
                raise AssertionError(
                    f"forbidden source boundary was called: {target} ({probe.call_count} calls)"
                )


class TileSightH200CapabilityContractTest(unittest.TestCase):
    def test_persistent_composer_preserves_asymmetric_cta_tail(self):
        from tilesight_for_tilelang.backends.tilesight_h200.native import (
            PersistentAssignmentEvidence,
            PersistentAssignmentProjection,
            PersistentClassTiming,
            PersistentCompositionEvidence,
            _compose_persistent_assignment_times,
        )

        classes = tuple(
            PersistentClassTiming(
                loop_range=value,
                first_phase_ids=(),
                middle_phase_ids=(),
                last_phase_ids=(),
                finalize_phase_ids=(),
                middle_iterations=0,
                best_subwork_s=float(value),
                worst_subwork_s=float(value),
                best_middle_ii_s=None,
                worst_middle_ii_s=None,
                official_callable="test.official_timing",
                assumptions=(),
            )
            for value in (1, 2, 3, 4)
        )

        def projection(
            first: tuple[int, int], second: tuple[int, int]
        ) -> PersistentAssignmentProjection:
            return PersistentAssignmentProjection(
                physical_cta_count=2,
                logical_assignment_count=2,
                subworks_per_assignment=2,
                work_class_values=(1, 2, 3, 4),
                class_multiplicities=(1, 1, 1, 1),
                cta_assignment_sequences=(
                    (PersistentAssignmentEvidence(0, 0, 0, first),),
                    (PersistentAssignmentEvidence(1, 1, 0, second),),
                ),
                persistent_loop_ids=("loop.outer",),
                subwork_loop_ids=("loop.subwork",),
                iteration_loop_ids=("loop.inner",),
                externally_iterated_axis_ids=("axis.outer",),
                composition_evidence=(
                    PersistentCompositionEvidence(
                        "subwork",
                        "drained_serial",
                        ("loop.subwork",),
                        "test finite completion",
                        ("control.wait",),
                        "local_tensor_queue",
                        False,
                    ),
                    PersistentCompositionEvidence(
                        "assignment",
                        "drained_serial",
                        ("loop.outer",),
                        "test ordered completion",
                        ("control.wait",),
                        "source_control_order",
                        False,
                    ),
                ),
            )

        balanced = _compose_persistent_assignment_times(
            projection((1, 4), (2, 3)), classes
        )
        asymmetric = _compose_persistent_assignment_times(
            projection((4, 3), (2, 1)), classes
        )
        self.assertEqual(max(balanced[0]), 5.0)
        self.assertEqual(max(asymmetric[0]), 7.0)
        self.assertNotEqual(max(balanced[0]), max(asymmetric[0]))

        with self.assertRaisesRegex(ValueError, "typed subwork and assignment"):
            _compose_persistent_assignment_times(
                replace(projection((1, 4), (2, 3)), composition_evidence=()),
                classes,
            )

    def test_source_cli_reports_input_failure_without_parsing_third_party_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            exit_code = source_cli_main(["missing-colon", "--target", "sm_90a", "--output", str(output)])
            payload = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(exit_code, 2)
        self.assertEqual(payload["status"], "failed")
        self.assertEqual(payload["error"]["code"], "SOURCE_PROFILE_FAILED")
        self.assertEqual(payload["error"]["boundary"], "source_profile")

    def test_checked_in_ledger_is_self_bound_and_records_required_boundaries(self):
        envelope = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
        self.assertEqual(envelope, capability_envelope(envelope["payload"]))
        payload = envelope["payload"]
        self.assertEqual(payload["upstream"]["revision"], EXPECTED_TILESIGHT_REVISION)
        self.assertEqual(payload["architecture"]["sm_count"], 132)
        self.assertTrue(
            payload["probes"]["multi_resource_completion"][
                "l1_5_included_in_total_full_overlap"
            ]
        )
        binding = payload["probes"]["gemm_work_binding"]
        self.assertAlmostEqual(
            binding["per_sm_to_whole_device_ratio"],
            binding["expected_ratio_sm_count_over_default_max_util"],
        )
        support = payload["probes"]["throughput_support"]
        self.assertTrue(support["tensor_fp16"]["supported"])
        self.assertTrue(support["cuda_fp32"]["supported"])
        self.assertFalse(support["tensor_bf16"]["supported"])
        self.assertEqual(support["sfu_fp32_exp"]["fallback"], "dtype_agnostic_sfu")
        self.assertIn(
            "does not infer a persistent scheduler",
            payload["probes"]["native_persistent_launch"]["message"],
        )
        self.assertEqual(
            payload["probes"]["composite_defaults"]["general_gemm_profile"],
            "legacy_calibrated",
        )

    @unittest.skipUnless(
        os.environ.get(TILESIGHT_SOURCE_ROOT_ENV),
        f"set {TILESIGHT_SOURCE_ROOT_ENV} for live upstream contract verification",
    )
    def test_live_checkout_reproduces_checked_in_ledger(self):
        expected = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
        actual = capability_envelope(build_capability_ledger())
        self.assertEqual(actual, expected)


@unittest.skipUnless(importlib.util.find_spec("tilelang"), "TileLang is not installed")
class SourceOnlyEntryContractTest(unittest.TestCase):
    def test_real_gemm_and_attention_stop_at_primfunc_without_lowering(self):
        with _forbid_compilation_and_device_access():
            gemm = resolve_kernel_entry(
                KernelEntry(
                    file=str(REPO_ROOT / "tests/fixtures/source_examples/kernels/gemm.py"),
                    function="build_kernel",
                    factory_args={"m": 128, "n": 128, "k": 64},
                    specialization={
                        "block_M": 128,
                        "block_N": 128,
                        "block_K": 64,
                        "num_stages": 3,
                        "thread_num": 128,
                        "enable_rasteration": False,
                    },
                )
            )
            attention = resolve_kernel_entry(
                KernelEntry(
                    file=str(REPO_ROOT / "tests/fixtures/source_examples/kernels/softcap_attention.py"),
                    function="build_kernel",
                    factory_args={
                        "batch": 1,
                        "heads": 1,
                        "seq_q": 64,
                        "seq_kv": 64,
                        "head_dim": 64,
                        "block_m": 64,
                        "block_n": 64,
                        "num_stages": 2,
                        "threads": 128,
                        "softcap": 50.0,
                    },
                )
            )
        self.assertEqual(type(gemm.prim_func).__name__, "PrimFunc")
        self.assertEqual(type(attention.prim_func).__name__, "PrimFunc")
        self.assertEqual(gemm.artifact.prim_func_name, "kernel")
        self.assertEqual(attention.artifact.prim_func_name, "main")
        self.assertNotEqual(
            gemm.artifact.prim_func_structural_hash,
            attention.artifact.prim_func_structural_hash,
        )

    def test_gemm_and_attention_source_dags_close_without_physical_overlay(self):
        cases = (
            (
                "gemm",
                KernelEntry(
                    file=str(REPO_ROOT / "tests/fixtures/source_examples/kernels/gemm.py"),
                    function="build_kernel",
                    factory_args={"m": 128, "n": 128, "k": 256},
                    specialization={
                        "block_M": 128,
                        "block_N": 128,
                        "block_K": 64,
                        "num_stages": 3,
                        "thread_num": 128,
                        "enable_rasteration": False,
                    },
                ),
                4,
                1,
            ),
            (
                "attention",
                KernelEntry(
                    file=str(REPO_ROOT / "tests/fixtures/source_examples/kernels/softcap_attention.py"),
                    function="build_kernel",
                    factory_args={
                        "batch": 1,
                        "heads": 1,
                        "seq_q": 256,
                        "seq_kv": 256,
                        "head_dim": 64,
                        "block_m": 64,
                        "block_n": 64,
                        "num_stages": 2,
                        "threads": 128,
                        "softcap": 50.0,
                    },
                ),
                4,
                3,
            ),
        )
        for kernel_id, entry, expected_iterations, minimum_carries in cases:
            with self.subTest(kernel_id=kernel_id):
                resolved = resolve_kernel_entry(entry)
                source_dag = build_source_dag(
                    resolved.prim_func,
                    kernel_id=kernel_id,
                    specialization=entry.specialization,
                    source_ref=resolved.artifact.canonical_file,
                )
                self.assertEqual(source_dag.assessment.status, "complete")
                self.assertEqual(source_dag.assessment.blocking_reasons, ())
                self.assertIsNone(source_dag.bundle.physical_overlay)
                self.assertGreater(source_dag.assessment.phase_count, 0)
                self.assertGreaterEqual(
                    source_dag.assessment.carry_count, minimum_carries
                )
                self.assertEqual(len(source_dag.graph.periodic_annotations), 1)
                self.assertEqual(
                    source_dag.graph.periodic_annotations[0].iterations,
                    expected_iterations,
                )
                self.assertEqual(
                    {item.code for item in source_dag.graph.diagnostics},
                    {"VNEXT_RESOLVED_SCHEDULE_PARTIAL"},
                )
                encoded = encode_analysis_plan_bundle(source_dag.bundle)
                decoded = decode_analysis_plan_bundle(encoded)
                self.assertEqual(decoded, source_dag.bundle)
                self.assertEqual(
                    encode_analysis_plan_bundle(decoded),
                    encoded,
                )

    @unittest.skipUnless(
        os.environ.get(TILESIGHT_SOURCE_ROOT_ENV),
        f"set {TILESIGHT_SOURCE_ROOT_ENV} for live operation-cost verification",
    )
    def test_gemm_and_attention_compute_work_uses_official_h200_costs(self):
        cases = (
            (
                "gemm",
                KernelEntry(
                    file=str(REPO_ROOT / "tests/fixtures/source_examples/kernels/gemm.py"),
                    function="build_kernel",
                    factory_args={"m": 128, "n": 128, "k": 256},
                    specialization={
                        "block_M": 128,
                        "block_N": 128,
                        "block_K": 64,
                        "num_stages": 3,
                        "thread_num": 128,
                        "enable_rasteration": False,
                    },
                ),
            ),
            (
                "attention",
                KernelEntry(
                    file=str(REPO_ROOT / "tests/fixtures/source_examples/kernels/softcap_attention.py"),
                    function="build_kernel",
                    factory_args={
                        "batch": 1,
                        "heads": 1,
                        "seq_q": 256,
                        "seq_kv": 256,
                        "head_dim": 64,
                        "block_m": 64,
                        "block_n": 64,
                        "num_stages": 2,
                        "threads": 128,
                        "softcap": 50.0,
                    },
                ),
            ),
        )
        projections = {}
        sources = {}
        for kernel_id, entry in cases:
            resolved = resolve_kernel_entry(entry)
            source = build_source_dag(
                resolved.prim_func,
                kernel_id=kernel_id,
                specialization=entry.specialization,
            )
            projection = bind_source_operation_costs(source)
            projections[kernel_id] = projection
            sources[kernel_id] = source
            self.assertFalse(
                [item for item in projection.phases if item.status == "unsupported"]
            )
            self.assertTrue(
                [item for item in projection.phases if item.status == "complete"]
            )
            for phase in projection.phases:
                timing = projection.timing_for(phase.phase_id)
                if phase.status == "complete":
                    self.assertIsNotNone(timing)
                    self.assertEqual(timing.latency, phase.latency_s)
                    self.assertEqual(
                        tuple(
                            (item.resource, item.service_time, item.offset)
                            for item in timing.resources
                        ),
                        tuple(
                            (item.resource, item.service_time_s, item.offset_s)
                            for item in phase.resources
                        ),
                    )
                    expected_services: dict[str, float] = {}
                    for operation in phase.operations:
                        for binding in operation.bindings:
                            self.assertTrue(
                                math.isclose(
                                    binding.per_sm_service_s,
                                    binding.whole_device_service_s
                                    * binding.per_sm_scale,
                                    rel_tol=1e-12,
                                    abs_tol=1e-18,
                                )
                            )
                            expected_services[binding.engine] = (
                                expected_services.get(binding.engine, 0.0)
                                + binding.per_sm_service_s
                            )
                    self.assertEqual(
                        {item.resource for item in phase.resources},
                        set(expected_services),
                    )
                    for item in phase.resources:
                        self.assertTrue(
                            math.isclose(
                                item.service_time_s,
                                expected_services[item.resource],
                                rel_tol=1e-12,
                                abs_tol=1e-18,
                            )
                        )
                    self.assertTrue(
                        math.isclose(
                            phase.latency_s,
                            max(expected_services.values()),
                            rel_tol=1e-12,
                            abs_tol=1e-18,
                        )
                    )
                else:
                    self.assertIsNone(timing)
            self.assertEqual(projection.digest(), projection.digest())
            json.dumps(projection.payload(), sort_keys=True)

        gemm_bindings = [
            binding
            for phase in projections["gemm"].phases
            for operation in phase.operations
            for binding in operation.bindings
        ]
        self.assertEqual(
            [
                (item.engine, item.dtype, item.issue_equivalent_flops)
                for item in gemm_bindings
            ],
            [
                ("tensor", "fp16", 2 * 128 * 128 * 64),
                ("cuda", "fp16", 128 * 128),
            ],
        )
        # The FP32 accumulator is converted once in the epilogue, not once
        # per K iteration. Verify the source and proxy contract, not just a
        # newly observed extra CUDA binding.
        from tilesight_for_tilelang.contracts.work.transfer import copy_conversion

        (conversion_operation,) = (
            operation
            for phase in projections["gemm"].phases
            for operation in phase.operations
            if copy_conversion(operation.source_attrs) is not None
        )
        conversion = copy_conversion(conversion_operation.source_attrs)
        self.assertEqual(conversion.source_dtype, "float32")
        self.assertEqual(conversion.destination_dtype, "float16")
        self.assertEqual(conversion.base_elements, 128 * 128)
        self.assertEqual(conversion.execution_multiplier, 1)
        semantic = sources["gemm"].bundle.semantic
        source_operation = next(
            item for item in semantic.operations
            if item.id == conversion_operation.semantic_operation_id
        )
        self.assertEqual(source_operation.kind, "copy")
        self.assertEqual(set(conversion.source_access_ids), set(source_operation.access_ids))
        (k_loop,) = (item for item in semantic.loops if item.loop_kind == "pipelined")
        self.assertEqual(k_loop.trip_count, 256 // 64)
        regions = {item.id: item for item in semantic.regions}
        region = regions[source_operation.region_id]
        while True:
            # Launch/thread domains can also be represented by loop regions;
            # only the temporal K loop must not contain this epilogue copy.
            self.assertNotEqual(region.id, k_loop.region_id)
            if region.parent_id is None:
                break
            region = regions[region.parent_id]
        (binding,) = conversion_operation.bindings
        self.assertEqual(binding.count, conversion.logical_elements)
        self.assertEqual(binding.semantic_flops, 0)
        self.assertEqual(binding.issue_equivalent_flops, conversion.logical_elements)
        self.assertIs(dict(binding.provenance)["dedicated_conversion_calibration"], False)
        self.assertEqual(dict(binding.provenance)["issue_dtype_policy"], "destination_dtype")
        self.assertIn("proxy", conversion_operation.reason)
        attention_bindings = [
            binding
            for phase in projections["attention"].phases
            for operation in phase.operations
            for binding in operation.bindings
        ]
        self.assertEqual(
            sum(item.engine == "tensor" for item in attention_bindings),
            2,
        )
        self.assertTrue(any(item.engine == "cuda" for item in attention_bindings))
        self.assertTrue(any(item.engine == "sfu" for item in attention_bindings))
        self.assertTrue(
            all(
                item.fallback == "dtype_agnostic_sfu"
                for item in attention_bindings
                if item.engine == "sfu"
            )
        )
        softcap = next(
            operation
            for phase in projections["attention"].phases
            for operation in phase.operations
            if any(item.op_class == "tirx.tanh" for item in operation.bindings)
        )
        self.assertEqual(
            [(item.engine, item.count) for item in softcap.bindings],
            [("cuda", 4096.0), ("cuda", 4096.0), ("sfu", 4096.0)],
        )

    @unittest.skipUnless(
        os.environ.get(TILESIGHT_SOURCE_ROOT_ENV),
        f"set {TILESIGHT_SOURCE_ROOT_ENV} for native failure-boundary verification",
    )
    def test_unexpected_native_assembly_failure_is_not_serially_fallbacked(self):
        entry = KernelEntry(
            file=str(REPO_ROOT / "tests/fixtures/source_examples/kernels/gemm.py"),
            function="build_kernel",
            factory_args={"m": 128, "n": 128, "k": 256},
            specialization={
                "block_M": 128,
                "block_N": 128,
                "block_K": 64,
                "num_stages": 3,
                "thread_num": 128,
                "enable_rasteration": False,
            },
        )
        resolved = resolve_kernel_entry(entry)
        source = build_source_dag(
            resolved.prim_func,
            kernel_id="gemm-failure-boundary",
            specialization=entry.specialization,
        )
        with patch(
            "tilesight_for_tilelang.backends.tilesight_h200.native._build_recursive_official_ir",
            side_effect=RuntimeError("synthetic assembly failure"),
        ):
            native = model_source_native_latency(source)
        self.assertEqual(native.status, "unsupported")
        self.assertEqual(native.execution_kind, "unsupported")
        self.assertIn("synthetic assembly failure", native.reason)
        self.assertNotIn("serial policy selected", " ".join(native.assumptions))

    @unittest.skipUnless(
        os.environ.get(TILESIGHT_SOURCE_ROOT_ENV),
        f"set {TILESIGHT_SOURCE_ROOT_ENV} for persistent routing verification",
    )
    def test_persistent_structure_error_cannot_trigger_serial_policy(self):
        from tilesight_for_tilelang.backends.tilesight_h200.native import (
            SourceStructureUnsupported,
        )
        from tilesight_for_tilelang.source_regions import (
            build_execution_region_plan,
        )

        entry = KernelEntry(
            file=str(REPO_ROOT / "tests/fixtures/source_examples/kernels/gemm.py"),
            function="build_kernel",
            factory_args={"m": 128, "n": 128, "k": 256},
            specialization={
                "block_M": 128,
                "block_N": 128,
                "block_K": 64,
                "num_stages": 3,
                "thread_num": 128,
                "enable_rasteration": False,
            },
        )
        resolved = resolve_kernel_entry(entry)
        source = build_source_dag(
            resolved.prim_func,
            kernel_id="persistent-failure-boundary",
            specialization=entry.specialization,
        )
        plan = replace(
            build_execution_region_plan(source),
            serial_policy_reasons=("synthetic unrelated serial policy",),
            persistent_policy="native_assignment",
            persistent_policy_evidence_ids=("synthetic-native-assignment-proof",),
            persistent_policy_reason="synthetic native-assignment policy for boundary test",
        )
        periodic = schedule_source_dag(source)
        semantic = source.bundle.semantic
        persistent_loop = replace(
            semantic.loops[0],
            loop_kind="persistent",
            trip_count=None,
            trip_count_expr_id=None,
            persistent=True,
        )
        persistent_source = replace(
            source,
            bundle=replace(
                source.bundle,
                semantic=replace(
                    semantic,
                    loops=(persistent_loop, *semantic.loops[1:]),
                ),
            ),
        )
        with (
            patch(
                "tilesight_for_tilelang.backends.tilesight_h200.native._model_persistent_source_latency",
                side_effect=SourceStructureUnsupported("synthetic structure error"),
            ),
            patch(
                "tilesight_for_tilelang.backends.tilesight_h200.native._model_serial_official_bound",
                side_effect=AssertionError("serial fallback must not run"),
            ),
        ):
            native = model_source_native_latency(
                persistent_source,
                execution_region_plan=plan,
                periodic_projection=periodic,
            )
        self.assertEqual(native.status, "unsupported")
        self.assertEqual(native.execution_kind, "persistent_grid")
        self.assertIn("synthetic structure error", native.reason)
        self.assertNotIn("serial policy selected", " ".join(native.assumptions))

    @unittest.skipUnless(
        os.environ.get(TILESIGHT_SOURCE_ROOT_ENV),
        f"set {TILESIGHT_SOURCE_ROOT_ENV} for live GQA cost verification",
    )
    def test_gqa_address_retained_and_live_integer_work_uses_official_cost(self):
        entry = KernelEntry(
            file=str(REPO_ROOT / "tests/fixtures/source_examples/kernels/softcap_attention.py"),
            function="build_kernel",
            factory_args={
                "batch": 1,
                "heads": 16,
                "kv_heads": 4,
                "seq_q": 256,
                "seq_kv": 256,
                "head_dim": 64,
                "block_m": 64,
                "block_n": 64,
                "num_stages": 2,
                "threads": 128,
                "softcap": 50.0,
            },
        )
        resolved = resolve_kernel_entry(entry)
        source = build_source_dag(resolved.prim_func, kernel_id="gqa")
        projection = bind_source_operation_costs(
            source,
            parameter_bindings=entry.factory_args,
        )
        self.assertFalse(
            [item for item in projection.phases if item.status == "unsupported"]
        )
        int32 = [
            binding
            for phase in projection.phases
            for operation in phase.operations
            for binding in operation.bindings
            if binding.dtype == "int32"
        ]
        # Simplify inlines the head division into the access index. Address
        # arithmetic remains cache evidence, not a standalone compute phase.
        self.assertEqual(int32, [])
        from tilesight_for_tilelang.semantic_values import SemanticValueIndex

        values = SemanticValueIndex(source.bundle.semantic)
        address_nodes = {
            node
            for access in source.bundle.semantic.accesses
            for root in access.index_root_ids
            for node in values.value_dependencies(root)
        }
        self.assertTrue(
            any(
                "floordiv" in values.expressions[node].opcode.lower()
                for node in address_nodes
            )
        )
        # A real value computation still uses the official INT32 capacity.
        from tests.test_semantic_values import tvm_fixture

        live = bind_source_operation_costs(
            build_source_dag(tvm_fixture(), kernel_id="integer-value")
        )
        int32 = [
            binding
            for phase in live.phases
            for operation in phase.operations
            for binding in operation.bindings
            if binding.dtype == "int32"
        ]
        self.assertTrue(int32)
        self.assertEqual(int32[0].engine, "cuda")
        self.assertEqual(int32[0].capacity_source, "arch.int32_cuda_core_flops")
        self.assertEqual(int32[0].fallback, "none")
        int32_phase = next(
            phase
            for phase in live.phases
            if any(
                binding is int32[0]
                for operation in phase.operations
                for binding in operation.bindings
            )
        )
        int32_resource = next(
            item for item in int32_phase.resources if item.resource == "cuda"
        )
        self.assertGreaterEqual(
            int32_resource.service_time_s,
            int32[0].per_sm_service_s,
        )

    def test_dtype_projector_records_alias_and_issue_equivalence(self):
        from tilesight_for_tilelang.backends.tilesight_h200.operation_costs import (
            _DTypeProjector,
        )

        projector = _DTypeProjector()
        self.assertEqual(
            projector.canonical("float8_e4m3fn", role="test.fp8"),
            "fp8_e4m3",
        )
        self.assertEqual(projector.canonical("uint8", role="test.uint8"), "int32")
        self.assertEqual(
            [(item.normalization, item.confidence) for item in projector.evidence],
            [
                ("lexical_alias", "high"),
                ("issue_equivalent_projection", "low"),
            ],
        )

    @unittest.skipUnless(
        os.environ.get(TILESIGHT_SOURCE_ROOT_ENV),
        f"set {TILESIGHT_SOURCE_ROOT_ENV} for live memory-cost verification",
    )
    def test_gemm_and_attention_memory_work_uses_official_h200_costs(self):
        cases = (
            (
                "gemm",
                KernelEntry(
                    file=str(REPO_ROOT / "tests/fixtures/source_examples/kernels/gemm.py"),
                    function="build_kernel",
                    factory_args={"m": 128, "n": 128, "k": 256},
                    specialization={
                        "block_M": 128,
                        "block_N": 128,
                        "block_K": 64,
                        "num_stages": 3,
                        "thread_num": 128,
                        "enable_rasteration": False,
                    },
                ),
            ),
            (
                "attention",
                KernelEntry(
                    file=str(REPO_ROOT / "tests/fixtures/source_examples/kernels/softcap_attention.py"),
                    function="build_kernel",
                    factory_args={
                        "batch": 1,
                        "heads": 1,
                        "seq_q": 256,
                        "seq_kv": 256,
                        "head_dim": 64,
                        "block_m": 64,
                        "block_n": 64,
                        "num_stages": 2,
                        "threads": 128,
                        "softcap": 50.0,
                    },
                ),
            ),
        )
        for kernel_id, entry in cases:
            with self.subTest(kernel_id=kernel_id):
                resolved = resolve_kernel_entry(entry)
                source = build_source_dag(
                    resolved.prim_func,
                    kernel_id=kernel_id,
                    specialization=entry.specialization,
                )
                projection = bind_source_memory_costs(source)
                self.assertIn(projection.cache_status, {"complete", "approximate"})
                self.assertEqual(len(projection.cache_problem_digest), 64)
                self.assertFalse(
                    [item for item in projection.phases if item.status == "unsupported"]
                )
                self.assertEqual(
                    {
                        item.semantic_access_id
                        for item in projection.access_dispositions
                    },
                    {item.id for item in source.bundle.semantic.accesses},
                )
                self.assertEqual(
                    len(projection.access_dispositions),
                    len(source.bundle.semantic.accesses),
                )
                self.assertTrue(
                    all(
                        item.disposition
                        in {
                            "cache_modeled",
                            "shared_modeled",
                            "local_no_service",
                            "structural_zero",
                            "predicate_disabled",
                        }
                        for item in projection.access_dispositions
                    )
                )
                complete = [
                    item for item in projection.phases if item.status == "complete"
                ]
                self.assertTrue(complete)
                self.assertTrue(
                    any(
                        resource.resource == "ddr"
                        for phase in complete
                        for resource in phase.resources
                    )
                )
                self.assertTrue(
                    any(
                        resource.resource == "smem"
                        for phase in complete
                        for resource in phase.resources
                    )
                )
                self.assertFalse(
                    [
                        resource
                        for phase in complete
                        for resource in phase.resources
                        if resource.resource == "tma"
                    ]
                )
                for phase in projection.phases:
                    timing = projection.timing_for(phase.phase_id)
                    if phase.status == "complete":
                        self.assertIsNotNone(timing)
                        self.assertEqual(timing.latency, phase.latency_s)
                        self.assertEqual(phase.timing_scope, "bandwidth_only")
                    else:
                        self.assertIsNone(timing)
                self.assertEqual(projection.digest(), projection.digest())
                json.dumps(projection.payload(), sort_keys=True)

    @unittest.skipUnless(
        os.environ.get(TILESIGHT_SOURCE_ROOT_ENV),
        f"set {TILESIGHT_SOURCE_ROOT_ENV} for live periodic scheduling verification",
    )
    def test_gemm_and_attention_reach_official_periodic_scheduler(self):
        cases = (
            (
                "gemm",
                KernelEntry(
                    file=str(REPO_ROOT / "tests/fixtures/source_examples/kernels/gemm.py"),
                    function="build_kernel",
                    factory_args={"m": 128, "n": 128, "k": 256},
                    specialization={
                        "block_M": 128,
                        "block_N": 128,
                        "block_K": 64,
                        "num_stages": 3,
                        "thread_num": 128,
                        "enable_rasteration": False,
                    },
                ),
                3,
            ),
            (
                "attention",
                KernelEntry(
                    file=str(REPO_ROOT / "tests/fixtures/source_examples/kernels/softcap_attention.py"),
                    function="build_kernel",
                    factory_args={
                        "batch": 1,
                        "heads": 1,
                        "seq_q": 256,
                        "seq_kv": 256,
                        "head_dim": 64,
                        "block_m": 64,
                        "block_n": 64,
                        "num_stages": 2,
                        "threads": 128,
                        "softcap": 50.0,
                    },
                ),
                16,
            ),
        )
        for kernel_id, entry, expected_phase_count in cases:
            with self.subTest(kernel_id=kernel_id):
                resolved = resolve_kernel_entry(entry)
                source = build_source_dag(
                    resolved.prim_func,
                    kernel_id=kernel_id,
                    specialization=entry.specialization,
                )
                projection = schedule_source_dag(source)
                self.assertEqual(projection.status, "complete")
                self.assertEqual(len(projection.loops), 1)
                loop = projection.loops[0]
                self.assertEqual(loop.status, "complete")
                self.assertEqual(len(loop.phase_ids), expected_phase_count)
                self.assertEqual(len(loop.phases), expected_phase_count)
                self.assertIsNotNone(loop.dag)
                self.assertIsNotNone(loop.envelope)
                self.assertGreater(loop.best_ii_s, 0.0)
                self.assertGreaterEqual(loop.worst_ii_s, loop.best_ii_s)
                self.assertEqual(
                    loop.official_callable,
                    "tilesight.fused_op_pipeline_wave.periodic_schedule.schedule_periodic_dag",
                )
                self.assertEqual(projection.digest(), projection.digest())
                json.dumps(projection.payload(), sort_keys=True)

    @unittest.skipUnless(
        os.environ.get(TILESIGHT_SOURCE_ROOT_ENV),
        f"set {TILESIGHT_SOURCE_ROOT_ENV} for live composite verification",
    )
    def test_large_gemm_attention_and_gqa_reach_official_native_model(self):
        cases = (
            (
                "gemm_8192",
                KernelEntry(
                    file=str(REPO_ROOT / "tests/fixtures/source_examples/kernels/gemm.py"),
                    function="build_kernel",
                    factory_args={"m": 8192, "n": 8192, "k": 8192},
                    specialization={
                        "block_M": 128,
                        "block_N": 128,
                        "block_K": 64,
                        "num_stages": 3,
                        "thread_num": 128,
                        "enable_rasteration": False,
                    },
                ),
                "semantic.general_gemm.v1",
            ),
            (
                "gemm_rectangular",
                KernelEntry(
                    file=str(REPO_ROOT / "tests/fixtures/source_examples/kernels/gemm.py"),
                    function="build_kernel",
                    factory_args={"m": 16384, "n": 4096, "k": 8192},
                    specialization={
                        "block_M": 128,
                        "block_N": 128,
                        "block_K": 64,
                        "num_stages": 3,
                        "thread_num": 128,
                        "enable_rasteration": False,
                    },
                ),
                "semantic.general_gemm.v1",
            ),
            (
                "attention_8192",
                KernelEntry(
                    file=str(REPO_ROOT / "tests/fixtures/source_examples/kernels/softcap_attention.py"),
                    function="build_kernel",
                    factory_args={
                        "batch": 1,
                        "heads": 16,
                        "seq_q": 8192,
                        "seq_kv": 8192,
                        "head_dim": 64,
                        "block_m": 64,
                        "block_n": 64,
                        "num_stages": 2,
                        "threads": 128,
                        "softcap": 50.0,
                    },
                ),
                "semantic.flash_attention_forward.v1",
            ),
            (
                "attention_16384",
                KernelEntry(
                    file=str(REPO_ROOT / "tests/fixtures/source_examples/kernels/softcap_attention.py"),
                    function="build_kernel",
                    factory_args={
                        "batch": 1,
                        "heads": 16,
                        "seq_q": 16384,
                        "seq_kv": 16384,
                        "head_dim": 64,
                        "block_m": 64,
                        "block_n": 64,
                        "num_stages": 2,
                        "threads": 128,
                        "softcap": 50.0,
                    },
                ),
                "semantic.flash_attention_forward.v1",
            ),
            (
                "gqa_8192",
                KernelEntry(
                    file=str(REPO_ROOT / "tests/fixtures/source_examples/kernels/softcap_attention.py"),
                    function="build_kernel",
                    factory_args={
                        "batch": 1,
                        "heads": 16,
                        "kv_heads": 4,
                        "seq_q": 8192,
                        "seq_kv": 8192,
                        "head_dim": 64,
                        "block_m": 64,
                        "block_n": 64,
                        "num_stages": 2,
                        "threads": 128,
                        "softcap": 50.0,
                    },
                ),
                "semantic.flash_attention_forward.v1",
            ),
        )
        for kernel_id, entry, expected_contract in cases:
            with self.subTest(kernel_id=kernel_id):
                resolved = resolve_kernel_entry(entry)
                source = build_source_dag(
                    resolved.prim_func,
                    kernel_id=kernel_id,
                    specialization=entry.specialization,
                )
                from tilesight_for_tilelang.source_work import project_source_work

                source_work = project_source_work(
                    source,
                    parameter_bindings=entry.factory_args,
                )
                self.assertEqual(
                    {
                        item.semantic_operation_id
                        for item in source_work.accounting_dispositions
                    },
                    {item.id for item in source.bundle.semantic.operations},
                )
                self.assertEqual(
                    len(source_work.accounting_dispositions),
                    len(source.bundle.semantic.operations),
                )
                periodic = schedule_source_dag(
                    source,
                    parameter_bindings=entry.factory_args,
                )
                native = model_source_native_latency(
                    source,
                    parameter_bindings=entry.factory_args,
                )
                composite = model_source_composite(
                    source,
                    model_parameters=entry.factory_args,
                )
                self.assertEqual(periodic.status, "complete")
                self.assertEqual(native.status, "complete", native.reason)
                self.assertEqual(composite.status, "complete")
                self.assertEqual(
                    composite.latency.contract.contract_id,
                    expected_contract,
                )
                self.assertGreater(periodic.loops[0].best_ii_s, 0.0)
                self.assertGreater(native.periodic_best_order.kernel_body_s, 0.0)
                self.assertGreater(native.periodic_worst_order.kernel_body_s, 0.0)
                self.assertEqual(
                    native.periodic_best_order.official_callable,
                    "tilesight.tilesight_new_api.native_executor.model_native",
                )
                self.assertEqual(
                    native.region.phase_ids,
                    tuple(item.id for item in source.graph.phases),
                )
                self.assertEqual(
                    {
                        item.occurrence_id
                        for item in native.region.regions
                        if item.occurrence_id is not None
                    },
                    {item.occurrence_id for item in native.phase_timings},
                )
                self.assertGreater(composite.latency.kernel_body_s, 0.0)
                self.assertEqual(native.digest(), native.digest())
                json.dumps(native.payload(), sort_keys=True)
                self.assertEqual(composite.digest(), composite.digest())
                json.dumps(composite.payload(), sort_keys=True)

    @unittest.skipUnless(
        os.environ.get(TILESIGHT_SOURCE_ROOT_ENV),
        f"set {TILESIGHT_SOURCE_ROOT_ENV} for finite native size-matrix verification",
    )
    def test_attention_and_gqa_native_size_matrix(self):
        for seq_len in (256, 2048, 8192, 16384):
            for kv_heads in (16, 4):
                kernel_id = f"attention_s{seq_len}_kv{kv_heads}"
                with self.subTest(seq_len=seq_len, kv_heads=kv_heads):
                    parameters = {
                        "batch": 1,
                        "heads": 16,
                        "kv_heads": kv_heads,
                        "seq_q": seq_len,
                        "seq_kv": seq_len,
                        "head_dim": 64,
                        "block_m": 64,
                        "block_n": 64,
                        "num_stages": 2,
                        "threads": 128,
                        "softcap": 50.0,
                    }
                    entry = KernelEntry(
                        file=str(REPO_ROOT / "tests/fixtures/source_examples/kernels/softcap_attention.py"),
                        function="build_kernel",
                        factory_args=parameters,
                    )
                    resolved = resolve_kernel_entry(entry)
                    source = build_source_dag(
                        resolved.prim_func,
                        kernel_id=kernel_id,
                    )
                    native = model_source_native_latency(
                        source,
                        parameter_bindings=parameters,
                    )
                    self.assertEqual(native.status, "complete", native.reason)
                    self.assertEqual(native.execution_kind, "static_grid")
                    self.assertGreater(native.periodic_best_order.kernel_body_s, 0.0)
                    self.assertGreaterEqual(
                        native.periodic_worst_order.kernel_body_s,
                        native.periodic_best_order.kernel_body_s,
                    )

    @unittest.skipUnless(
        os.environ.get(TILESIGHT_SOURCE_ROOT_ENV),
        f"set {TILESIGHT_SOURCE_ROOT_ENV} for public source-profile verification",
    )
    def test_public_source_profile_never_calls_compiler_device_or_local_cost(self):
        def profile_gemm():
            return profile_source_file(
                REPO_ROOT / "tests/fixtures/source_examples/kernels/gemm.py",
                function="build_kernel",
                factory_args={"m": 8192, "n": 8192, "k": 8192},
                specialization={
                    "block_M": 128,
                    "block_N": 128,
                    "block_K": 64,
                    "num_stages": 3,
                    "thread_num": 128,
                    "enable_rasteration": False,
                },
            )
        with (
            _forbid_compilation_and_device_access(),
            patch(
                "tilesight_for_tilelang.model.api.model_source_composite",
                side_effect=RuntimeError("expected comparison failure"),
            ) as comparison,
        ):
            profile = profile_gemm()
        comparison.assert_called_once()
        self.assertEqual(profile.status, "complete")
        self.assertGreater(profile.periodic.loops[0].best_ii_s, 0.0)
        self.assertEqual(profile.native.status, "complete")
        self.assertGreater(profile.native.periodic_best_order.kernel_body_s, 0.0)
        self.assertIsNotNone(profile.execution_region_plan)
        self.assertEqual(
            profile.execution_region_plan.digest(),
            profile.native.execution_plan_digest,
        )
        self.assertEqual(
            profile.execution_region_plan.multiplicity_digest,
            profile.native.region.multiplicity_digest,
        )
        self.assertEqual(profile.composite.status, "unsupported")
        self.assertEqual(profile.composite.latency.reason, "expected comparison failure")
        self.assertEqual(profile.composite.latency.contract.contract_id, "comparison.unavailable")
        self.assertEqual(profile.digest(), profile.digest())
        json.dumps(profile.payload(), sort_keys=True)

        # Only the optional comparison is replaced. Both runs execute the real
        # source -> periodic/native -> result flow for the same GEMM input.
        successful_comparison = replace(
            profile.composite,
            status="complete",
            latency=replace(
                profile.composite.latency,
                provider_id="test.comparison",
                status="complete",
                contract=replace(
                    profile.composite.latency.contract,
                    contract_id="test.comparison", matched=True, reason=None,
                ),
                kernel_body_s=123.0,
                reason=None,
            ),
        )
        with (
            _forbid_compilation_and_device_access(),
            patch(
                "tilesight_for_tilelang.model.api.model_source_composite",
                return_value=successful_comparison,
            ) as comparison,
        ):
            compared = profile_gemm()
        comparison.assert_called_once()
        self.assertEqual(compared.composite.status, "complete")
        self.assertEqual(compared.status, profile.status)
        self.assertEqual(compared.native.payload(), profile.native.payload())
        self.assertEqual(compared.periodic.payload(), profile.periodic.payload())
        self.assertEqual(compared.execution_region_plan, profile.execution_region_plan)
        self.assertEqual(
            compared.payload()["results"]["kernel_body_latency"],
            profile.payload()["results"]["kernel_body_latency"],
        )

    @unittest.skipUnless(
        os.environ.get(TILESIGHT_SOURCE_ROOT_ENV),
        f"set {TILESIGHT_SOURCE_ROOT_ENV} for persistent source-profile verification",
    )
    def test_persistent_attention_reaches_official_native_dag_path(self):
        from collections import Counter
        from hashlib import sha256
        from itertools import product

        from experiments.reproducers.gate_dag_lowering_stage1_semantics import (
            _primfunc,
            _resolve_symbol,
        )
        from tilesight_for_tilelang.contracts import content_digest
        from tilesight_for_tilelang.model.backends.tilesight import source_pipeline_costs
        from tilesight_for_tilelang.model.graph import synchronization

        manifest = json.loads(
            (REPO_ROOT / "tests/fixtures/historical-baselines/dag-lowering-anchor-manifest-v2.json").read_text(
                encoding="utf-8"
            )
        )
        case = next(
            item for item in manifest["cases"]
            if item["case_id"] == "attention_persistent_b1_h32_s2048_d128_fp16"
        )
        with (
            _forbid_compilation_and_device_access(),
            ExitStack() as stack,
            patch(
                "tilesight_for_tilelang.model.api.model_source_composite",
                side_effect=RuntimeError("expected comparison failure"),
            ) as comparison,
        ):
            # Observe, never replace, the one representative's real execution.
            probes = [
                stack.enter_context(patch.object(owner, name, wraps=getattr(owner, name)))
                for owner, name in (
                    (synchronization, "build_source_synchronization_plan"),
                    (source_pipeline_costs, "bind_source_operation_costs"),
                    (source_pipeline_costs, "bind_source_memory_costs"),
                    (source_pipeline_costs, "assemble_finite_source_pipeline_dag"),
                    (source_pipeline_costs, "schedule_official_source_pipeline"),
                )
            ]
            builder = _resolve_symbol(case["factory_symbol"])(
                *case["factory_args"], **case["factory_kwargs"]
            )
            prim_func = _primfunc(builder.get_tir(**case["get_tir_kwargs"]))
            self.assertEqual(
                sha256(prim_func.script().encode("utf-8")).hexdigest(),
                case["script_sha256"],
            )
            profile = profile_source_primfunc(
                prim_func,
                kernel_id=case["case_id"],
                model_parameters=case["get_tir_kwargs"],
                specialization=case["get_tir_kwargs"],
            )
        for probe in probes:
            probe.assert_called_once()
        comparison.assert_called_once()
        self.assertEqual(profile.composite.status, "unsupported")
        self.assertEqual(profile.composite.latency.reason, "expected comparison failure")
        native = profile.native
        self.assertEqual(profile.status, "complete", native.reason)
        self.assertEqual(native.status, "complete", native.reason)
        self.assertEqual(native.upstream_revision, EXPECTED_TILESIGHT_REVISION)
        self.assertEqual(native.execution_kind, "static_grid")
        pipeline = profile.periodic._source_pipeline
        self.assertIsNotNone(pipeline, profile.periodic._source_pipeline_error)
        costs = pipeline.costs
        census = costs.representative_workload
        self.assertIsNotNone(census)
        self.assertEqual(census.status, "complete", census.unresolved)
        self.assertFalse(census.unresolved)
        semantic = profile.source_dag.bundle.semantic
        self.assertEqual(tuple(semantic.launch.grid), (132, 1, 1))
        block_axes = sorted(
            (axis for axis in semantic.axes if axis.kind == "block_binding"),
            key=lambda axis: axis.id,
        )
        expected_coordinates = {
            tuple(zip((axis.id for axis in block_axes), values))
            for values in product(*(
                range(axis.source.details["axis_min"],
                      axis.source.details["axis_min"] + axis.extent)
                for axis in block_axes
            ))
        }
        self.assertEqual(len(census.ctas), 132)
        self.assertEqual({row.coordinates for row in census.ctas}, expected_coordinates)
        self.assertEqual(census.semantic_digest, content_digest(semantic))
        self.assertEqual(census.bound_schedule_digest, content_digest(profile.source_dag.graph))
        self.assertEqual(census.work_digest, content_digest(costs.source_work))
        context = profile.source_dag.quantity_context
        self.assertEqual(
            census.quantity_context_digest,
            None if context is None else content_digest(context.payload()),
        )
        self.assertEqual(census.externally_iterated_axis_ids, costs.externally_iterated_axis_ids)
        for row in census.ctas:
            self.assertTrue(math.isfinite(row.compute_flops))
            self.assertGreaterEqual(row.compute_flops, 0)
            self.assertGreaterEqual(row.logical_read_bytes, 0)
            self.assertGreaterEqual(row.logical_write_bytes, 0)
        selected = min(census.ctas, key=lambda row: (-row.compute_flops, row.coordinates))
        self.assertEqual(census.selected_coordinates, selected.coordinates)
        self.assertEqual(costs.synchronization.cta_coordinates, selected.coordinates)
        self.assertTrue(costs.synchronization.finite_expansion_complete)
        self.assertEqual(costs.synchronization.synchronization_status, "complete")
        self.assertFalse(costs.synchronization.unresolved)
        self.assertEqual(costs.data_proof.status, "complete", costs.data_proof.unresolved)
        self.assertFalse(costs.data_proof.unresolved)

        # Census totals are not 132 DAGs. Reconcile only the selected CTA.
        accounted = {phase.phase_id for phase in costs.source_work.phases if phase.operations}
        owners = tuple(node for node in costs.projection.instances if node.workload_owner)
        actual = Counter(node.source_phase_id for node in owners)
        self.assertEqual(dict(selected.phase_counts), {phase: actual[phase] for phase in accounted})
        self.assertEqual(len({node.id for node in owners}), len(owners))
        self.assertEqual(
            {(item.occurrence_id, item.source_phase_id) for item in native.phase_timings},
            {(node.id, node.source_phase_id) for node in owners},
        )
        self.assertEqual(len(native.phase_timings), len(owners))
        self.assertEqual({item.role for item in native.phase_timings}, {"finite_instance"})
        self.assertIsNone(costs.periodic)
        self.assertIsNone(pipeline.best_combined_ii_s)
        self.assertIsNone(pipeline.worst_combined_ii_s)
        self.assertFalse(pipeline.search_complete)
        self.assertEqual(len(pipeline.candidates), 1)
        for latency in native.ordered_range_s:
            self.assertTrue(math.isfinite(latency))
            self.assertGreater(latency, 0)
        self.assertEqual(native.periodic_best_order.ii_mode, "finite_source_order")
        self.assertFalse(native.periodic_best_order.search_complete)
        self.assertEqual(
            native.periodic_best_order.official_callable,
            "tilesight.tilesight_new_api.native_executor.model_native",
        )
        self.assertGreaterEqual(native.ordered_range_s[1], native.ordered_range_s[0])

        evidence = native.source_pipeline_evidence
        summary = evidence["cta_workload_summary"]
        self.assertEqual(summary["cta_count"], 132)
        self.assertEqual(summary["selected_coordinates"], selected.coordinates)
        self.assertEqual(summary["selection_policy"], "maximum_compute_flops_then_coordinate")
        self.assertTrue(summary["same_pipeline_assumption"])
        self.assertEqual(summary["maximum_flops"], selected.compute_flops)
        self.assertEqual(summary["minimum_flops"], min(row.compute_flops for row in census.ctas))
        self.assertAlmostEqual(
            summary["mean_flops"], sum(row.compute_flops for row in census.ctas) / 132
        )
        for direction in ("read", "write"):
            self.assertEqual(
                summary[f"logical_{direction}_bytes_total"],
                sum(getattr(row, f"logical_{direction}_bytes") for row in census.ctas),
            )
        self.assertNotIn("cta_completion_summary", evidence)
        self.assertNotIn("classes", evidence)
        self.assertIn(
            "representative selected by maximum compute FLOPs; not a proof of maximum latency",
            native.assumptions,
        )
        self.assertIn("logical access demand is not cache-adjusted DRAM traffic", native.assumptions)
        self.assertEqual(evidence["finite_schedule_identity"], pipeline.identity_payload())
        self.assertEqual(
            evidence["finite_schedule_identity_digest"], content_digest(pipeline.identity_payload())
        )
        payload = profile.payload()
        result = payload["results"]["kernel_body_latency"]
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["selection_policy"], "finite_source_order_candidate")
        self.assertTrue(math.isfinite(result["seconds"]))
        self.assertGreater(result["seconds"], 0)
        self.assertEqual(payload["results"]["periodic_ii"], [])
        self.assertEqual(native.digest(), native.digest())
        json.dumps(payload, sort_keys=True)

    @unittest.skipUnless(
        os.environ.get(TILESIGHT_SOURCE_ROOT_ENV),
        f"set {TILESIGHT_SOURCE_ROOT_ENV} for installed-style CLI verification",
    )
    def test_source_cli_writes_a_complete_result_to_its_report_file(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            exit_code = source_cli_main(
                [
                    str(REPO_ROOT / "tests/fixtures/source_examples/kernels/gemm.py") + ":build_kernel",
                    "--target", "sm_90a",
                    "--factory-args",
                    '{"m":8192,"n":8192,"k":8192}',
                    "--specialization",
                    (
                        '{"block_M":128,"block_N":128,"block_K":64,'
                        '"num_stages":3,"thread_num":128,'
                        '"enable_rasteration":false}'
                    ),
                    "--output",
                    str(output),
                ]
            )
            payload = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["status"], "complete")
        self.assertGreater(
            payload["results"]["kernel_body_latency"]["seconds"],
            0.0,
        )
        self.assertEqual(len(payload["digest"]), 64)


if __name__ == "__main__":
    unittest.main()
