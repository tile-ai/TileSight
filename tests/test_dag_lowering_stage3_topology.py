from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path

try:
    import tilelang  # noqa: F401
    import tvm  # noqa: F401

    HAVE_TVM = True
except ImportError:
    HAVE_TVM = False


REPO_ROOT = Path(__file__).resolve().parents[1]


def _region_phase_occurrences(projection, root_id: str) -> tuple[str, ...]:
    regions = {item.region_id: item for item in projection.regions}
    phases = set(projection.phase_ids)
    result: list[str] = []

    def visit(item_id: str) -> None:
        if item_id in phases:
            result.append(item_id)
            return
        region = regions[item_id]
        for child_id in region.child_ids:
            visit(child_id)

    visit(root_id)
    return tuple(result)


@unittest.skipUnless(HAVE_TVM, "TileLang TVM is not importable")
class DagLoweringStage3AnchorTopologyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments.reproducers.gate_dag_lowering_stage1_semantics import (
            _primfunc,
            _resolve_symbol,
        )
        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
        from tilesight_for_tilelang.lowering.topology import SemanticStructuralDeriver

        manifest = json.loads(
            (
                REPO_ROOT / "docs/manifests/dag-lowering-anchor-manifest-v1.json"
            ).read_text(encoding="utf-8")
        )
        cls.manifest = {item["case_id"]: item for item in manifest["cases"]}
        cls.bundles = {}
        cls.projections = {}
        for case in manifest["cases"]:
            builder = _resolve_symbol(case["factory_symbol"])(
                *case["factory_args"], **case["factory_kwargs"]
            )
            prim_func = _primfunc(builder.get_tir(**case["get_tir_kwargs"]))
            _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
                prim_func,
                kernel_id=case["case_id"],
                target_arch=manifest["environment"]["target_arch"],
                specialization=case["get_tir_kwargs"],
            )
            cls.bundles[case["case_id"]] = bundle
            cls.projections[case["case_id"]] = SemanticStructuralDeriver().derive(
                semantic=bundle.semantic
            )

    def test_phase_partition_conserves_every_semantic_operation(self):
        for case_id, bundle in self.bundles.items():
            with self.subTest(case_id=case_id):
                projection = self.projections[case_id]
                projected = tuple(
                    operation_id
                    for phase in projection.phases
                    for operation_id in phase.operation_ids
                )
                self.assertCountEqual(
                    projected,
                    tuple(item.id for item in bundle.semantic.operations),
                )
                self.assertEqual(len(projected), len(set(projected)))
                self.assertTrue(
                    all(item.grouping_evidence_ids for item in projection.phases)
                )
                phase_ids = set(projection.phase_ids)
                self.assertTrue(
                    all(
                        {
                            dependency.source_phase_id,
                            dependency.target_phase_id,
                        }.issubset(phase_ids)
                        for dependency in projection.dependencies
                    )
                )
                self.assertTrue(
                    all(
                        {carry.source_phase_id, carry.target_phase_id}.issubset(
                            phase_ids
                        )
                        for carry in projection.carries
                    )
                )

    def test_gemm_has_one_real_periodic_k_loop_and_one_shared_native_root(self):
        projection = self.projections["gemm_1024_fp16"]
        self.assertEqual(projection.status, "complete")
        self.assertEqual(len(projection.phases), 6)
        self.assertEqual(
            tuple(item.phase_role for item in projection.phases),
            (
                "clear_prologue",
                "load_a",
                "load_b",
                "gemm",
                "cast_copy_to_shared",
                "store_c",
            ),
        )
        self.assertEqual(
            tuple(item.region_id for item in projection.periodic_descriptors),
            ("anchor.gemm.k_mainloop",),
        )
        self.assertEqual(
            projection.periodic_descriptors[0].iteration_semantics,
            32,
        )
        self.assertEqual(
            projection.native_root_region_ids,
            ("anchor.gemm.full_kernel",),
        )
        self.assertCountEqual(
            _region_phase_occurrences(projection, "anchor.gemm.full_kernel"),
            projection.phase_ids,
        )
        self.assertEqual(
            sorted(item.capacity for item in projection.pipeline_buffers),
            [3, 3],
        )
        self.assertEqual(len(projection.carries), 1)
        self.assertEqual(
            projection.carries[0].source_phase_id,
            projection.carries[0].target_phase_id,
        )
        gemm_phase = next(
            item.phase_id for item in projection.phases if item.phase_role == "gemm"
        )
        self.assertEqual(projection.carries[0].source_phase_id, gemm_phase)

    def test_reduce_and_conv_are_full_native_without_fake_periodic_axes(self):
        expected = {
            "reduce_sum_4096x1024_fp16": (
                "anchor.reduce.full_kernel",
                5,
                [],
            ),
            "conv2d_1x1_n1_c128_h64_w64_o256_fp16": (
                "anchor.conv1x1.full_kernel",
                8,
                [2, 2],
            ),
        }
        for case_id, (root_id, phase_count, capacities) in expected.items():
            with self.subTest(case_id=case_id):
                projection = self.projections[case_id]
                self.assertEqual(projection.status, "complete")
                self.assertEqual(len(projection.phases), phase_count)
                self.assertFalse(projection.periodic_descriptors)
                self.assertEqual(projection.native_root_region_ids, (root_id,))
                occurrences = _region_phase_occurrences(projection, root_id)
                self.assertCountEqual(occurrences, projection.phase_ids)
                self.assertEqual(len(occurrences), len(set(occurrences)))
                self.assertEqual(
                    sorted(item.capacity for item in projection.pipeline_buffers),
                    capacities,
                )
        self.assertFalse(
            self.projections["conv2d_1x1_n1_c128_h64_w64_o256_fp16"].carries
        )

    def test_attention_preserves_all_classes_and_only_requests_steady_middle(self):
        projection = self.projections["attention_persistent_b1_h32_s2048_d128_fp16"]
        self.assertEqual(projection.status, "complete")
        guarded = tuple(
            item for item in projection.phases if len(item.operation_ids) > 1
        )
        self.assertEqual(len(guarded), 11)
        self.assertTrue(all(len(item.operation_ids) == 2 for item in guarded))
        evidence = {item.evidence_id: item for item in projection.evidence.records}
        controls = {
            item.id: item
            for item in self.bundles[
                "attention_persistent_b1_h32_s2048_d128_fp16"
            ].semantic.controls
        }
        expressions = {
            item.id: item
            for item in self.bundles[
                "attention_persistent_b1_h32_s2048_d128_fp16"
            ].semantic.expressions
        }
        for phase in guarded:
            record = evidence[phase.grouping_evidence_ids[0]]
            guard_ids = set(record.semantic_fact_ids).intersection(controls)
            self.assertEqual(len(guard_ids), 1)
            guard = controls[guard_ids.pop()]
            self.assertEqual(expressions[guard.condition_expr_id].opcode, "eq")
        classes = projection.persistent_work_unit_classes
        self.assertEqual(len(classes), 16)
        self.assertEqual(
            sum(item.outer_assignment_multiplicity for item in classes),
            512,
        )
        for index, item in enumerate(classes):
            with self.subTest(tile_m=index):
                self.assertEqual(item.class_index, index)
                self.assertEqual(item.loop_range, index + 1)
                self.assertEqual(item.first_iteration_count, 1)
                self.assertEqual(item.steady_middle_count, max(index - 1, 0))
                self.assertEqual(item.last_iteration_count, 0 if index == 0 else 1)
                self.assertEqual(item.drain_finalize_count, 1)
                self.assertIn("repeated_finalize", item.finalize_region_id)
        descriptors = projection.periodic_descriptors
        self.assertEqual(len(descriptors), 14)
        self.assertEqual(
            tuple(item.region_id for item in descriptors),
            tuple(
                f"anchor.attention.tile_m_{index}.steady_middle"
                for index in range(2, 16)
            ),
        )
        self.assertTrue(
            all(
                item.actor_roles == ("producer", "consumer_0", "consumer_1")
                for item in descriptors
            )
        )
        self.assertEqual(
            {item.phase_ids for item in descriptors},
            {descriptors[0].phase_ids},
        )
        middle_phases = set(descriptors[0].phase_ids)
        self.assertEqual(
            sorted(item.capacity for item in projection.pipeline_buffers),
            [2, 2],
        )
        self.assertTrue(
            all(
                len(item.slot_buffer_fact_ids) == 2
                for item in projection.pipeline_buffers
            )
        )
        self.assertTrue(
            all(
                {item.acquire_phase_id, item.release_phase_id}.issubset(middle_phases)
                for item in projection.pipeline_buffers
            )
        )
        self.assertFalse(projection.native_root_region_ids)

    def test_clear_accum_is_typed_and_only_nonclearing_mma_forms_a_carry(self):
        from tilesight_for_tilelang.semantic_order import semantic_region_ancestors

        bundle = self.bundles["attention_persistent_b1_h32_s2048_d128_fp16"]
        accesses = {item.id: item for item in bundle.semantic.accesses}
        values = []
        for operation in bundle.semantic.operations:
            if operation.kind != "contraction":
                continue
            clear = next(
                argument.literal
                for argument in operation.primitive_payload.arguments
                if argument.name == "clear_accum"
            )
            values.append(clear)
            accumulator = accesses[operation.access_ids[2]]
            self.assertEqual(
                accumulator.access_kind,
                "write" if clear else "read_write",
            )
        self.assertIn(True, values)
        self.assertIn(False, values)
        carry_phases = {
            item.source_phase_id
            for item in self.projections[
                "attention_persistent_b1_h32_s2048_d128_fp16"
            ].carries
            if item.source_phase_id == item.target_phase_id
        }
        phase_by_operation = {
            operation_id: phase
            for phase in self.projections[
                "attention_persistent_b1_h32_s2048_d128_fp16"
            ].phases
            for operation_id in phase.operation_ids
        }
        symbolic_loop_regions = {
            item.region_id
            for item in bundle.semantic.loops
            if item.trip_count_expr_id is not None
        }
        for operation in bundle.semantic.operations:
            if operation.kind != "contraction":
                continue
            clear = next(
                argument.literal
                for argument in operation.primitive_payload.arguments
                if argument.name == "clear_accum"
            )
            phase_id = phase_by_operation[operation.id].phase_id
            inside_kv_loop = bool(
                symbolic_loop_regions.intersection(
                    semantic_region_ancestors(
                        bundle.semantic.regions, operation.region_id
                    )
                )
            )
            self.assertEqual(phase_id in carry_phases, not clear and inside_kv_loop)

    def test_attention_missing_actor_loop_fails_closed_without_guessing(self):
        from tilesight_for_tilelang.lowering.topology import SemanticStructuralDeriver

        semantic = self.bundles["attention_persistent_b1_h32_s2048_d128_fp16"].semantic
        n_loops = tuple(item for item in semantic.loops if item.trip_count_expr_id)
        mutated = replace(
            semantic,
            loops=tuple(item for item in semantic.loops if item.id != n_loops[0].id),
        )
        projection = SemanticStructuralDeriver().derive(semantic=mutated)
        self.assertEqual(projection.status, "partial")
        self.assertFalse(projection.periodic_descriptors)
        self.assertFalse(projection.persistent_work_unit_classes)
        self.assertEqual(
            {item.code for item in projection.diagnostics},
            {"DAG_STRUCTURAL_PROOF_INCOMPLETE"},
        )

    def test_fft_is_stably_partial_and_never_emits_a_model_region(self):
        projection = self.projections["fft_c2c_batch1024_n1024_complex64"]
        self.assertEqual(projection.status, "partial")
        self.assertEqual(len(projection.phases), 191)
        self.assertFalse(projection.periodic_descriptors)
        self.assertFalse(projection.native_root_region_ids)
        self.assertEqual(
            {item.code for item in projection.diagnostics},
            {"DAG_FFT_MULTILAUNCH_TOPOLOGY_UNREGISTERED"},
        )


if __name__ == "__main__":
    unittest.main()
