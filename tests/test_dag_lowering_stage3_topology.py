from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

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
                "initialize.fragment",
                "transfer.synchronous.global_to_dynamic_shared",
                "transfer.synchronous.global_to_dynamic_shared",
                "contraction.dynamic_shared_fragment",
                "transfer.synchronous.fragment_to_dynamic_shared",
                "transfer.synchronous.dynamic_shared_to_global",
            ),
        )
        self.assertEqual(len(projection.periodic_descriptors), 1)
        periodic_region_id = projection.periodic_descriptors[0].region_id
        self.assertTrue(periodic_region_id.startswith("schedule.loop."))
        self.assertEqual(
            projection.periodic_descriptors[0].iteration_semantics,
            32,
        )
        self.assertEqual(
            projection.native_root_region_ids,
            ("schedule.root.full_kernel",),
        )
        self.assertCountEqual(
            _region_phase_occurrences(projection, "schedule.root.full_kernel"),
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
        contraction_phase = next(
            item.phase_id
            for item in projection.phases
            if item.semantic_kind == "contraction"
        )
        self.assertEqual(projection.carries[0].source_phase_id, contraction_phase)

    def test_reduce_and_conv_are_full_native_without_fake_periodic_axes(self):
        expected = {
            "reduce_sum_4096x1024_fp16": (
                "schedule.root.full_kernel",
                5,
                [],
            ),
            "conv2d_1x1_n1_c128_h64_w64_o256_fp16": (
                "schedule.root.full_kernel",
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
        conv = self.projections["conv2d_1x1_n1_c128_h64_w64_o256_fp16"]
        # An accumulator recurrence remains a semantic fact when K has one
        # iteration. It does not introduce a second finite execution; the
        # official finite expansion is checked in test_single_iteration_carry.
        (carry,) = conv.carries
        (contraction_phase,) = (
            item.phase_id for item in conv.phases
            if item.semantic_kind == "contraction"
        )
        self.assertEqual(carry.source_phase_id, contraction_phase)
        self.assertEqual(carry.target_phase_id, contraction_phase)
        self.assertEqual(carry.iteration_distance, 1)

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
                f"schedule.persistent.class_{index}.steady_middle"
                for index in range(2, 16)
            ),
        )
        self.assertTrue(
            all(
                item.actor_roles == ("actor_0", "actor_1", "actor_2")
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
                {
                    item.acquire_phase_id,
                    *item.release_candidate_phase_ids,
                }.issubset(middle_phases)
                for item in projection.pipeline_buffers
            )
        )
        self.assertTrue(
            all(item.release_phase_id is None for item in projection.pipeline_buffers)
        )
        self.assertEqual(
            {item.release_policy for item in projection.pipeline_buffers},
            {"deferred_common_resource_order"},
        )
        self.assertTrue(
            all(
                item.release_requirement is not None
                for item in projection.pipeline_buffers
            )
        )
        self.assertEqual(
            {
                item.release_requirement.required_work_family
                for item in projection.pipeline_buffers
            },
            {"contraction"},
        )
        self.assertTrue(
            all(
                len(item.release_candidate_phase_ids) == 2
                for item in projection.pipeline_buffers
            )
        )
        self.assertFalse(projection.native_root_region_ids)
        self.assertEqual(len(projection.persistent_partitions), 1)
        partition = projection.persistent_partitions[0]
        self.assertEqual(partition.assignment_count, 256)
        self.assertEqual(partition.sub_work_items_per_assignment, 2)
        self.assertEqual(partition.work_class_values, tuple(range(1, 17)))
        self.assertEqual(partition.class_multiplicities, (32,) * 16)
        self.assertEqual(
            {item.operation_semantics for item in guarded},
            {"guarded_equivalent"},
        )
        self.assertEqual(
            {item.policy for item in projection.branch_resolutions},
            {
                "actor_partition",
                "guarded_equivalent",
                "iteration_boundary",
                "persistent_scheduler",
            },
        )

    def test_attention_first_and_last_predicates_are_concretely_specialized(self):
        from tilesight_for_tilelang.lowering.topology import _Facts
        from tilesight_for_tilelang.semantic_order import semantic_region_ancestors

        case_id = "attention_persistent_b1_h32_s2048_d128_fp16"
        semantic = self.bundles[case_id].semantic
        projection = self.projections[case_id]
        expressions = {item.id: item for item in semantic.expressions}
        facts = _Facts(semantic)
        phase_by_operation = {
            operation_id: phase.phase_id
            for phase in projection.phases
            for operation_id in phase.operation_ids
        }

        def expression_opcodes(root_id):
            result = set()
            stack = [root_id]
            while stack:
                item = expressions[stack.pop()]
                result.add(item.opcode)
                stack.extend(item.operand_ids)
            return result

        last_controls = tuple(
            item
            for item in semantic.controls
            if item.kind == "conditional_branch"
            and item.condition_expr_id
            and any(
                opcode.startswith("var:n_idx")
                for opcode in expression_opcodes(item.condition_expr_id)
            )
            and any(
                opcode.startswith("var:loop_range")
                for opcode in expression_opcodes(item.condition_expr_id)
            )
        )
        self.assertTrue(last_controls)
        last_true_phase_ids = {
            phase_by_operation[operation.id]
            for control in last_controls
            for operation in semantic.operations
            if control.true_region_id
            and control.true_region_id
            in semantic_region_ancestors(semantic.regions, operation.region_id)
            and facts.operation_enabled(
                operation,
                {"n_idx": 0, "loop_range": 1},
                variable_prefixes=("n_idx", "loop_range"),
            )
        }
        projected_regions = {item.region_id: item for item in projection.regions}
        self.assertTrue(
            last_true_phase_ids.issubset(
                set(projected_regions["schedule.persistent.class_0.first"].child_ids)
            )
        )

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

    def test_attention_proofs_fail_closed_under_independent_mutations(self):
        from tilesight_for_tilelang.lowering.topology import SemanticStructuralDeriver
        from tilesight_for_tilelang.semantic_order import semantic_region_ancestors

        semantic = self.bundles["attention_persistent_b1_h32_s2048_d128_fp16"].semantic
        regions = semantic.regions

        def operations_under(region_id):
            return tuple(
                item
                for item in semantic.operations
                if region_id in semantic_region_ancestors(regions, item.region_id)
            )

        parity = next(
            item
            for item in semantic.controls
            if item.kind == "conditional_branch"
            and item.true_region_id
            and item.false_region_id
            and len(operations_under(item.true_region_id)) == 1
            and len(operations_under(item.false_region_id)) == 1
        )
        false_operation = operations_under(parity.false_region_id)[0]
        changed_operations = tuple(
            replace(item, side_effect_status="unknown")
            if item.id == false_operation.id
            else item
            for item in semantic.operations
        )
        slot_zero = next(item for item in semantic.buffers if item.name == "k_smem_0")
        extra_slot = replace(
            slot_zero,
            id="buffer:mutation_k_slot_2",
            stable_id="vnext.buffer:mutation_k_slot_2",
            occurrence_ids=(),
            name="k_smem_2",
        )
        n_loop = next(item for item in semantic.loops if item.trip_count_expr_id)
        persistent_loop = next(item for item in semantic.loops if item.persistent)
        exit_control_id = persistent_loop.exit_control_ids[0]
        zero_expression = next(
            item
            for item in semantic.expressions
            if type(item.literal) is int and item.literal == 0
        )
        false_access = next(
            item
            for item in semantic.accesses
            if item.id in false_operation.access_ids and item.index_root_ids
        )
        changed_index_roots = (
            zero_expression.id,
            *false_access.index_root_ids[1:],
        )
        contraction_parity = next(
            item
            for item in semantic.controls
            if item.kind == "conditional_branch"
            and item.true_region_id
            and item.false_region_id
            and len(operations_under(item.true_region_id)) == 1
            and operations_under(item.true_region_id)[0].kind == "contraction"
        )
        contraction_false = operations_under(contraction_parity.false_region_id)[0]
        payload = contraction_false.primitive_payload
        self.assertIsNotNone(payload)
        changed_payload = replace(
            payload,
            arguments=tuple(
                replace(argument, literal=not argument.literal)
                if argument.name == "clear_accum"
                else argument
                for argument in payload.arguments
            ),
        )
        changed_contraction_operations = tuple(
            replace(item, primitive_payload=changed_payload)
            if item.id == contraction_false.id
            else item
            for item in semantic.operations
        )
        carry_template = semantic.carries[0]
        contraction_state_access_id = contraction_false.access_ids[-1]
        contraction_state_access = next(
            item for item in semantic.accesses if item.id == contraction_state_access_id
        )
        changed_carry = replace(
            carry_template,
            id="carry:mutation_guarded_state",
            stable_id="vnext.carry:mutation_guarded_state",
            occurrence_ids=(),
            loop_id=n_loop.id,
            state_access_ids=(contraction_state_access_id,),
            state_buffer_id=contraction_state_access.buffer_id,
            source_write_access_ids=(contraction_state_access_id,),
            target_read_access_ids=(contraction_state_access_id,),
            source_control_id=None,
            target_control_id=None,
            iteration_distance=2,
        )
        mutations = {
            "guarded_value_or_effect": replace(semantic, operations=changed_operations),
            "third_pipeline_slot": replace(
                semantic, buffers=(*semantic.buffers, extra_slot)
            ),
            "guarded_access_index": replace(
                semantic,
                accesses=tuple(
                    replace(item, index_root_ids=changed_index_roots)
                    if item.id == false_access.id
                    else item
                    for item in semantic.accesses
                ),
            ),
            "guarded_access_predicate": replace(
                semantic,
                accesses=tuple(
                    replace(item, predicate_expr_id=zero_expression.id)
                    if item.id == false_access.id
                    else item
                    for item in semantic.accesses
                ),
            ),
            "guarded_work_payload": replace(
                semantic, operations=changed_contraction_operations
            ),
            "guarded_state_carry": replace(
                semantic,
                carries=(*semantic.carries, changed_carry),
            ),
            "guarded_successor_reconvergence": replace(
                semantic,
                regions=tuple(
                    replace(item, parent_id=semantic.root_region_id)
                    if item.id == parity.false_region_id
                    else item
                    for item in semantic.regions
                ),
            ),
            "persistent_loop_range": replace(
                semantic,
                loops=tuple(
                    replace(item, trip_count_expr_id=zero_expression.id)
                    if item.id == n_loop.id
                    else item
                    for item in semantic.loops
                ),
            ),
            "persistent_assignment_guard": replace(
                semantic,
                controls=tuple(
                    replace(item, condition_expr_id=zero_expression.id)
                    if item.id == exit_control_id
                    else item
                    for item in semantic.controls
                ),
            ),
        }
        for name, mutated in mutations.items():
            with self.subTest(mutation=name):
                projection = SemanticStructuralDeriver().derive(semantic=mutated)
                self.assertEqual(projection.status, "partial")
                self.assertFalse(projection.periodic_descriptors)
                self.assertFalse(projection.persistent_work_unit_classes)
                self.assertIn(
                    "DAG_STRUCTURAL_PROOF_INCOMPLETE",
                    {item.code for item in projection.diagnostics},
                )

    def test_symbolic_extent_requires_binding_and_then_concretizes(self):
        from tilesight_for_tilelang.lowering.topology import SemanticStructuralDeriver

        semantic = self.bundles["gemm_1024_fp16"].semantic
        source_expression = semantic.expressions[0]
        symbolic_expression = replace(
            source_expression,
            id="expr:mutation_k_tiles",
            stable_id="vnext.expression:mutation_k_tiles",
            occurrence_ids=(),
            opcode="var:k_tiles",
            expression_class="reference",
            operand_ids=(),
            literal=None,
            access_leaf_id=None,
        )
        pipelined = next(
            item for item in semantic.loops if item.loop_kind == "pipelined"
        )
        mutated = replace(
            semantic,
            expressions=(*semantic.expressions, symbolic_expression),
            loops=tuple(
                replace(
                    item,
                    trip_count=None,
                    trip_count_expr_id=symbolic_expression.id,
                )
                if item.id == pipelined.id
                else item
                for item in semantic.loops
            ),
        )
        unresolved = SemanticStructuralDeriver().derive(semantic=mutated)
        self.assertEqual(unresolved.status, "partial")
        resolved = SemanticStructuralDeriver().derive(
            semantic=mutated,
            parameter_bindings=(("k_tiles", 32),),
        )
        self.assertEqual(resolved.status, "complete")
        self.assertEqual(resolved.periodic_descriptors[0].iteration_semantics, 32)

    def test_operation_kind_change_does_not_change_structural_routing(self):
        from tilesight_for_tilelang.lowering.topology import SemanticStructuralDeriver

        semantic = self.bundles["reduce_sum_4096x1024_fp16"].semantic
        changed = replace(semantic.operations[1], kind="arithmetic")
        mutated = replace(
            semantic,
            operations=(semantic.operations[0], changed, *semantic.operations[2:]),
        )
        projection = SemanticStructuralDeriver().derive(semantic=mutated)
        self.assertEqual(projection.status, "complete")
        self.assertEqual(
            projection.native_root_region_ids, ("schedule.root.full_kernel",)
        )
        self.assertFalse(projection.diagnostics)
        self.assertEqual(projection.phases[1].semantic_kind, "arithmetic")

    def test_explicit_dependency_is_reconciled_into_phase_topology(self):
        from tilesight_for_tilelang.lowering.topology import SemanticStructuralDeriver
        from tilesight_for_tilelang.vnext_schema import ExplicitDependencyFact

        semantic = self.bundles["gemm_1024_fp16"].semantic
        source = semantic.operations[0]
        target = semantic.operations[-1]
        explicit = ExplicitDependencyFact(
            id="dependency:mutation_explicit",
            stable_id="vnext.dependency:mutation_explicit",
            source=source.source,
            occurrence_ids=(),
            source_fact_id=source.id,
            target_fact_id=target.id,
            kind="program_order",
        )
        projection = SemanticStructuralDeriver().derive(
            semantic=replace(
                semantic,
                explicit_dependencies=(*semantic.explicit_dependencies, explicit),
            )
        )
        self.assertEqual(projection.status, "complete")
        records = {item.evidence_id: item for item in projection.evidence.records}
        matching = tuple(
            item
            for item in projection.dependencies
            if item.kind == "issue_order"
            and any(
                explicit.id in records[evidence_id].semantic_fact_ids
                for evidence_id in item.evidence_ids
            )
        )
        self.assertEqual(len(matching), 1)

    def test_explicit_loop_carried_dependency_is_a_carry_not_an_edge(self):
        from tilesight_for_tilelang.lowering.topology import SemanticStructuralDeriver
        from tilesight_for_tilelang.vnext_schema import ExplicitDependencyFact

        semantic = self.bundles["gemm_1024_fp16"].semantic
        source = semantic.operations[3]
        target = semantic.operations[3]
        explicit = ExplicitDependencyFact(
            id="dependency:mutation_loop_carried",
            stable_id="vnext.dependency:mutation_loop_carried",
            source=source.source,
            occurrence_ids=(),
            source_fact_id=source.id,
            target_fact_id=target.id,
            kind="loop_carried",
            iteration_distance=2,
        )
        projection = SemanticStructuralDeriver().derive(
            semantic=replace(
                semantic,
                explicit_dependencies=(*semantic.explicit_dependencies, explicit),
            )
        )
        self.assertEqual(projection.status, "complete")
        records = {item.evidence_id: item for item in projection.evidence.records}
        matching_carries = tuple(
            item
            for item in projection.carries
            if any(
                explicit.id in records[evidence_id].semantic_fact_ids
                for evidence_id in item.evidence_ids
            )
        )
        self.assertEqual(len(matching_carries), 1)
        self.assertEqual(matching_carries[0].iteration_distance, 2)
        self.assertFalse(
            any(
                explicit.id in records[evidence_id].semantic_fact_ids
                for item in projection.dependencies
                for evidence_id in item.evidence_ids
            )
        )

    def test_dependencies_cover_read_overwrite_and_loop_carry(self):
        from tilesight_for_tilelang.lowering.topology import SemanticStructuralDeriver

        semantic = self.bundles["gemm_1024_fp16"].semantic
        local_buffer = next(item for item in semantic.buffers if item.name == "C_local")
        output_write = semantic.accesses[-1]
        mutated = replace(
            semantic,
            accesses=tuple(
                replace(item, buffer_id=local_buffer.id)
                if item.id == output_write.id
                else item
                for item in semantic.accesses
            ),
        )
        projection = SemanticStructuralDeriver().derive(semantic=mutated)
        self.assertEqual(projection.status, "complete")
        self.assertTrue(
            {"raw", "war", "waw"}.issubset(
                {item.kind for item in projection.dependencies}
            )
        )
        self.assertEqual(len(projection.carries), 1)
        self.assertEqual(projection.carries[0].iteration_distance, 1)

    def test_dependency_frontier_rejects_unordered_multiple_writers(self):
        from tilesight_for_tilelang.lowering.topology import (
            SemanticStructuralDeriver,
            _EvidenceBuilder,
        )

        semantic = self.bundles["gemm_1024_fp16"].semantic
        buffer_id = semantic.buffers[0].id
        access_0, access_1, access_2 = (
            replace(semantic.accesses[index], id=f"mutation:access:{index}")
            for index in range(3)
        )
        access_0 = replace(access_0, buffer_id=buffer_id, access_kind="write")
        access_1 = replace(access_1, buffer_id=buffer_id, access_kind="write")
        access_2 = replace(access_2, buffer_id=buffer_id, access_kind="read")
        writer_0 = replace(
            semantic.operations[0],
            id="mutation:writer:0",
            region_id="mutation:region:writer:0",
            access_ids=(access_0.id,),
        )
        writer_1 = replace(
            semantic.operations[1],
            id="mutation:writer:1",
            region_id="mutation:region:writer:1",
            access_ids=(access_1.id,),
        )
        reader = replace(
            semantic.operations[2],
            id="mutation:reader",
            region_id="mutation:region:reader",
            access_ids=(access_2.id,),
        )
        operations = (writer_0, writer_1, reader)
        before = {
            (writer_0.region_id, reader.region_id),
            (writer_1.region_id, reader.region_id),
        }
        facts = SimpleNamespace(
            semantic=SimpleNamespace(
                controls=(), explicit_dependencies=(), loops=()
            ),
            accesses={item.id: item for item in (access_0, access_1, access_2)},
            buffers={item.id: item for item in semantic.buffers},
            controls={},
            regions={},
            precedes=lambda left, right: (left, right) in before,
        )
        phase_by_operation = {
            writer_0.id: "phase.writer.0",
            writer_1.id: "phase.writer.1",
            reader.id: "phase.reader",
        }
        dependencies, issues = SemanticStructuralDeriver()._dependencies(
            facts,
            operations,
            phase_by_operation,
            _EvidenceBuilder(),
        )
        self.assertTrue(any("unordered reaching writers" in item for item in issues))
        self.assertEqual(
            {
                item.source_phase_id
                for item in dependencies
                if item.kind == "raw" and item.target_phase_id == "phase.reader"
            },
            {"phase.writer.0", "phase.writer.1"},
        )

    def test_carry_identity_includes_loop_and_reconciles_exact_duplicates(self):
        from tilesight_for_tilelang.lowering.topology import (
            SemanticStructuralDeriver,
            _EvidenceBuilder,
        )

        semantic = self.bundles["gemm_1024_fp16"].semantic
        buffer_id = semantic.buffers[0].id
        source_access = replace(
            semantic.accesses[0],
            id="mutation:carry:write",
            buffer_id=buffer_id,
            access_kind="write",
        )
        target_access = replace(
            semantic.accesses[1],
            id="mutation:carry:read",
            buffer_id=buffer_id,
            access_kind="read",
        )
        source = replace(
            semantic.operations[0],
            id="mutation:carry:source",
            region_id="mutation:carry:source_region",
            kind="arithmetic",
            access_ids=(source_access.id,),
        )
        target = replace(
            semantic.operations[1],
            id="mutation:carry:target",
            region_id="mutation:carry:target_region",
            kind="arithmetic",
            access_ids=(target_access.id,),
        )
        carry = SimpleNamespace(
            id="mutation:carry:semantic:0",
            state_buffer_id=buffer_id,
            loop_id="mutation:loop:0",
            source_write_access_ids=(source_access.id,),
            target_read_access_ids=(target_access.id,),
            iteration_distance=1,
        )
        other_loop = SimpleNamespace(
            **{
                **carry.__dict__,
                "id": "mutation:carry:semantic:1",
                "loop_id": "mutation:loop:1",
            }
        )
        facts = SimpleNamespace(
            semantic=SimpleNamespace(
                carries=(carry, other_loop), explicit_dependencies=()
            ),
            accesses={
                source_access.id: source_access,
                target_access.id: target_access,
            },
            controls={},
            regions={},
            loop_ancestors=lambda _region_id: (),
        )
        phase_by_operation = {
            source.id: "phase.carry.source",
            target.id: "phase.carry.target",
        }
        evidence = _EvidenceBuilder()
        carries, issues = SemanticStructuralDeriver()._carries(
            facts, (source, target), phase_by_operation, evidence
        )
        self.assertFalse(issues)
        self.assertEqual(len(carries), 2)
        self.assertEqual(len({item.state_id for item in carries}), 2)

        explicit = SimpleNamespace(
            id="mutation:carry:explicit",
            kind="loop_carried",
            source_fact_id=source_access.id,
            target_fact_id=target_access.id,
            token_expr_ids=(),
            iteration_distance=1,
        )
        loop = SimpleNamespace(id="mutation:loop:0")
        duplicate_facts = SimpleNamespace(
            semantic=SimpleNamespace(
                carries=(carry,), explicit_dependencies=(explicit,)
            ),
            accesses=facts.accesses,
            controls={},
            regions={},
            loop_ancestors=lambda _region_id: (loop,),
        )
        evidence = _EvidenceBuilder()
        carries, issues = SemanticStructuralDeriver()._carries(
            duplicate_facts, (source, target), phase_by_operation, evidence
        )
        self.assertFalse(issues)
        self.assertEqual(len(carries), 1)
        records = {item.evidence_id: item for item in evidence.finish().records}
        self.assertTrue(
            any(
                explicit.id in records[evidence_id].semantic_fact_ids
                for evidence_id in carries[0].evidence_ids
            )
        )

    def test_fft_is_stably_partial_and_never_emits_a_model_region(self):
        projection = self.projections["fft_c2c_batch1024_n1024_complex64"]
        self.assertEqual(projection.status, "partial")
        self.assertEqual(
            len(projection.phases),
            len(
                self.bundles["fft_c2c_batch1024_n1024_complex64"].semantic.operations
            ),
        )
        self.assertFalse(projection.periodic_descriptors)
        self.assertFalse(projection.native_root_region_ids)
        self.assertEqual(
            {item.code for item in projection.diagnostics},
            {"DAG_MULTIPLE_LAUNCH_DOMAINS_UNSUPPORTED"},
        )


if __name__ == "__main__":
    unittest.main()
