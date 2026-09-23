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
                REPO_ROOT / "tests/fixtures/historical-baselines/dag-lowering-anchor-manifest-v1.json"
            ).read_text(encoding="utf-8")
        )
        cls.manifest = {item["case_id"]: item for item in manifest["cases"]}
        cls.bundles = {}
        cls.projections = {}
        for case in manifest["cases"]:
            from tests.persistent_source_fixture import anchor_primfunc
            prim_func, _ = anchor_primfunc(case["case_id"])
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
        # All-CTA quantities, not retired family-shaped class/region names.
        from collections import Counter
        from tests.persistent_source_fixture import persistent_source_analysis
        f = persistent_source_analysis()
        self.assertEqual(f.census.status, "complete")
        self.assertEqual(len(f.census.ctas), 132)
        self.assertEqual(len({r.coordinates for r in f.census.ctas}), 132)
        self.assertEqual(Counter(r.compute_flops for r in f.census.ctas),
                         {290154196: 124, 145077098: 8})
        phase_for_op = {op.operation_id: p.phase_id for p in f.work.phases for op in p.operations}
        contractions = {op.id for op in f.source.bundle.semantic.operations if op.kind == "contraction"}
        self.assertEqual(len(contractions), 16)
        self.assertEqual(sum(dict(row.phase_counts)[phase_for_op[op]] for row in f.census.ctas
                             for op in contractions), 4352 * 4)
        selected = next(r for r in f.census.ctas if r.coordinates == f.census.selected_coordinates)
        actual = Counter(n.source_phase_id for n in f.projection.instances if n.workload_owner)
        self.assertTrue(all(actual[p] == count for p, count in selected.phase_counts))
        self.assertEqual(f.sync.cta_coordinates, selected.coordinates)
        self.assertEqual(f.data.status, "complete")
        self.assertFalse(f.data.unresolved)
        self.assertEqual({c.phase_id for c in f.coverage}, {p.id for p in f.source.graph.phases})
        owners = [n.id for n in f.projection.instances if n.workload_owner]
        self.assertEqual(len(owners), len(set(owners)))
        self.assertTrue(f.sync.generations)
        self.assertTrue(f.projection.edges)

    def test_attention_first_and_last_predicates_are_concretely_specialized(self):
        from collections import Counter
        from tests.persistent_source_fixture import persistent_source_analysis
        from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex
        from tilesight_for_tilelang.model.values.finite_state import finite_state_queries
        f = persistent_source_analysis()
        semantic = f.source.bundle.semantic
        index = SourceSemanticIndex(semantic)
        query = index.quantity_resolver.at_axis_values(dict(f.sync.cta_coordinates))
        replay = finite_state_queries(query, f.sync)
        contractions = {o.id: o for o in semantic.operations if o.kind == "contraction"}
        domains = {d.actor_id: d for d in f.sync.actor_domains}
        loops = {loop.region_id: loop for loop in semantic.loops}
        bins = Counter()
        checked_conditions = 0
        kv_axes, pv_actions = set(), []
        for action in f.sync.actions:
            if action.source_fact_id not in contractions:
                continue
            op = contractions[action.source_fact_id]
            clear = next(a.literal for a in op.primitive_payload.arguments if a.name == "clear_accum")
            if not clear:
                pv_actions.append(action)
                continue
            region = index.regions[op.region_id]
            while region.id not in loops or loops[region.id].axis_id not in dict(action.iteration_coordinates):
                region = index.regions[region.parent_id]
            loop = loops[region.id]
            kv_axes.add(loop.axis_id)
            coordinates = dict(action.iteration_coordinates)
            visits = [v for v in f.sync.loop_visits
                      if v.actor_id == action.actor_id and v.region_id == loop.region_id
                      and all(coordinates.get(a) == n for a, n in v.outer_iterations)]
            self.assertEqual(len(visits), 1)
            visit = visits[0]
            offset = coordinates[loop.axis_id] - visit.start
            self.assertTrue(0 <= offset < visit.trip_count)
            first, last = offset == 0, offset == visit.trip_count - 1
            bins["total"] += 1
            bins["first"] += first
            bins["last"] += last
            bins["both"] += first and last
            bins["middle"] += not first and not last
            domain = domains[action.actor_id]
            lane = dict(zip(domain.axis_ids, action.participating_coordinates[0]))
            local = replay(action.id, query.at_axis_values({**coordinates, **lane}))
            for expression, expected in index.branch_conditions[op.region_id]:
                value = local.evaluate(expression, op.region_id).exact
                self.assertIsNotNone(value)
                self.assertEqual(bool(value), expected)
                checked_conditions += 1
        # QK runs in its own KV iteration; PV(k-1) is delayed into the next
        # iteration and the final PV is outside the loop. Do not classify that
        # drain against the outer query loop. Two consumer halves per query.
        self.assertEqual(bins, {"total": 68, "first": 8, "last": 8, "both": 2, "middle": 54})
        self.assertEqual(len(pv_actions), 68)
        self.assertEqual(sum(not kv_axes.intersection(dict(a.iteration_coordinates)) for a in pv_actions), 8)
        self.assertGreater(checked_conditions, bins["total"])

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
        """Stale-proof identity gate, not nine fresh semantic correctness proofs.

        Actual consumers are covered by the Stage C validation mapping, notably
        test_source_pipeline_contracts (slot release), test_ordered_async_access
        (clear/state versions), and test_contextual_migration_mutations (bounds,
        break guards and parent-child consistency). Those tests rebuild evidence.
        """
        from tests.persistent_source_fixture import persistent_source_analysis
        from tilesight_for_tilelang.model.graph.pipeline import project_source_event_phases
        from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex
        from tilesight_for_tilelang.semantic_order import semantic_region_ancestors

        f = persistent_source_analysis()
        semantic = f.source.bundle.semantic
        index = SourceSemanticIndex(semantic)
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
        n_loop = next(item for item in semantic.loops
                      if index.axes[item.axis_id].source.details.get("extent_expr_id")
                      and not item.exit_control_ids)
        persistent_loop = next(item for item in semantic.loops if item.exit_control_ids)
        exit_control = index.controls[persistent_loop.exit_control_ids[0]]
        # Mutate the condition actually guarding break, not the marker itself.
        exit_control_id = max(index.branch_controls_by_region[exit_control.region_id],
                              key=lambda item: len(index.ancestor_ids[index.controls[item[0]].region_id]))[0]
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
            "unused_third_slot_changes_identity": replace(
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
                    replace(item, trip_count=None, trip_count_expr_id=zero_expression.id)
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
                changed = replace(f.source, bundle=replace(f.source.bundle, semantic=mutated))
                # A valid modification (e.g. an unused new buffer) need not be
                # rejected forever, but cannot consume the original proof.
                with self.assertRaisesRegex(ValueError, "source identity mismatch"):
                    project_source_event_phases(changed, f.sync)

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
