from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tests.catalog_coverage import covers_catalog_rules
from tilesight_for_tilelang.catalog.types import FallbackPolicy


def _unresolved_fixture():
    from tests.test_vnext_phase0_contracts import _valid_bundle

    return replace(
        _valid_bundle(),
        compiled_constraints=None,
        resolved_schedule=None,
        realized_trace=None,
    )


def _append_action(bundle, *, access_kind: str | None = None):
    from tests.test_vnext_phase0_contracts import _source
    from tilesight_for_tilelang.vnext_schema import (
        BufferAccessFact,
        CandidateScheduleAction,
        OccurrenceDisposition,
        SemanticOperationFact,
        SemanticRegionFact,
    )

    tree = bundle.semantic
    access = (
        None
        if access_kind is None
        else BufferAccessFact(
            "access:second",
            "access:second",
            _source(),
            ("occ:second",),
            tree.accesses[0].buffer_id,
            access_kind,
            tree.accesses[0].index_root_ids,
            region_shape=tree.accesses[0].region_shape,
            enclosing_axis_ids=tree.accesses[0].enclosing_axis_ids,
        )
    )
    operation = SemanticOperationFact(
        "op:second",
        "op:second",
        _source(),
        ("occ:second",),
        "elementwise",
        "region:second",
        tree.operations[0].domain_id,
        access_ids=() if access is None else (access.id,),
        side_effect_status=(
            "pure" if access is None else "read" if access_kind == "read" else "write"
        ),
    )
    region = SemanticRegionFact(
        "region:second",
        "region:second",
        _source(),
        ("occ:second",),
        "operation",
        tree.root_region_id,
        operation_id=operation.id,
    )
    root = replace(tree.regions[0], child_ids=(*tree.regions[0].child_ids, region.id))
    action = CandidateScheduleAction(
        "action:second",
        (region.id,),
        operation_ids=(operation.id,),
        access_ids=() if access is None else (access.id,),
        requested_completion_semantics="synchronous",
        producer_id="fixture_candidate_analyzer",
        producer_version="1",
    )
    fact_ids = (
        (operation.id, region.id)
        if access is None
        else (access.id, operation.id, region.id)
    )
    semantic = replace(
        tree,
        accesses=tree.accesses if access is None else (*tree.accesses, access),
        operations=(*tree.operations, operation),
        regions=(root, *tree.regions[1:], region),
        census_occurrence_ids=(*tree.census_occurrence_ids, "occ:second"),
        dispositions=(
            *tree.dispositions,
            OccurrenceDisposition(
                "occ:second", "body.child[1]", "decoded_operation", fact_ids
            ),
        ),
    )
    overlay = replace(bundle.physical_overlay, coverage_state="partial")
    return replace(
        bundle,
        semantic=semantic,
        candidate_actions=(*bundle.candidate_actions, action),
        physical_overlay=overlay,
    ), action


class VNextScheduleResolverTest(unittest.TestCase):
    def test_typed_dependency_is_conserved_when_endpoints_lack_direct_owners(self):
        from tests.test_vnext_phase0_contracts import _source
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import ExplicitDependencyFact

        bundle = _unresolved_fixture()
        tree = bundle.semantic
        dependency = ExplicitDependencyFact(
            "dependency:nested-context",
            "dependency:nested-context",
            _source(),
            ("occ:op",),
            tree.expressions[0].id,
            tree.buffers[0].id,
            "program_order",
        )
        op_disposition = next(
            item for item in tree.dispositions if item.occurrence_id == "occ:op"
        )
        semantic = replace(
            tree,
            explicit_dependencies=(dependency,),
            dispositions=tuple(
                replace(item, fact_ids=(*item.fact_ids, dependency.id))
                if item == op_disposition
                else item
                for item in tree.dispositions
            ),
        )
        graph = resolve_schedule(replace(bundle, semantic=semantic)).resolved_schedule
        self.assertEqual(
            graph.unresolved_dependency_evidence_ids, (dependency.id,)
        )
        self.assertFalse(
            any(dependency.id in item.evidence_ids for item in graph.dependencies)
        )
        self.assertEqual(graph.coverage_state, "partial")
        self.assertIn(
            "VNEXT_TYPED_DEPENDENCY_UNRESOLVED",
            {item.code for item in graph.diagnostics},
        )

    def test_same_phase_typed_dependency_is_consumed_as_internal(self):
        from tests.test_vnext_phase0_contracts import _source
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import ExplicitDependencyFact

        bundle = _unresolved_fixture()
        tree = bundle.semantic
        dependency = ExplicitDependencyFact(
            "dependency:phase-internal",
            "dependency:phase-internal",
            _source(),
            ("occ:op",),
            tree.operations[0].id,
            tree.accesses[0].id,
            "program_order",
        )
        semantic = replace(
            tree,
            explicit_dependencies=(dependency,),
            dispositions=tuple(
                replace(item, fact_ids=(*item.fact_ids, dependency.id))
                if item.occurrence_id == "occ:op"
                else item
                for item in tree.dispositions
            ),
        )
        graph = resolve_schedule(replace(bundle, semantic=semantic)).resolved_schedule
        self.assertEqual(
            graph.consumed_internal_dependency_evidence_ids, (dependency.id,)
        )
        self.assertFalse(graph.unresolved_dependency_evidence_ids)
        self.assertFalse(
            any(dependency.id in item.evidence_ids for item in graph.dependencies)
        )

    def test_split_endpoint_projects_typed_dependency_to_each_external_phase(self):
        from tests.test_vnext_phase0_contracts import _source
        from tilesight_for_tilelang.schedule_resolver import (
            project_schedule_dependencies,
        )
        from tilesight_for_tilelang.vnext_schema import (
            ExplicitDependencyFact,
            ResolvedPhase,
        )

        bundle, second_action = _append_action(_unresolved_fixture())
        tree = bundle.semantic
        first_action = bundle.candidate_actions[0]
        dependency = ExplicitDependencyFact(
            "dependency:split-to-one",
            "dependency:split-to-one",
            _source(),
            ("occ:op",),
            tree.operations[0].id,
            tree.operations[-1].id,
            "program_order",
        )
        semantic = replace(
            tree,
            explicit_dependencies=(dependency,),
            dispositions=tuple(
                replace(item, fact_ids=(*item.fact_ids, dependency.id))
                if item.occurrence_id == "occ:op"
                else item
                for item in tree.dispositions
            ),
        )
        phases = (
            ResolvedPhase(
                "phase:split-one",
                "actor:one",
                first_action.semantic_region_ids,
                (first_action.id,),
            ),
            ResolvedPhase(
                "phase:split-two",
                "actor:two",
                first_action.semantic_region_ids,
                (first_action.id,),
            ),
            ResolvedPhase(
                "phase:target",
                "actor:target",
                second_action.semantic_region_ids,
                (second_action.id,),
            ),
        )
        edges, diagnostics, internal, unresolved = project_schedule_dependencies(
            replace(bundle, semantic=semantic), phases
        )
        self.assertEqual(
            {(item.source_phase_id, item.target_phase_id) for item in edges},
            {
                ("phase:split-one", "phase:target"),
                ("phase:split-two", "phase:target"),
            },
        )
        self.assertFalse(diagnostics)
        self.assertFalse(internal)
        self.assertFalse(unresolved)

    def test_schema_rejects_fused_binding_without_joint_candidate(self):
        from tests.test_vnext_phase0_contracts import _source
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import (
            SemanticPhysicalBinding,
            validate_vnext_bundle,
        )

        bundle, second_action = _append_action(_unresolved_fixture())
        overlay = bundle.physical_overlay
        first_action = bundle.candidate_actions[0]
        physical_id = overlay.instruction_groups[0].id
        joint = SemanticPhysicalBinding(
            "binding-candidate:joint",
            "action",
            "candidate",
            (first_action.id, second_action.id),
            (physical_id,),
            _source("generated_cuda"),
            1.0,
            (physical_id,),
        )
        resolved = resolve_schedule(
            replace(
                bundle,
                physical_overlay=replace(
                    overlay,
                    binding_candidates=(*overlay.binding_candidates, joint),
                ),
            )
        )
        independent_second = replace(
            overlay.binding_candidates[1],
            id="binding-candidate:independent-second",
            semantic_fact_ids=(second_action.id,),
        )
        action_binding = next(
            item
            for item in resolved.resolved_schedule.bindings
            if item.scope == "action"
        )
        with self.assertRaisesRegex(ValueError, "exact binding requires"):
            replace(action_binding, kind="exact")
        forged_binding = replace(
            action_binding,
            evidence_ids=(
                overlay.binding_candidates[1].id,
                independent_second.id,
            ),
        )
        forged = replace(
            resolved,
            physical_overlay=replace(
                resolved.physical_overlay,
                binding_candidates=(
                    overlay.binding_candidates[0],
                    overlay.binding_candidates[1],
                    independent_second,
                ),
            ),
            resolved_schedule=replace(
                resolved.resolved_schedule,
                bindings=tuple(
                    forged_binding if item.id == action_binding.id else item
                    for item in resolved.resolved_schedule.bindings
                ),
            ),
        )
        validation = validate_vnext_bundle(forged)
        self.assertFalse(validation.valid)
        self.assertIn(
            "VNEXT_BINDING_JOINT_WITNESS_MISSING",
            {item.code for item in validation.diagnostics},
        )

    def test_conflicting_joint_witnesses_account_for_subsumed_candidates(self):
        from tests.test_vnext_phase0_contracts import _source
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import SemanticPhysicalBinding

        bundle, second_action = _append_action(_unresolved_fixture())
        overlay = bundle.physical_overlay
        first_action = bundle.candidate_actions[0]
        original_group = overlay.instruction_groups[0]
        second_group = replace(
            original_group,
            id="physical:add:conflict-second",
            instruction_fingerprints=("add.f16.conflict-second",),
            source=_source(
                "generated_cuda",
                occurrences=1,
                coverage_signature="instruction:cuda_core:add.f16.conflict-second",
            ),
        )
        split = SemanticPhysicalBinding(
            "binding-candidate:split-conflict",
            "action",
            "candidate",
            (first_action.id,),
            (original_group.id, second_group.id),
            _source("generated_cuda"),
            1.0,
            (original_group.id, second_group.id),
        )
        fused = SemanticPhysicalBinding(
            "binding-candidate:fused-conflict",
            "action",
            "candidate",
            (first_action.id, second_action.id),
            (original_group.id,),
            _source("generated_cuda"),
            1.0,
            (original_group.id,),
        )
        result = resolve_schedule(
            replace(
                bundle,
                physical_overlay=replace(
                    overlay,
                    occurrence_coverages=(
                        replace(
                            overlay.occurrence_coverages[0],
                            observed_executable_occurrences=2,
                            observed_signature_counts=(
                                ("instruction:cuda_core:add.f16", 1),
                                (
                                    "instruction:cuda_core:add.f16.conflict-second",
                                    1,
                                ),
                            ),
                            evidence_occurrence_counts=(
                                (original_group.id, 1),
                                (second_group.id, 1),
                            ),
                        ),
                    ),
                    instruction_groups=(*overlay.instruction_groups, second_group),
                    binding_candidates=(
                        *overlay.binding_candidates,
                        split,
                        fused,
                    ),
                    coverage_state="partial",
                ),
            )
        )
        graph = result.resolved_schedule
        self.assertEqual(
            set(graph.unresolved_binding_candidate_ids),
            {overlay.binding_candidates[1].id, split.id, fused.id},
        )
        self.assertFalse(any(item.scope == "action" for item in graph.bindings))
        self.assertEqual(graph.coverage_state, "partial")

    def test_overlapping_independent_candidates_do_not_invent_fusion(self):
        from tests.test_vnext_phase0_contracts import _source
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import SemanticPhysicalBinding

        bundle, second_action = _append_action(_unresolved_fixture())
        overlay = bundle.physical_overlay
        competing = SemanticPhysicalBinding(
            "binding-candidate:second",
            "action",
            "candidate",
            (second_action.id,),
            (overlay.instruction_groups[0].id,),
            _source("generated_cuda"),
            0.9,
            (overlay.instruction_groups[0].id,),
        )
        result = resolve_schedule(
            replace(
                bundle,
                physical_overlay=replace(
                    overlay,
                    binding_candidates=(*overlay.binding_candidates, competing),
                ),
            )
        )
        graph = result.resolved_schedule
        self.assertFalse(any(item.kind == "fused" for item in graph.bindings))
        self.assertEqual(
            set(graph.unresolved_binding_candidate_ids),
            {"binding-candidate:add", competing.id},
        )
        self.assertEqual(graph.coverage_state, "partial")
        self.assertIn(
            "VNEXT_BINDING_CANDIDATES_CONFLICT",
            {item.code for item in graph.diagnostics},
        )

    @covers_catalog_rules(
        test_id="TEST.SCH.DEPENDENCY.001",
        rule_ids=("SCH.DEPENDENCY.CONSERVATION.001",),
        expected_policy=FallbackPolicy.REJECT,
    )
    def test_dataflow_direction_is_invariant_to_candidate_tuple_order(self):
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle, second_action = _append_action(
            _unresolved_fixture(), access_kind="read"
        )
        first_action = bundle.candidate_actions[0]
        first_access = replace(bundle.semantic.accesses[0], access_kind="write")
        first_operation = replace(
            bundle.semantic.operations[0], side_effect_status="write"
        )
        bundle = replace(
            bundle,
            semantic=replace(
                bundle.semantic,
                accesses=(first_access, *bundle.semantic.accesses[1:]),
                operations=(first_operation, *bundle.semantic.operations[1:]),
            ),
        )

        def edges(candidate_actions):
            graph = resolve_schedule(
                replace(bundle, candidate_actions=candidate_actions)
            ).resolved_schedule
            phase_action = {
                phase.id: phase.candidate_action_ids for phase in graph.phases
            }
            dependency_edges = {
                (
                    phase_action[item.source_phase_id],
                    phase_action[item.target_phase_id],
                    item.kind,
                )
                for item in graph.dependencies
                if item.kind in {"read_after_write", "write_after_read"}
            }
            return dependency_edges, tuple(
                phase.candidate_action_ids for phase in graph.phases
            )

        expected = {((first_action.id,), (second_action.id,), "read_after_write")}
        forward = edges((first_action, second_action))
        reversed_input = edges((second_action, first_action))
        self.assertEqual(forward[0], expected)
        self.assertEqual(reversed_input[0], expected)
        self.assertEqual(forward[1], reversed_input[1])
        resolved = resolve_schedule(
            replace(bundle, candidate_actions=(first_action, second_action))
        )
        forged = replace(
            resolved,
            resolved_schedule=replace(
                resolved.resolved_schedule,
                dependencies=(),
            ),
        )
        self.assertIn(
            "VNEXT_REQUIRED_DEPENDENCY_DROPPED",
            {item.code for item in validate_vnext_bundle(forged).diagnostics},
        )
        shared_bundle = replace(
            bundle,
            semantic=replace(
                bundle.semantic,
                buffers=(replace(bundle.semantic.buffers[0], scope="shared"),),
            ),
            physical_overlay=replace(
                bundle.physical_overlay,
                memory_allocations=(
                    replace(
                        bundle.physical_overlay.memory_allocations[0],
                        scope="shared",
                    ),
                ),
            ),
        )
        shared_result = resolve_schedule(shared_bundle)
        self.assertEqual(len(shared_result.resolved_schedule.pipeline_buffers), 1)
        missing_pipeline = replace(
            shared_result,
            resolved_schedule=replace(
                shared_result.resolved_schedule,
                pipeline_buffers=(),
            ),
        )
        self.assertIn(
            "VNEXT_REQUIRED_PIPELINE_BUFFER_DROPPED",
            {
                item.code
                for item in validate_vnext_bundle(missing_pipeline).diagnostics
            },
        )

    def test_unresolved_access_order_cannot_claim_complete_coverage(self):
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle, _ = _append_action(_unresolved_fixture(), access_kind="read")
        bundle = replace(
            bundle,
            semantic=replace(
                bundle.semantic,
                accesses=(
                    replace(bundle.semantic.accesses[0], access_kind="write"),
                    *bundle.semantic.accesses[1:],
                ),
                operations=(
                    replace(bundle.semantic.operations[0], side_effect_status="write"),
                    *bundle.semantic.operations[1:],
                ),
                regions=(
                    replace(bundle.semantic.regions[0], kind="branch"),
                    *bundle.semantic.regions[1:],
                ),
            ),
        )
        result = resolve_schedule(bundle)
        self.assertIn(
            "VNEXT_ACCESS_ORDER_UNRESOLVED",
            {item.code for item in result.resolved_schedule.diagnostics},
        )
        forged = replace(
            result,
            resolved_schedule=replace(
                result.resolved_schedule,
                coverage_state="complete",
            ),
        )
        self.assertIn(
            "VNEXT_FALSE_COMPLETE_DEPENDENCY_PROJECTION",
            {item.code for item in validate_vnext_bundle(forged).diagnostics},
        )

    def test_multi_region_action_uses_access_owner_order(self):
        from tests.test_vnext_phase0_contracts import _source
        from tilesight_for_tilelang.schedule_resolver import (
            project_schedule_dependencies,
            resolve_schedule,
        )
        from tilesight_for_tilelang.vnext_schema import (
            BufferAccessFact,
            ExplicitDependencyFact,
            ResolvedDependency,
            SemanticOperationFact,
            SemanticRegionFact,
            validate_vnext_bundle,
        )

        bundle, middle_action = _append_action(
            _unresolved_fixture(), access_kind="read"
        )
        tree = bundle.semantic
        first_action = bundle.candidate_actions[0]
        first_access = replace(tree.accesses[0], access_kind="read")
        first_operation = replace(tree.operations[0], side_effect_status="read")
        late_access = BufferAccessFact(
            "access:late-write",
            "access:late-write",
            _source(),
            ("occ:late-write",),
            first_access.buffer_id,
            "write",
            first_access.index_root_ids,
            region_shape=first_access.region_shape,
            enclosing_axis_ids=first_access.enclosing_axis_ids,
        )
        late_operation = SemanticOperationFact(
            "op:late-write",
            "op:late-write",
            _source(),
            ("occ:late-write",),
            "memory",
            "region:late-write",
            first_operation.domain_id,
            access_ids=(late_access.id,),
            side_effect_status="write",
        )
        late_region = SemanticRegionFact(
            "region:late-write",
            "region:late-write",
            _source(),
            ("occ:late-write",),
            "operation",
            tree.root_region_id,
            operation_id=late_operation.id,
        )
        root = replace(
            tree.regions[0], child_ids=(*tree.regions[0].child_ids, late_region.id)
        )
        late_action = replace(
            first_action,
            semantic_region_ids=(*first_action.semantic_region_ids, late_region.id),
            operation_ids=(*first_action.operation_ids, late_operation.id),
            access_ids=(*first_action.access_ids, late_access.id),
        )
        semantic = replace(
            tree,
            accesses=(first_access, *tree.accesses[1:], late_access),
            operations=(first_operation, *tree.operations[1:], late_operation),
            regions=(root, *tree.regions[1:], late_region),
            census_occurrence_ids=(*tree.census_occurrence_ids, "occ:late-write"),
            dispositions=(
                *tree.dispositions,
                replace(
                    tree.dispositions[-1],
                    occurrence_id="occ:late-write",
                    source_path="body.child[2]",
                    fact_ids=(late_access.id, late_operation.id, late_region.id),
                ),
            ),
        )
        result = resolve_schedule(
            replace(
                bundle,
                semantic=semantic,
                candidate_actions=(late_action, middle_action),
            )
        )
        graph = result.resolved_schedule
        phase_actions = {phase.id: phase.candidate_action_ids for phase in graph.phases}
        hazards = {
            (
                phase_actions[item.source_phase_id],
                phase_actions[item.target_phase_id],
                item.kind,
            )
            for item in graph.dependencies
            if item.kind in {"read_after_write", "write_after_read"}
        }
        self.assertNotIn(
            ((late_action.id,), (middle_action.id,), "read_after_write"), hazards
        )
        self.assertIn(
            ((middle_action.id,), (late_action.id,), "write_after_read"), hazards
        )
        correct = next(
            item
            for item in graph.dependencies
            if item.kind == "write_after_read"
            and phase_actions[item.source_phase_id] == (middle_action.id,)
            and phase_actions[item.target_phase_id] == (late_action.id,)
        )
        forged = replace(
            result,
            resolved_schedule=replace(
                graph,
                dependencies=(
                    replace(
                        correct,
                        source_phase_id=correct.target_phase_id,
                        target_phase_id=correct.source_phase_id,
                        kind="read_after_write",
                    ),
                ),
            ),
        )
        validation = validate_vnext_bundle(forged)
        self.assertFalse(validation.valid)
        self.assertIn(
            "VNEXT_INVALID_DEPENDENCY_PROOF",
            {item.code for item in validation.diagnostics},
        )

        cyclic_semantic = replace(
            semantic,
            accesses=(
                replace(first_access, access_kind="write"),
                *semantic.accesses[1:],
            ),
            operations=(
                replace(first_operation, side_effect_status="write"),
                *semantic.operations[1:],
            ),
        )
        cyclic = resolve_schedule(
            replace(
                bundle,
                semantic=cyclic_semantic,
                candidate_actions=(late_action, middle_action),
            )
        )
        cyclic_graph = cyclic.resolved_schedule
        cyclic_phase_actions = {
            phase.id: phase.candidate_action_ids for phase in cyclic_graph.phases
        }
        self.assertFalse(
            any(
                {
                    cyclic_phase_actions[item.source_phase_id],
                    cyclic_phase_actions[item.target_phase_id],
                }
                == {(late_action.id,), (middle_action.id,)}
                for item in cyclic_graph.dependencies
                if item.iteration_distance == 0
            )
        )
        self.assertIn(
            "VNEXT_ZERO_DISTANCE_ACCESS_CYCLE_UNRESOLVED",
            {item.code for item in cyclic_graph.diagnostics},
        )
        action_phase_ids = {
            phase.candidate_action_ids: phase.id for phase in cyclic_graph.phases
        }
        late_phase_id = action_phase_ids[(late_action.id,)]
        middle_phase_id = action_phase_ids[(middle_action.id,)]
        forged_cycle = replace(
            cyclic,
            resolved_schedule=replace(
                cyclic_graph,
                dependencies=(
                    ResolvedDependency(
                        "dependency:forged-raw",
                        late_phase_id,
                        middle_phase_id,
                        "read_after_write",
                        (first_access.id, tree.accesses[-1].id),
                        0,
                    ),
                    ResolvedDependency(
                        "dependency:forged-war",
                        middle_phase_id,
                        late_phase_id,
                        "write_after_read",
                        (tree.accesses[-1].id, late_access.id),
                        0,
                    ),
                ),
            ),
        )
        cycle_validation = validate_vnext_bundle(forged_cycle)
        self.assertFalse(cycle_validation.valid)
        self.assertIn(
            "VNEXT_ZERO_DISTANCE_DEPENDENCY_CYCLE",
            {item.code for item in cycle_validation.diagnostics},
        )
        forward_typed = ExplicitDependencyFact(
            "dependency:early-middle",
            "dependency:early-middle",
            _source(),
            ("occ:op",),
            first_operation.id,
            tree.operations[-1].id,
            "program_order",
        )
        reverse_typed = ExplicitDependencyFact(
            "dependency:middle-late",
            "dependency:middle-late",
            _source(),
            ("occ:second",),
            tree.operations[-1].id,
            late_operation.id,
            "program_order",
        )
        typed_semantic = replace(
            cyclic_semantic,
            explicit_dependencies=(forward_typed, reverse_typed),
            dispositions=tuple(
                replace(item, fact_ids=(*item.fact_ids, forward_typed.id))
                if item.occurrence_id == "occ:op"
                else replace(item, fact_ids=(*item.fact_ids, reverse_typed.id))
                if item.occurrence_id == "occ:second"
                else item
                for item in cyclic_semantic.dispositions
            ),
        )
        (
            typed_edges,
            typed_diagnostics,
            _typed_internal,
            typed_unresolved,
        ) = project_schedule_dependencies(
            replace(cyclic, semantic=typed_semantic), cyclic_graph.phases
        )
        self.assertFalse(typed_edges)
        self.assertEqual(
            set(typed_unresolved), {forward_typed.id, reverse_typed.id}
        )
        self.assertIn(
            "VNEXT_TYPED_DEPENDENCY_CYCLE_UNRESOLVED",
            {item.code for item in typed_diagnostics},
        )

    def test_branch_exclusion_is_decided_per_access_not_per_action(self):
        from tests.test_vnext_phase0_contracts import _source
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import (
            BufferAccessFact,
            ControlFact,
            OccurrenceDisposition,
            SemanticOperationFact,
            SemanticRegionFact,
            ValueExpressionFact,
            validate_vnext_bundle,
        )

        bundle, false_action = _append_action(_unresolved_fixture(), access_kind="read")
        tree = bundle.semantic
        true_action = bundle.candidate_actions[0]
        true_access = replace(tree.accesses[0], access_kind="write")
        true_operation = replace(tree.operations[0], side_effect_status="write")
        post_access = BufferAccessFact(
            "access:post-write",
            "access:post-write",
            _source(),
            ("occ:post-write",),
            true_access.buffer_id,
            "write",
            true_access.index_root_ids,
            region_shape=true_access.region_shape,
            enclosing_axis_ids=true_access.enclosing_axis_ids,
        )
        post_operation = SemanticOperationFact(
            "op:post-write",
            "op:post-write",
            _source(),
            ("occ:post-write",),
            "memory",
            "region:post-write",
            true_operation.domain_id,
            access_ids=(post_access.id,),
            side_effect_status="write",
        )
        branch_condition = ValueExpressionFact(
            "expr:branch-condition",
            "expr:branch-condition",
            _source(),
            ("occ:branch",),
            "predicate",
            "literal",
            "bool",
            "literal",
            literal=True,
        )
        branch_control = ControlFact(
            "control:branch",
            "control:branch",
            _source(),
            ("occ:branch",),
            "conditional_branch",
            "region:branch",
            condition_expr_id=branch_condition.id,
            true_region_id=true_action.semantic_region_ids[0],
            false_region_id=false_action.semantic_region_ids[0],
            side_effects_known=True,
        )
        branch_region = SemanticRegionFact(
            "region:branch",
            "region:branch",
            _source(),
            ("occ:branch",),
            "branch",
            tree.root_region_id,
            child_ids=(
                true_action.semantic_region_ids[0],
                false_action.semantic_region_ids[0],
            ),
            control_id=branch_control.id,
        )
        post_region = SemanticRegionFact(
            "region:post-write",
            "region:post-write",
            _source(),
            ("occ:post-write",),
            "operation",
            tree.root_region_id,
            operation_id=post_operation.id,
        )
        root = replace(tree.regions[0], child_ids=(branch_region.id, post_region.id))
        true_region = replace(tree.regions[1], parent_id=branch_region.id)
        false_region = replace(tree.regions[-1], parent_id=branch_region.id)
        spanning_action = replace(
            true_action,
            semantic_region_ids=(
                true_region.id,
                post_region.id,
                branch_region.id,
            ),
            operation_ids=(*true_action.operation_ids, post_operation.id),
            access_ids=(*true_action.access_ids, post_access.id),
            control_ids=(branch_control.id,),
        )
        semantic = replace(
            tree,
            accesses=(true_access, *tree.accesses[1:], post_access),
            operations=(true_operation, *tree.operations[1:], post_operation),
            expressions=(*tree.expressions, branch_condition),
            controls=(*tree.controls, branch_control),
            regions=(root, branch_region, true_region, false_region, post_region),
            census_occurrence_ids=(
                *tree.census_occurrence_ids,
                "occ:branch",
                "occ:post-write",
            ),
            dispositions=(
                *tree.dispositions,
                OccurrenceDisposition(
                    "occ:branch",
                    "body.child[0]",
                    "decoded_control",
                    (branch_condition.id, branch_control.id, branch_region.id),
                ),
                OccurrenceDisposition(
                    "occ:post-write",
                    "body.child[1]",
                    "decoded_operation",
                    (post_access.id, post_operation.id, post_region.id),
                ),
            ),
        )
        invalid_owner = replace(
            bundle,
            semantic=replace(
                semantic,
                regions=tuple(
                    replace(item, kind="sequence")
                    if item.id == branch_region.id
                    else item
                    for item in semantic.regions
                ),
            ),
            candidate_actions=(spanning_action, false_action),
        )
        self.assertIn(
            "VNEXT_CONDITIONAL_OWNER_NOT_BRANCH",
            {
                item.code
                for item in validate_vnext_bundle(invalid_owner).diagnostics
            },
        )
        result = resolve_schedule(
            replace(
                bundle,
                semantic=semantic,
                candidate_actions=(spanning_action, false_action),
            )
        )
        graph = result.resolved_schedule
        phase_actions = {phase.id: phase.candidate_action_ids for phase in graph.phases}
        self.assertTrue(
            any(
                phase_actions[item.source_phase_id] == (false_action.id,)
                and phase_actions[item.target_phase_id] == (spanning_action.id,)
                and item.kind == "write_after_read"
                for item in graph.dependencies
            )
        )
        self.assertNotIn(
            "VNEXT_ACCESS_ORDER_UNRESOLVED",
            {item.code for item in graph.diagnostics},
        )

    @covers_catalog_rules(
        test_id="TEST.SCH.STATE_CARRY.001",
        rule_ids=("SCH.STATE_CARRY.CONSERVATION.001",),
        expected_policy=FallbackPolicy.REJECT,
    )
    def test_multi_phase_semantic_carry_conserves_all_endpoints(self):
        from tests.test_vnext_phase0_contracts import _source
        from tilesight_for_tilelang.schedule_resolver import (
            _resolved_state_and_carries,
            resolve_schedule,
        )
        from tilesight_for_tilelang.vnext_schema import (
            BufferAccessFact,
            CandidateScheduleAction,
            OccurrenceDisposition,
            ResolvedPhase,
            SemanticLoopFact,
            SemanticOperationFact,
            SemanticRegionFact,
            SemanticStateCarryFact,
            validate_vnext_bundle,
        )

        bundle = _unresolved_fixture()
        tree = bundle.semantic
        write_one = replace(tree.accesses[0], access_kind="write")
        write_two = BufferAccessFact(
            "access:write-two",
            "access:write-two",
            _source(),
            ("occ:write-two",),
            write_one.buffer_id,
            "write",
            write_one.index_root_ids,
            region_shape=write_one.region_shape,
            enclosing_axis_ids=write_one.enclosing_axis_ids,
        )
        read = replace(
            write_two,
            id="access:read",
            stable_id="access:read",
            occurrence_ids=("occ:read",),
            access_kind="read",
        )
        write_two_op = SemanticOperationFact(
            "op:write-two",
            "op:write-two",
            _source(),
            ("occ:write-two",),
            "memory",
            "region:write-two",
            access_ids=(write_two.id,),
            side_effect_status="write",
        )
        read_op = replace(
            write_two_op,
            id="op:read",
            stable_id="op:read",
            occurrence_ids=("occ:read",),
            region_id="region:read",
            access_ids=(read.id,),
            side_effect_status="read",
        )
        loop_region = SemanticRegionFact(
            "region:loop",
            "region:loop",
            _source(),
            ("occ:loop",),
            "loop",
            tree.root_region_id,
            child_ids=("region:op", "region:write-two", "region:read"),
            loop_axis_id=tree.axes[0].id,
        )
        write_two_region = SemanticRegionFact(
            "region:write-two",
            "region:write-two",
            _source(),
            ("occ:write-two",),
            "operation",
            loop_region.id,
            operation_id=write_two_op.id,
        )
        read_region = replace(
            write_two_region,
            id="region:read",
            stable_id="region:read",
            occurrence_ids=("occ:read",),
            operation_id=read_op.id,
        )
        carry = SemanticStateCarryFact(
            "carry:state",
            "carry:state",
            _source(),
            ("occ:loop",),
            "loop:state",
            (write_one.id, write_two.id, read.id),
            write_one.buffer_id,
            (write_one.id, write_two.id),
            (read.id,),
        )
        loop = SemanticLoopFact(
            "loop:state",
            "loop:state",
            _source(),
            ("occ:loop",),
            loop_region.id,
            tree.axes[0].id,
            "finite",
            4,
            carry_ids=(carry.id,),
        )
        root = replace(tree.regions[0], child_ids=(loop_region.id,))
        first_region = replace(tree.regions[1], parent_id=loop_region.id)
        first_op = replace(
            tree.operations[0],
            access_ids=(write_one.id,),
            side_effect_status="write",
        )
        first_action = replace(bundle.candidate_actions[0], access_ids=(write_one.id,))
        write_two_action = CandidateScheduleAction(
            "action:write-two",
            (write_two_region.id,),
            operation_ids=(write_two_op.id,),
            access_ids=(write_two.id,),
            requested_completion_semantics="synchronous",
            producer_id="fixture_candidate_analyzer",
            producer_version="1",
        )
        read_action = CandidateScheduleAction(
            "action:read",
            (read_region.id,),
            operation_ids=(read_op.id,),
            access_ids=(read.id,),
            requested_completion_semantics="synchronous",
            producer_id="fixture_candidate_analyzer",
            producer_version="1",
        )
        bundle = replace(
            bundle,
            semantic=replace(
                tree,
                buffers=(
                    replace(tree.buffers[0], shape=(1,), scope="scalar_state"),
                ),
                accesses=(write_one, write_two, read),
                operations=(first_op, write_two_op, read_op),
                regions=(
                    root,
                    loop_region,
                    first_region,
                    write_two_region,
                    read_region,
                ),
                loops=(loop,),
                carries=(carry,),
                census_occurrence_ids=(
                    *tree.census_occurrence_ids,
                    "occ:loop",
                    "occ:write-two",
                    "occ:read",
                ),
                dispositions=(
                    *tree.dispositions,
                    OccurrenceDisposition(
                        "occ:loop",
                        "body.child[0]",
                        "decoded_region_metadata",
                        (loop_region.id, loop.id, carry.id),
                    ),
                    OccurrenceDisposition(
                        "occ:write-two",
                        "body.child[0].child[1]",
                        "decoded_operation",
                        (write_two.id, write_two_op.id, write_two_region.id),
                    ),
                    OccurrenceDisposition(
                        "occ:read",
                        "body.child[0].child[2]",
                        "decoded_operation",
                        (read.id, read_op.id, read_region.id),
                    ),
                ),
            ),
            candidate_actions=(first_action, write_two_action, read_action),
            physical_overlay=replace(
                bundle.physical_overlay,
                coverage_state="partial",
            ),
        )
        phases = (
            ResolvedPhase(
                "phase:write-one",
                "actor:generic",
                (first_region.id,),
                (first_action.id,),
            ),
            ResolvedPhase(
                "phase:write-two",
                "actor:generic",
                (write_two_region.id,),
                (write_two_action.id,),
            ),
            ResolvedPhase(
                "phase:read",
                "actor:generic",
                (read_region.id,),
                (read_action.id,),
            ),
        )
        states, carries, unresolved, unresolved_state = _resolved_state_and_carries(
            bundle,
            phases,
            {item.id: f"resolved:{item.id}" for item in bundle.semantic.regions},
        )
        self.assertEqual(len(states), 1)
        self.assertEqual(len(carries), 2)
        self.assertEqual(
            {item.source_phase_id for item in carries},
            {"phase:write-one", "phase:write-two"},
        )
        self.assertEqual({item.target_phase_id for item in carries}, {"phase:read"})
        self.assertEqual(unresolved, ())
        self.assertEqual(unresolved_state, ())

        broken_phases = (
            *phases[:-1],
            replace(
                phases[-1],
                semantic_region_ids=(),
                candidate_action_ids=("action:missing",),
            ),
        )
        (
            broken_states,
            broken_carries,
            broken_unresolved,
            broken_unresolved_state,
        ) = _resolved_state_and_carries(
            bundle,
            broken_phases,
            {item.id: f"resolved:{item.id}" for item in bundle.semantic.regions},
        )
        self.assertEqual(broken_states, ())
        self.assertEqual(broken_carries, ())
        self.assertEqual(broken_unresolved, (carry.id,))
        self.assertEqual(broken_unresolved_state, ())

        resolved_bundle = resolve_schedule(bundle)
        graph = resolved_bundle.resolved_schedule
        self.assertEqual(len(graph.states), 1)
        self.assertEqual(len(graph.carries), 2)
        duplicate_state = replace(graph.states[0], id="state:duplicate")
        state_report = validate_vnext_bundle(
            replace(
                resolved_bundle,
                resolved_schedule=replace(
                    graph,
                    states=(*graph.states, duplicate_state),
                ),
            )
        )
        self.assertIn(
            "VNEXT_SEMANTIC_STATE_PROJECTION_MISMATCH",
            {item.code for item in state_report.diagnostics},
        )
        duplicate_carry = replace(graph.carries[0], id="carry:duplicate")
        carry_report = validate_vnext_bundle(
            replace(
                resolved_bundle,
                resolved_schedule=replace(
                    graph,
                    carries=(*graph.carries, duplicate_carry),
                ),
            )
        )
        self.assertIn(
            "VNEXT_SEMANTIC_CARRY_PROJECTION_MISMATCH",
            {item.code for item in carry_report.diagnostics},
        )

    def test_most_specific_actor_binding_wins_over_container_actor(self):
        from tests.test_vnext_phase0_contracts import _source
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import (
            PhysicalThreadGroup,
            SemanticPhysicalBinding,
        )

        bundle = _unresolved_fixture()
        overlay = bundle.physical_overlay
        consumer = PhysicalThreadGroup(
            "thread:consumer",
            overlay.compiled_kernels[0].id,
            "consumer_warpgroup",
            ((128, 255),),
            _source("generated_cuda"),
        )
        nested = SemanticPhysicalBinding(
            "binding-candidate:consumer",
            "actor",
            "candidate",
            (bundle.semantic.regions[1].id,),
            (consumer.id,),
            _source("generated_cuda"),
            1.0,
            (consumer.id,),
        )
        result = resolve_schedule(
            replace(
                bundle,
                physical_overlay=replace(
                    overlay,
                    thread_groups=(*overlay.thread_groups, consumer),
                    binding_candidates=(*overlay.binding_candidates, nested),
                ),
            )
        )
        phase = next(
            item
            for item in result.resolved_schedule.phases
            if bundle.candidate_actions[0].id in item.candidate_action_ids
        )
        actor = next(
            item
            for item in result.resolved_schedule.actors
            if item.id == phase.actor_id
        )
        self.assertEqual(actor.role, "consumer")
        self.assertEqual(result.resolved_schedule.coverage_state, "complete")
        self.assertNotIn(
            "VNEXT_PHASE_ACTOR_AMBIGUOUS",
            {item.code for item in result.resolved_schedule.diagnostics},
        )

    def test_incomparable_leaf_actors_are_partial_not_false_complete(self):
        from tests.test_vnext_phase0_contracts import _source
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import (
            OccurrenceDisposition,
            PhysicalThreadGroup,
            SemanticPhysicalBinding,
            SemanticRegionFact,
        )

        bundle, second_action = _append_action(_unresolved_fixture())
        tree = bundle.semantic
        wrapper = SemanticRegionFact(
            "region:second-wrapper",
            "region:second-wrapper",
            _source(),
            ("occ:second-wrapper",),
            "sequence",
            tree.root_region_id,
            child_ids=(second_action.semantic_region_ids[0],),
        )
        root = replace(
            tree.regions[0],
            child_ids=(tree.regions[0].child_ids[0], wrapper.id),
        )
        nested_second = replace(tree.regions[-1], parent_id=wrapper.id)
        bundle = replace(
            bundle,
            semantic=replace(
                tree,
                regions=(root, *tree.regions[1:-1], wrapper, nested_second),
                census_occurrence_ids=(
                    *tree.census_occurrence_ids,
                    "occ:second-wrapper",
                ),
                dispositions=(
                    *tree.dispositions,
                    OccurrenceDisposition(
                        "occ:second-wrapper",
                        "body.child[1]",
                        "decoded_region_metadata",
                        (wrapper.id,),
                    ),
                ),
            ),
        )
        overlay = bundle.physical_overlay
        first_action = bundle.candidate_actions[0]
        groups = (
            PhysicalThreadGroup(
                "thread:leaf-one",
                overlay.compiled_kernels[0].id,
                "warp",
                ((0, 31),),
                _source("generated_cuda"),
            ),
            PhysicalThreadGroup(
                "thread:leaf-two",
                overlay.compiled_kernels[0].id,
                "warp",
                ((32, 63),),
                _source("generated_cuda"),
            ),
        )
        actor_candidates = tuple(
            SemanticPhysicalBinding(
                f"binding-candidate:leaf-{index}",
                "actor",
                "candidate",
                (region_id,),
                (group.id,),
                _source("generated_cuda"),
                1.0,
                (group.id,),
            )
            for index, (region_id, group) in enumerate(
                zip(
                    (
                        first_action.semantic_region_ids[0],
                        second_action.semantic_region_ids[0],
                    ),
                    groups,
                    strict=True,
                ),
                start=1,
            )
        )
        fused = SemanticPhysicalBinding(
            "binding-candidate:fused-leaves",
            "action",
            "candidate",
            (first_action.id, second_action.id),
            (overlay.instruction_groups[0].id,),
            _source("generated_cuda"),
            1.0,
            (overlay.instruction_groups[0].id,),
        )
        result = resolve_schedule(
            replace(
                bundle,
                physical_overlay=replace(
                    overlay,
                    thread_groups=(*overlay.thread_groups, *groups),
                    binding_candidates=(
                        *overlay.binding_candidates,
                        *actor_candidates,
                        fused,
                    ),
                ),
            )
        )
        fused_phase = next(
            item
            for item in result.resolved_schedule.phases
            if set(item.candidate_action_ids) == {first_action.id, second_action.id}
        )
        self.assertEqual(fused_phase.actor_id, "actor:generic")
        self.assertEqual(result.resolved_schedule.coverage_state, "partial")
        self.assertIn(
            "VNEXT_PHASE_ACTOR_AMBIGUOUS",
            {item.code for item in result.resolved_schedule.diagnostics},
        )
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        first_binding = next(
            binding
            for binding in result.resolved_schedule.bindings
            if actor_candidates[0].id in binding.evidence_ids
        )
        first_leaf_actor = next(
            actor
            for actor in result.resolved_schedule.actors
            if first_binding.id in actor.binding_ids
        )
        forged_actor = replace(
            result,
            resolved_schedule=replace(
                result.resolved_schedule,
                phases=tuple(
                    replace(phase, actor_id=first_leaf_actor.id)
                    if phase.id == fused_phase.id
                    else phase
                    for phase in result.resolved_schedule.phases
                ),
            ),
        )
        actor_validation = validate_vnext_bundle(forged_actor)
        self.assertFalse(actor_validation.valid)
        self.assertIn(
            "VNEXT_PHASE_ACTOR_OWNERSHIP_MISMATCH",
            {item.code for item in actor_validation.diagnostics},
        )

    def test_phase_fact_index_is_a_non_owning_bidirectional_view(self):
        from tilesight_for_tilelang.phase_facts import PhaseFactIndex
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule

        result = resolve_schedule(_unresolved_fixture())
        index = PhaseFactIndex.build(result)
        self.assertEqual(len(index.phase_ids), 1)
        view = index.view(index.phase_ids[0])
        action = result.candidate_actions[0]
        operation = result.semantic.operations[0]
        physical_group = result.physical_overlay.instruction_groups[0]

        self.assertIs(view.phase, result.resolved_schedule.phases[0])
        self.assertIs(view.candidate_actions[0], action)
        self.assertIs(view.semantic_operations[0], operation)
        self.assertIs(view.physical_instruction_groups[0], physical_group)
        self.assertEqual(index.phase_ids_for_action(action.id), (view.phase_id,))
        self.assertEqual(
            index.phase_ids_for_physical_group(physical_group.id),
            (view.phase_id,),
        )
        self.assertEqual(
            index.direct_phase_ids_for_semantic_fact(operation.id),
            (view.phase_id,),
        )
        self.assertIn(
            view.phase_id,
            index.relevant_phase_ids_for_semantic_fact(view.semantic_buffers[0].id),
        )
        self.assertEqual(
            index.phase_ids_for_execution_region(view.execution_region.id),
            (view.phase_id,),
        )
        self.assertEqual(
            PhaseFactIndex._owners(
                (("resolved:shared-region", ("phase:a", "phase:b")),),
                "resolved:shared-region",
            ),
            ("phase:a", "phase:b"),
        )
        self.assertEqual(view.unresolved.binding_candidate_ids, ())

    def test_phase_fact_index_rejects_unresolved_bundle_and_unknown_phase(self):
        from tilesight_for_tilelang.phase_facts import PhaseFactIndex
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule

        with self.assertRaisesRegex(ValueError, "resolved schedule"):
            PhaseFactIndex.build(_unresolved_fixture())
        index = PhaseFactIndex.build(resolve_schedule(_unresolved_fixture()))
        with self.assertRaisesRegex(KeyError, "unknown resolved phase"):
            index.view("phase:missing")

    def test_phase_view_and_index_share_one_typed_reachability_closure(self):
        from tests.test_vnext_phase0_contracts import _source
        from tilesight_for_tilelang.phase_facts import PhaseFactIndex
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import ControlFact, ValueExpressionFact

        bundle, second_action = _append_action(
            _unresolved_fixture(), access_kind="read"
        )
        access_leaf = bundle.semantic.accesses[-1]
        load = ValueExpressionFact(
            "expr:cross-action-load",
            "expr:cross-action-load",
            _source(),
            ("occ:op",),
            "value",
            "buffer.load",
            "float16",
            "load",
            access_leaf_id=access_leaf.id,
        )
        control = ControlFact(
            "control:enclosing-sync",
            "control:enclosing-sync",
            _source(),
            ("occ:second",),
            "sync",
            bundle.semantic.root_region_id,
            side_effects_known=True,
        )
        root = replace(bundle.semantic.regions[0], control_id=control.id)
        first_operation = replace(
            bundle.semantic.operations[0], value_root_ids=(load.id,)
        )
        dispositions = tuple(
            replace(item, fact_ids=(*item.fact_ids, load.id))
            if item.occurrence_id == "occ:op"
            else replace(item, fact_ids=(*item.fact_ids, control.id))
            if item.occurrence_id == "occ:second"
            else item
            for item in bundle.semantic.dispositions
        )
        second_action = replace(
            second_action,
            semantic_region_ids=(*second_action.semantic_region_ids, root.id),
            control_ids=(control.id,),
        )
        bundle = replace(
            bundle,
            semantic=replace(
                bundle.semantic,
                expressions=(*bundle.semantic.expressions, load),
                operations=(first_operation, *bundle.semantic.operations[1:]),
                controls=(control,),
                regions=(root, *bundle.semantic.regions[1:]),
                dispositions=dispositions,
            ),
            candidate_actions=(bundle.candidate_actions[0], second_action),
        )
        result = resolve_schedule(bundle)
        index = PhaseFactIndex.build(result)
        first_view = index.view(index.phase_ids_for_action("action:add")[0])
        self.assertIn(access_leaf.id, first_view.semantic_fact_ids)
        self.assertIn(access_leaf, first_view.semantic_accesses)
        self.assertIn(control, first_view.semantic_controls)

        typed_ids = {
            item.id
            for collection in (
                first_view.enclosing_semantic_regions,
                first_view.semantic_operations,
                first_view.semantic_accesses,
                first_view.semantic_controls,
                first_view.semantic_buffers,
                first_view.semantic_domains,
                first_view.semantic_loops,
                first_view.semantic_axes,
                first_view.semantic_layouts,
                first_view.semantic_state_carries,
                first_view.semantic_dependencies,
                first_view.semantic_annotations,
                first_view.semantic_expressions,
            )
            for item in collection
        }
        self.assertTrue(typed_ids.issubset(first_view.semantic_fact_ids))
        for fact_id in first_view.semantic_fact_ids:
            self.assertIn(
                first_view.phase_id,
                index.relevant_phase_ids_for_semantic_fact(fact_id),
            )

    def test_ir_only_resolution_is_partial_complete_in_semantic_actions(self):
        from tests.test_vnext_phase0_contracts import _valid_bundle
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_codec import (
            decode_analysis_plan_bundle,
            encode_analysis_plan_bundle,
        )
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        result = resolve_schedule(replace(
            _valid_bundle(), physical_overlay=None, compiled_constraints=None,
            resolved_schedule=None, realized_trace=None,
        ))
        graph = result.resolved_schedule
        self.assertIsNotNone(graph)
        self.assertEqual(graph.coverage_state, "partial")
        self.assertEqual(
            set(graph.consumed_action_ids),
            {item.id for item in result.candidate_actions},
        )
        self.assertEqual(graph.consumed_physical_group_ids, ())
        self.assertTrue(validate_vnext_bundle(result).valid)
        clone = decode_analysis_plan_bundle(encode_analysis_plan_bundle(result))
        self.assertEqual(clone.facts_digest, result.facts_digest)
        with self.assertRaisesRegex(ValueError, "single-assignment"):
            resolve_schedule(result)

    def test_exact_candidate_becomes_one_exact_phase(self):
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule

        result = resolve_schedule(_unresolved_fixture())
        graph = result.resolved_schedule
        action_bindings = tuple(
            item for item in graph.bindings if item.scope == "action"
        )
        self.assertEqual(len(action_bindings), 1)
        self.assertEqual(action_bindings[0].kind, "exact")
        self.assertEqual(len(graph.phases), 1)
        self.assertEqual(graph.coverage_state, "complete")

    def test_split_candidate_partitions_one_action_across_two_phases(self):
        from tests.test_vnext_phase0_contracts import _source
        from tilesight_for_tilelang.phase_facts import PhaseFactIndex
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import (
            CompiledScheduleConstraints,
            SemanticPhysicalBinding,
        )

        bundle = _unresolved_fixture()
        overlay = bundle.physical_overlay
        original_group = overlay.instruction_groups[0]
        second_group = replace(
            original_group,
            id="physical:add:second",
            instruction_fingerprints=("add.f16.second",),
            source=_source(
                "generated_cuda",
                occurrences=1,
                coverage_signature="instruction:cuda_core:add.f16.second",
            ),
        )
        action = bundle.candidate_actions[0]
        split_candidate = SemanticPhysicalBinding(
            "binding-candidate:add:split",
            "action",
            "candidate",
            (action.id,),
            (original_group.id, second_group.id),
            _source("generated_cuda"),
            0.9,
            (original_group.id, second_group.id),
        )
        overlay = replace(
            overlay,
            occurrence_coverages=(
                replace(
                    overlay.occurrence_coverages[0],
                    observed_executable_occurrences=2,
                    observed_signature_counts=(
                        ("instruction:cuda_core:add.f16", 1),
                        ("instruction:cuda_core:add.f16.second", 1),
                    ),
                    evidence_occurrence_counts=(
                        (original_group.id, 1),
                        (second_group.id, 1),
                    ),
                ),
            ),
            instruction_groups=(*overlay.instruction_groups, second_group),
            binding_candidates=(overlay.binding_candidates[0], split_candidate),
            coverage_state="partial",
        )
        split_bundle = replace(bundle, physical_overlay=overlay)
        fixed_constraint = CompiledScheduleConstraints(
            "constraint:fixed-split",
            "fixed",
            ordered_input_ids=(action.id,),
            sources=(overlay.checkpoints[0].source,),
        )
        result = resolve_schedule(
            replace(split_bundle, compiled_constraints=fixed_constraint)
        )
        graph = result.resolved_schedule
        split = next(item for item in graph.bindings if item.scope == "action")
        owners = tuple(phase for phase in graph.phases if split.id in phase.binding_ids)
        self.assertEqual(split.kind, "split")
        self.assertEqual(len(owners), 2)
        self.assertEqual(
            {item for phase in owners for item in phase.physical_group_ids},
            set(split.physical_group_ids),
        )
        self.assertEqual(
            {phase.candidate_action_ids for phase in owners}, {(action.id,)}
        )
        index = PhaseFactIndex.build(result)
        self.assertEqual(
            set(index.phase_ids_for_action(action.id)),
            {item.id for item in owners},
        )
        self.assertEqual(graph.compiled_constraint_witnesses, ())
        self.assertEqual(
            graph.unresolved_compiled_constraint_ids, (fixed_constraint.id,)
        )
        self.assertEqual(graph.coverage_state, "partial")

        best_effort_constraint = CompiledScheduleConstraints(
            "constraint:best-effort-split",
            "best_effort",
            best_effort_input_ids=(action.id,),
            sources=(overlay.checkpoints[0].source,),
        )
        selected = resolve_schedule(
            replace(split_bundle, compiled_constraints=best_effort_constraint)
        ).resolved_schedule
        self.assertEqual(selected.unresolved_compiled_constraint_ids, ())
        self.assertEqual(
            set(selected.compiled_constraint_witnesses[0].phase_ids),
            {
                phase.id
                for phase in selected.phases
                if action.id in phase.candidate_action_ids
            },
        )
        self.assertEqual(
            {
                owner
                for group_id in split.physical_group_ids
                for owner in index.phase_ids_for_physical_group(group_id)
            },
            {item.id for item in owners},
        )

    def test_fused_candidate_combines_two_actions_into_one_phase(self):
        from tests.test_vnext_phase0_contracts import _source
        from tilesight_for_tilelang.phase_facts import PhaseFactIndex
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import (
            CandidateScheduleAction,
            OccurrenceDisposition,
            SemanticOperationFact,
            SemanticPhysicalBinding,
            SemanticRegionFact,
        )

        bundle = _unresolved_fixture()
        tree = bundle.semantic
        source = _source()
        second_operation = SemanticOperationFact(
            "op:relu",
            "op:relu",
            source,
            ("occ:relu",),
            "elementwise",
            "region:relu",
            tree.operations[0].domain_id,
            side_effect_status="pure",
        )
        second_region = SemanticRegionFact(
            "region:relu",
            "region:relu",
            source,
            ("occ:relu",),
            "operation",
            tree.root_region_id,
            operation_id=second_operation.id,
        )
        root = replace(
            tree.regions[0], child_ids=(*tree.regions[0].child_ids, second_region.id)
        )
        tree = replace(
            tree,
            operations=(*tree.operations, second_operation),
            regions=(root, *tree.regions[1:], second_region),
            census_occurrence_ids=(*tree.census_occurrence_ids, "occ:relu"),
            dispositions=(
                *tree.dispositions,
                OccurrenceDisposition(
                    "occ:relu",
                    "body.child[1]",
                    "decoded_operation",
                    (second_operation.id, second_region.id),
                ),
            ),
        )
        second_action = CandidateScheduleAction(
            "action:relu",
            (second_region.id,),
            operation_ids=(second_operation.id,),
            requested_completion_semantics="synchronous",
            producer_id="fixture_candidate_analyzer",
            producer_version="1",
        )
        first_action = bundle.candidate_actions[0]
        overlay = bundle.physical_overlay
        fused_candidate = SemanticPhysicalBinding(
            "binding-candidate:add-relu",
            "action",
            "candidate",
            (first_action.id, second_action.id),
            (overlay.instruction_groups[0].id,),
            _source("generated_cuda"),
            0.9,
            (
                first_action.operation_ids[0],
                second_operation.id,
                overlay.instruction_groups[0].id,
            ),
        )
        overlay = replace(
            overlay,
            binding_candidates=(overlay.binding_candidates[0], fused_candidate),
            coverage_state="partial",
        )
        result = resolve_schedule(
            replace(
                bundle,
                semantic=tree,
                candidate_actions=(first_action, second_action),
                physical_overlay=overlay,
            )
        )
        graph = result.resolved_schedule
        fused = next(item for item in graph.bindings if item.scope == "action")
        owner = next(phase for phase in graph.phases if fused.id in phase.binding_ids)
        self.assertEqual(fused.kind, "fused")
        self.assertEqual(
            set(owner.candidate_action_ids), {first_action.id, second_action.id}
        )
        self.assertEqual(owner.physical_group_ids, ("physical:add",))
        index = PhaseFactIndex.build(result)
        self.assertEqual(index.phase_ids_for_action(first_action.id), (owner.id,))
        self.assertEqual(index.phase_ids_for_action(second_action.id), (owner.id,))

    def test_best_effort_physical_inputs_need_no_invented_dependency(self):
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import CompiledScheduleConstraints

        bundle = _unresolved_fixture()
        overlay = replace(
            bundle.physical_overlay,
            binding_candidates=(bundle.physical_overlay.binding_candidates[0],),
            coverage_state="partial",
        )
        constraint = CompiledScheduleConstraints(
            "constraint:physical-only",
            "best_effort",
            best_effort_input_ids=(overlay.instruction_groups[0].id,),
            sources=(overlay.checkpoints[0].source,),
        )
        result = resolve_schedule(
            replace(
                bundle,
                physical_overlay=overlay,
                compiled_constraints=constraint,
            )
        )
        witness = result.resolved_schedule.compiled_constraint_witnesses[0]
        self.assertEqual(witness.outcome, "selected")
        self.assertEqual(witness.supporting_dependency_ids, ())
        self.assertEqual(witness.supporting_binding_ids, ())
        owner = next(
            phase
            for phase in result.resolved_schedule.phases
            if overlay.instruction_groups[0].id in phase.physical_group_ids
        )
        self.assertEqual(witness.phase_ids, (owner.id,))

    def test_resource_order_hint_maps_semantic_facts_without_rewriting_topology(self):
        from tests.test_vnext_phase0_contracts import _source
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import (
            AcceptedGraphConstructionHints,
            GraphConstructionHint,
            validate_vnext_bundle,
        )

        bundle = _unresolved_fixture()
        operation_id = bundle.semantic.operations[0].id
        hint = GraphConstructionHint(
            "hint:cuda-order",
            "resource_order",
            (operation_id,),
            _source("user_assertion"),
            ordered_target_ids=(operation_id,),
            resource="cuda_core",
            policy="require",
        )
        result = resolve_schedule(
            replace(
                bundle,
                accepted_hints=AcceptedGraphConstructionHints((hint,)),
            )
        )
        graph = result.resolved_schedule
        self.assertEqual(len(graph.resource_orders), 1)
        self.assertEqual(graph.resource_orders[0].policy, "selected")
        self.assertEqual(graph.resource_orders[0].evidence_ids, (hint.id,))
        self.assertEqual(len(graph.phases), 1)
        forged = replace(
            result,
            resolved_schedule=replace(graph, resource_orders=()),
        )
        self.assertIn(
            "VNEXT_RESOURCE_ORDER_PROJECTION_MISMATCH",
            {item.code for item in validate_vnext_bundle(forged).diagnostics},
        )

    def test_symbolic_dependency_evidence_remains_explicitly_unresolved(self):
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import (
            DependencyDerivationEvidence,
            DerivedEvidenceRecord,
        )

        bundle = _unresolved_fixture()
        evidence = DerivedEvidenceRecord(
            "evidence:symbolic-order",
            "fixture_dependency_analyzer",
            "1",
            (bundle.semantic.operations[0].id, bundle.semantic.accesses[0].id),
            DependencyDerivationEvidence(
                (bundle.semantic.operations[0].id,),
                (bundle.semantic.accesses[0].id,),
                "program_order",
                0,
                "symbolic",
            ),
            0.5,
        )
        graph = resolve_schedule(
            replace(bundle, derived_evidence=(evidence,))
        ).resolved_schedule
        self.assertEqual(graph.unresolved_dependency_evidence_ids, (evidence.id,))
        self.assertFalse(
            any(evidence.id in item.evidence_ids for item in graph.dependencies)
        )
        self.assertEqual(graph.coverage_state, "partial")

    def test_schema_rejects_duplicate_dependency_and_pipeline_projections(self):
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle, _ = _append_action(_unresolved_fixture(), access_kind="read")
        bundle = replace(
            bundle,
            semantic=replace(
                bundle.semantic,
                buffers=(replace(bundle.semantic.buffers[0], scope="shared"),),
                accesses=(
                    replace(bundle.semantic.accesses[0], access_kind="write"),
                    *bundle.semantic.accesses[1:],
                ),
                operations=(
                    replace(bundle.semantic.operations[0], side_effect_status="write"),
                    *bundle.semantic.operations[1:],
                ),
            ),
            physical_overlay=replace(
                bundle.physical_overlay,
                memory_allocations=(
                    replace(
                        bundle.physical_overlay.memory_allocations[0],
                        scope="shared",
                    ),
                ),
            ),
        )
        result = resolve_schedule(bundle)
        graph = result.resolved_schedule
        self.assertTrue(graph.dependencies)
        self.assertTrue(graph.pipeline_buffers)

        duplicate_dependency = replace(
            graph.dependencies[0], id="dependency:duplicate"
        )
        dependency_report = validate_vnext_bundle(
            replace(
                result,
                resolved_schedule=replace(
                    graph,
                    dependencies=(*graph.dependencies, duplicate_dependency),
                ),
            )
        )
        self.assertIn(
            "VNEXT_NONCANONICAL_DEPENDENCY_SET",
            {item.code for item in dependency_report.diagnostics},
        )

        duplicate_pipeline = replace(
            graph.pipeline_buffers[0], id="pipeline-buffer:duplicate"
        )
        pipeline_report = validate_vnext_bundle(
            replace(
                result,
                resolved_schedule=replace(
                    graph,
                    pipeline_buffers=(*graph.pipeline_buffers, duplicate_pipeline),
                ),
            )
        )
        self.assertIn(
            "VNEXT_NONCANONICAL_PIPELINE_BUFFER_SET",
            {item.code for item in pipeline_report.diagnostics},
        )

    def test_schema_rejects_actor_replacement_and_region_tree_damage(self):
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        result = resolve_schedule(_unresolved_fixture())
        graph = result.resolved_schedule
        concrete_phase = graph.phases[0]
        generic_actor = next(item for item in graph.actors if not item.binding_ids)
        actor_report = validate_vnext_bundle(
            replace(
                result,
                resolved_schedule=replace(
                    graph,
                    phases=(
                        replace(concrete_phase, actor_id=generic_actor.id),
                    ),
                ),
            )
        )
        self.assertIn(
            "VNEXT_PHASE_ACTOR_PROJECTION_MISMATCH",
            {item.code for item in actor_report.diagnostics},
        )
        concrete_actor = next(
            item for item in graph.actors if item.id == concrete_phase.actor_id
        )
        role_report = validate_vnext_bundle(
            replace(
                result,
                resolved_schedule=replace(
                    graph,
                    actors=tuple(
                        replace(item, role="producer")
                        if item.id == concrete_actor.id
                        else item
                        for item in graph.actors
                    ),
                ),
            )
        )
        self.assertIn(
            "VNEXT_PHASE_ACTOR_ROLE_MISMATCH",
            {item.code for item in role_report.diagnostics},
        )

        operation_region = next(
            item for item in graph.execution_regions if item.kind == "operation"
        )
        damaged_regions = tuple(
            replace(item, semantic_region_ids=())
            if item.id == operation_region.id
            else item
            for item in graph.execution_regions
        )
        region_report = validate_vnext_bundle(
            replace(
                result,
                resolved_schedule=replace(graph, execution_regions=damaged_regions),
            )
        )
        region_codes = {item.code for item in region_report.diagnostics}
        self.assertIn("VNEXT_SEMANTIC_REGION_EXECUTION_COVERAGE", region_codes)
        self.assertIn("VNEXT_INVALID_PHYSICAL_ONLY_REGION", region_codes)

        two_action_bundle, _ = _append_action(_unresolved_fixture())
        two_action_result = resolve_schedule(two_action_bundle)
        two_action_graph = two_action_result.resolved_schedule
        root_region = next(
            item
            for item in two_action_graph.execution_regions
            if item.id == two_action_graph.root_execution_region_id
        )
        self.assertEqual(len(root_region.child_ids), 2)
        reordered_regions = tuple(
            replace(item, child_ids=tuple(reversed(item.child_ids)))
            if item.id == root_region.id
            else item
            for item in two_action_graph.execution_regions
        )
        order_report = validate_vnext_bundle(
            replace(
                two_action_result,
                resolved_schedule=replace(
                    two_action_graph,
                    execution_regions=reordered_regions,
                ),
            )
        )
        self.assertIn(
            "VNEXT_SEMANTIC_EXECUTION_CHILDREN_MISMATCH",
            {item.code for item in order_report.diagnostics},
        )

        root = next(
            item
            for item in graph.execution_regions
            if item.id == graph.root_execution_region_id
        )
        moved_regions = tuple(
            replace(
                item,
                phase_ids=(concrete_phase.id,),
                physical_group_ids=concrete_phase.physical_group_ids,
            )
            if item.id == root.id
            else replace(item, phase_ids=(), physical_group_ids=())
            if concrete_phase.id in item.phase_ids
            else item
            for item in graph.execution_regions
        )
        moved_report = validate_vnext_bundle(
            replace(
                result,
                resolved_schedule=replace(graph, execution_regions=moved_regions),
            )
        )
        self.assertIn(
            "VNEXT_EXECUTION_REGION_OWNERSHIP_MISMATCH",
            {item.code for item in moved_report.diagnostics},
        )
        forged_phase = replace(
            concrete_phase,
            semantic_region_ids=(result.semantic.root_region_id,),
        )
        self_consistent_regions = tuple(
            replace(
                item,
                phase_ids=(forged_phase.id,),
                physical_group_ids=forged_phase.physical_group_ids,
            )
            if item.id == root.id
            else replace(item, phase_ids=(), physical_group_ids=())
            if concrete_phase.id in item.phase_ids
            else item
            for item in graph.execution_regions
        )
        origin_report = validate_vnext_bundle(
            replace(
                result,
                resolved_schedule=replace(
                    graph,
                    phases=(forged_phase,),
                    execution_regions=self_consistent_regions,
                ),
            )
        )
        self.assertIn(
            "VNEXT_PHASE_SEMANTIC_ORIGIN_MISMATCH",
            {item.code for item in origin_report.diagnostics},
        )

        cleared_physical = tuple(
            replace(item, physical_group_ids=())
            for item in graph.execution_regions
        )
        physical_report = validate_vnext_bundle(
            replace(
                result,
                resolved_schedule=replace(
                    graph, execution_regions=cleared_physical
                ),
            )
        )
        self.assertIn(
            "VNEXT_EXECUTION_REGION_OWNERSHIP_MISMATCH",
            {item.code for item in physical_report.diagnostics},
        )

    @covers_catalog_rules(
        test_id="TEST.SCH.PHASE_ORIGIN.001",
        rule_ids=("SCH.PHASE_ORIGIN.CANONICAL.001",),
        expected_policy=FallbackPolicy.REJECT,
    )
    def test_candidate_action_regions_are_canonical_typed_fact_owners(self):
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

        bundle = _unresolved_fixture()
        action = bundle.candidate_actions[0]
        for semantic_region_ids in (
            (bundle.semantic.root_region_id,),
            (*action.semantic_region_ids, bundle.semantic.root_region_id),
        ):
            with self.subTest(semantic_region_ids=semantic_region_ids):
                malformed = replace(
                    bundle,
                    candidate_actions=(
                        replace(action, semantic_region_ids=semantic_region_ids),
                    ),
                )
                self.assertIn(
                    "VNEXT_ACTION_SEMANTIC_ORIGIN_MISMATCH",
                    {
                        item.code
                        for item in validate_vnext_bundle(malformed).diagnostics
                    },
                )
                with self.assertRaisesRegex(
                    ValueError, "VNEXT_ACTION_SEMANTIC_ORIGIN_MISMATCH"
                ):
                    resolve_schedule(malformed)

        orphan_access_tree = replace(
            bundle.semantic,
            operations=(
                replace(bundle.semantic.operations[0], access_ids=()),
            ),
        )
        orphan_access_action = replace(
            action,
            semantic_region_ids=(bundle.semantic.root_region_id,),
            operation_ids=(),
        )
        orphan_access_bundle = replace(
            bundle,
            semantic=orphan_access_tree,
            candidate_actions=(orphan_access_action,),
        )
        self.assertIn(
            "VNEXT_ACTION_SEMANTIC_ORIGIN_MISMATCH",
            {
                item.code
                for item in validate_vnext_bundle(orphan_access_bundle).diagnostics
            },
        )

    def test_loop_kind_region_kind_and_stage_contracts_are_frozen(self):
        from tests.test_vnext_phase0_contracts import _source
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import (
            SemanticLoopFact,
            SemanticRegionFact,
            ValueExpressionFact,
            validate_vnext_bundle,
        )

        bundle = _unresolved_fixture()
        tree = bundle.semantic
        root, operation_region = tree.regions
        loop_region = SemanticRegionFact(
            "region:pipeline-contract",
            "region:pipeline-contract",
            _source(),
            ("occ:op",),
            "pipelined_loop",
            root.id,
            child_ids=(operation_region.id,),
            loop_axis_id=tree.axes[0].id,
        )
        loop = SemanticLoopFact(
            "loop:pipeline-contract",
            "loop:pipeline-contract",
            _source(),
            ("occ:op",),
            loop_region.id,
            tree.axes[0].id,
            "pipelined",
            4,
            pipeline_stages=3,
        )
        semantic = replace(
            tree,
            regions=(
                replace(root, child_ids=(loop_region.id,)),
                loop_region,
                replace(operation_region, parent_id=loop_region.id),
            ),
            loops=(loop,),
            dispositions=tuple(
                replace(item, fact_ids=(*item.fact_ids, loop_region.id, loop.id))
                if item.occurrence_id == "occ:op"
                else item
                for item in tree.dispositions
            ),
        )
        self.assertTrue(validate_vnext_bundle(replace(bundle, semantic=semantic)).valid)

        finite_in_pipeline = replace(
            semantic,
            loops=(replace(loop, loop_kind="finite", pipeline_stages=None),),
        )
        self.assertIn(
            "VNEXT_LOOP_KIND_REGION_MISMATCH",
            {
                item.code
                for item in validate_vnext_bundle(
                    replace(bundle, semantic=finite_in_pipeline)
                ).diagnostics
            },
        )

        pipelined_in_plain = replace(
            semantic,
            regions=tuple(
                replace(item, kind="loop") if item.id == loop_region.id else item
                for item in semantic.regions
            ),
        )
        self.assertIn(
            "VNEXT_LOOP_KIND_REGION_MISMATCH",
            {
                item.code
                for item in validate_vnext_bundle(
                    replace(bundle, semantic=pipelined_in_plain)
                ).diagnostics
            },
        )

        finite_with_stages = replace(
            semantic,
            regions=tuple(
                replace(item, kind="loop") if item.id == loop_region.id else item
                for item in semantic.regions
            ),
            loops=(replace(loop, loop_kind="finite"),),
        )
        self.assertIn(
            "VNEXT_NONPIPELINED_LOOP_STAGES",
            {
                item.code
                for item in validate_vnext_bundle(
                    replace(bundle, semantic=finite_with_stages)
                ).diagnostics
            },
        )

        with self.assertRaisesRegex(
            ValueError, "pipelined semantic loop trip_count must be positive"
        ):
            replace(loop, trip_count=0)

        zero_expression = ValueExpressionFact(
            "expr:zero-trip-count",
            "expr:zero-trip-count",
            _source(),
            ("occ:op",),
            "value",
            "literal",
            "int32",
            "literal",
            literal=0,
        )
        with self.assertRaisesRegex(
            ValueError, "only literal expressions may carry a literal value"
        ):
            replace(zero_expression, expression_class="reference")
        with self.assertRaisesRegex(
            ValueError, "literal expression requires a literal value"
        ):
            replace(zero_expression, literal=None)
        symbolic_zero_loop = replace(
            loop,
            trip_count=None,
            trip_count_expr_id=zero_expression.id,
        )
        symbolic_zero_semantic = replace(
            semantic,
            expressions=(*semantic.expressions, zero_expression),
            loops=(symbolic_zero_loop,),
            dispositions=tuple(
                replace(item, fact_ids=(*item.fact_ids, zero_expression.id))
                if item.occurrence_id == "occ:op"
                else item
                for item in semantic.dispositions
            ),
        )
        symbolic_zero_bundle = replace(bundle, semantic=symbolic_zero_semantic)
        self.assertIn(
            "VNEXT_NONCANONICAL_LITERAL_LOOP_TRIP_COUNT",
            {
                item.code
                for item in validate_vnext_bundle(symbolic_zero_bundle).diagnostics
            },
        )
        with self.assertRaisesRegex(
            ValueError, "VNEXT_NONCANONICAL_LITERAL_LOOP_TRIP_COUNT"
        ):
            resolve_schedule(symbolic_zero_bundle)

    @covers_catalog_rules(
        test_id="TEST.SCH.PERIODIC.001",
        rule_ids=("SCH.PERIODIC.PROJECTION.001",),
        expected_policy=FallbackPolicy.REJECT,
    )
    def test_periodic_annotation_is_an_exact_shared_projection(self):
        from tests.test_vnext_phase0_contracts import _source
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import (
            SemanticLoopFact,
            SemanticRegionFact,
            validate_vnext_bundle,
        )

        bundle = _unresolved_fixture()
        tree = bundle.semantic
        root, operation_region = tree.regions
        loop_region = SemanticRegionFact(
            "region:pipeline",
            "region:pipeline",
            _source(),
            ("occ:op",),
            "pipelined_loop",
            root.id,
            child_ids=(operation_region.id,),
            loop_axis_id=tree.axes[0].id,
        )
        loop = SemanticLoopFact(
            "loop:pipeline",
            "loop:pipeline",
            _source(),
            ("occ:op",),
            loop_region.id,
            tree.axes[0].id,
            "pipelined",
            4,
            pipeline_stages=3,
        )
        semantic = replace(
            tree,
            regions=(
                replace(root, child_ids=(loop_region.id,)),
                loop_region,
                replace(operation_region, parent_id=loop_region.id),
            ),
            loops=(loop,),
            dispositions=tuple(
                replace(item, fact_ids=(*item.fact_ids, loop_region.id, loop.id))
                if item.occurrence_id == "occ:op"
                else item
                for item in tree.dispositions
            ),
        )
        result = resolve_schedule(replace(bundle, semantic=semantic))
        graph = result.resolved_schedule
        self.assertEqual(len(graph.periodic_annotations), 1)
        annotation = graph.periodic_annotations[0]
        owner = next(
            item
            for item in graph.execution_regions
            if item.id == annotation.resolved_region_id
        )

        deleted = replace(
            result,
            resolved_schedule=replace(
                graph,
                periodic_annotations=(),
                execution_regions=tuple(
                    replace(item, periodic_annotation_id=None)
                    if item.id == owner.id
                    else item
                    for item in graph.execution_regions
                ),
            ),
        )
        self.assertIn(
            "VNEXT_PERIODIC_PROJECTION_MISMATCH",
            {item.code for item in validate_vnext_bundle(deleted).diagnostics},
        )
        wrong_evidence = replace(
            result,
            resolved_schedule=replace(
                graph,
                periodic_annotations=(
                    replace(
                        annotation,
                        selection_evidence_ids=(tree.operations[0].id,),
                    ),
                ),
            ),
        )
        self.assertIn(
            "VNEXT_PERIODIC_PROJECTION_MISMATCH",
            {
                item.code
                for item in validate_vnext_bundle(wrong_evidence).diagnostics
            },
        )

        duplicate_loop_semantic = replace(
            semantic,
            loops=(
                loop,
                replace(loop, id="loop:pipeline:duplicate", stable_id="loop:duplicate"),
            ),
            dispositions=tuple(
                replace(
                    item,
                    fact_ids=(*item.fact_ids, "loop:pipeline:duplicate"),
                )
                if item.occurrence_id == "occ:op"
                else item
                for item in semantic.dispositions
            ),
        )
        duplicate_report = validate_vnext_bundle(
            replace(bundle, semantic=duplicate_loop_semantic)
        )
        self.assertIn(
            "VNEXT_LOOP_REGION_OWNERSHIP",
            {item.code for item in duplicate_report.diagnostics},
        )

        incomplete_semantic = replace(
            semantic,
            loops=(replace(loop, pipeline_stages=None),),
        )
        incomplete = resolve_schedule(replace(bundle, semantic=incomplete_semantic))
        incomplete_graph = incomplete.resolved_schedule
        self.assertEqual(incomplete_graph.coverage_state, "partial")
        self.assertEqual(incomplete_graph.unresolved_periodic_loop_ids, (loop.id,))
        self.assertIn(
            "VNEXT_PERIODIC_PROJECTION_UNRESOLVED",
            {item.code for item in incomplete_graph.diagnostics},
        )
        self.assertTrue(validate_vnext_bundle(incomplete).valid)

    def test_derived_state_evidence_is_projected_or_kept_unresolved(self):
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule
        from tilesight_for_tilelang.vnext_schema import (
            DerivedEvidenceRecord,
            StateDerivationEvidence,
            validate_vnext_bundle,
        )

        bundle = _unresolved_fixture()
        access_id = bundle.semantic.accesses[0].id
        exact = DerivedEvidenceRecord(
            "evidence:state:exact",
            "fixture_state_analyzer",
            "1",
            (access_id,),
            StateDerivationEvidence((access_id,), (), "exact"),
            1.0,
        )
        resolved = resolve_schedule(replace(bundle, derived_evidence=(exact,)))
        graph = resolved.resolved_schedule
        self.assertEqual(len(graph.states), 1)
        self.assertEqual(graph.states[0].evidence_ids, (exact.id,))
        self.assertFalse(graph.unresolved_state_evidence_ids)
        self.assertTrue(validate_vnext_bundle(resolved).valid)

        missing_state = replace(
            resolved,
            resolved_schedule=replace(graph, states=()),
        )
        self.assertIn(
            "VNEXT_DERIVED_STATE_PROJECTION_MISMATCH",
            {item.code for item in validate_vnext_bundle(missing_state).diagnostics},
        )
        wrong_endpoint = replace(
            resolved,
            resolved_schedule=replace(
                graph,
                states=(
                    replace(graph.states[0], semantic_fact_ids=("op:add",)),
                ),
            ),
        )
        self.assertIn(
            "VNEXT_DERIVED_STATE_ENDPOINT_MISMATCH",
            {item.code for item in validate_vnext_bundle(wrong_endpoint).diagnostics},
        )

        symbolic = replace(
            exact,
            id="evidence:state:symbolic",
            payload=StateDerivationEvidence((access_id,), (), "symbolic"),
            confidence=0.5,
        )
        unresolved = resolve_schedule(
            replace(bundle, derived_evidence=(symbolic,))
        ).resolved_schedule
        self.assertFalse(unresolved.states)
        self.assertEqual(unresolved.unresolved_state_evidence_ids, (symbolic.id,))
        self.assertEqual(unresolved.coverage_state, "partial")

    def test_persistent_periodic_annotation_can_keep_dynamic_domain(self):
        from tilesight_for_tilelang.vnext_schema import PeriodicRegionAnnotation

        annotation = PeriodicRegionAnnotation(
            "periodic:persistent",
            "resolved:persistent",
            ("loop:persistent",),
            None,
            stages=3,
            boundary_anchor_phase_id="phase:first",
            selection_evidence_ids=("loop:persistent",),
        )
        self.assertIsNone(annotation.iterations)
        self.assertIsNone(annotation.iterations_expr_id)


if __name__ == "__main__":
    unittest.main()
