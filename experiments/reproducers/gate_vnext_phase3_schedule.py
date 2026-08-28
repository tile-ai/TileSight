"""Fresh-compile and gate one real vNext Phase-3 schedule on H200."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiments.reproducers import gate_vnext_phase2_physical as phase2_gate

PHYSICAL_CASES = phase2_gate.CASES
CASES = (*PHYSICAL_CASES, "sum_tiled")

EXPECTED_GRAPH_COUNTS = {
    # phases, actors, dependencies, states, carries, pipeline buffers,
    # execution regions, periodic annotations, accepted bindings,
    # unresolved thread groups
    "gemm": (20, 1, 6, 0, 0, 3, 31, 1, 2, 3),
    "sum": (12, 1, 4, 0, 0, 1, 23, 0, 1, 1),
    "sum_tiled": (14, 1, 7, 0, 0, 1, 28, 0, 1, 1),
    "fft_c2c": (227, 1, 93, 4, 6, 2, 314, 0, 0, 1),
    "persistent_attention": (234, 4, 239, 8, 8, 2, 354, 3, 3, 1),
}


def _case(case: str, torch: Any, device: int) -> tuple[Any, dict[str, Any], str]:
    if case == "sum_tiled":
        from experiments.reproducers.gate_vnext_phase1_semantics import (
            _single_kernel_case,
        )

        return _single_kernel_case(case, torch)
    return phase2_gate._case(case, torch, device)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bundle-output", type=Path)
    return parser.parse_args()


def _semantic_ids(bundle: Any, phase: Any) -> set[str]:
    actions = {item.id: item for item in bundle.candidate_actions}
    return {
        *phase.semantic_region_ids,
        *(
            fact_id
            for action_id in phase.candidate_action_ids
            if action_id in actions
            for fact_id in (
                *actions[action_id].semantic_region_ids,
                *actions[action_id].operation_ids,
                *actions[action_id].access_ids,
                *actions[action_id].control_ids,
            )
        ),
    }


def _case_checks(case: str, bundle: Any) -> dict[str, Any]:
    from tilesight_for_tilelang.phase_facts import PhaseFactIndex

    graph = bundle.resolved_schedule
    overlay = bundle.physical_overlay
    assert graph is not None and overlay is not None
    assert graph.coverage_state == "partial"
    assert set(graph.consumed_action_ids) == {
        item.id for item in bundle.candidate_actions
    }
    assert set(graph.consumed_physical_group_ids) == set(
        overlay.schedulable_group_ids()
    )
    assert graph.unknown_physical_group_ids == ()
    assert all(
        sum(group_id in phase.physical_group_ids for phase in graph.phases) == 1
        for group_id in overlay.schedulable_group_ids()
    )
    actual_counts = (
        len(graph.phases),
        len(graph.actors),
        len(graph.dependencies),
        len(graph.states),
        len(graph.carries),
        len(graph.pipeline_buffers),
        len(graph.execution_regions),
        len(graph.periodic_annotations),
        len(graph.bindings),
        len(graph.unresolved_thread_group_ids),
    )
    assert actual_counts == EXPECTED_GRAPH_COUNTS[case], (
        f"{case} resolved graph counts changed: actual={actual_counts}, "
        f"expected={EXPECTED_GRAPH_COUNTS[case]}"
    )
    diagnostic_codes = tuple(item.code for item in graph.diagnostics)
    expected_diagnostics = (
        (
            "VNEXT_ACCESS_ORDER_UNRESOLVED",
            "VNEXT_PERIODIC_PROJECTION_UNRESOLVED",
            "VNEXT_RESOLVED_SCHEDULE_PARTIAL",
        )
        if case == "persistent_attention"
        else ("VNEXT_RESOLVED_SCHEDULE_PARTIAL",)
    )
    assert diagnostic_codes == expected_diagnostics, diagnostic_codes
    from tilesight_for_tilelang.semantic_order import semantic_region_precedes

    semantic_accesses = {item.id: item for item in bundle.semantic.accesses}
    access_regions = {
        access_id: operation.region_id
        for operation in bundle.semantic.operations
        for access_id in operation.access_ids
    }
    phase_semantics = {phase.id: _semantic_ids(bundle, phase) for phase in graph.phases}
    for dependency in graph.dependencies:
        if not set(dependency.evidence_ids).issubset(semantic_accesses):
            continue
        source_accesses = tuple(
            semantic_accesses[item]
            for item in dependency.evidence_ids
            if item in phase_semantics[dependency.source_phase_id]
        )
        target_accesses = tuple(
            semantic_accesses[item]
            for item in dependency.evidence_ids
            if item in phase_semantics[dependency.target_phase_id]
        )
        assert any(
            source.buffer_id == target.buffer_id
            and semantic_region_precedes(
                bundle.semantic.regions,
                access_regions[source.id],
                access_regions[target.id],
            )
            for source in source_accesses
            for target in target_accesses
        )
    fact_index = PhaseFactIndex.build(bundle)
    assert fact_index.phase_ids == tuple(item.id for item in graph.phases)
    assert fact_index.unresolved_binding_candidate_ids == (
        graph.unresolved_binding_candidate_ids
    )
    assert fact_index.unresolved_grouping_evidence_ids == (
        graph.unresolved_grouping_evidence_ids
    )
    assert fact_index.unresolved_thread_group_ids == graph.unresolved_thread_group_ids
    assert fact_index.unresolved_carry_fact_ids == graph.unresolved_carry_fact_ids
    assert (
        fact_index.unresolved_dependency_evidence_ids
        == graph.unresolved_dependency_evidence_ids
    )
    assert (
        fact_index.consumed_internal_dependency_evidence_ids
        == graph.consumed_internal_dependency_evidence_ids
    )
    assert fact_index.unresolved_graph_hint_ids == graph.unresolved_graph_hint_ids
    assert (
        fact_index.unresolved_periodic_loop_ids
        == graph.unresolved_periodic_loop_ids
    )
    assert (
        fact_index.unresolved_state_evidence_ids
        == graph.unresolved_state_evidence_ids
    )
    assert (
        fact_index.unresolved_compiled_constraint_ids
        == graph.unresolved_compiled_constraint_ids
    )
    for phase in graph.phases:
        view = fact_index.view(phase.id)
        assert view.phase is phase
        assert phase.id in fact_index.phase_ids_for_execution_region(
            view.execution_region.id
        )
        assert all(
            phase.id in fact_index.phase_ids_for_action(action_id)
            for action_id in phase.candidate_action_ids
        )
        assert all(
            fact_index.phase_ids_for_physical_group(group_id) == (phase.id,)
            for group_id in phase.physical_group_ids
        )
        assert all(
            phase.id in fact_index.direct_phase_ids_for_semantic_fact(fact_id)
            for fact_id in view.direct_semantic_fact_ids
        )
        view_access_ids = {item.id for item in view.semantic_accesses}
        assert all(
            expression.access_leaf_id is None
            or expression.access_leaf_id in view_access_ids
            for expression in view.semantic_expressions
        )
    checks: dict[str, Any] = {
        "phase_count": len(graph.phases),
        "actor_roles": tuple(item.role for item in graph.actors),
        "dependency_count": len(graph.dependencies),
        "state_count": len(graph.states),
        "carry_count": len(graph.carries),
        "pipeline_buffer_count": len(graph.pipeline_buffers),
        "execution_region_count": len(graph.execution_regions),
        "periodic_annotation_count": len(graph.periodic_annotations),
        "accepted_binding_kinds": tuple(
            (item.scope, item.kind) for item in graph.bindings
        ),
        "unresolved_binding_candidate_count": len(
            graph.unresolved_binding_candidate_ids
        ),
        "unresolved_thread_group_count": len(graph.unresolved_thread_group_ids),
        "unresolved_periodic_loop_count": len(
            graph.unresolved_periodic_loop_ids
        ),
        "phase_fact_index_complete": True,
    }
    if case == "gemm":
        tensor_bindings = tuple(
            binding
            for binding in graph.bindings
            if binding.scope == "action"
            and any(
                group.id in binding.physical_group_ids and group.kind == "tensor_core"
                for group in overlay.instruction_groups
            )
        )
        assert len(tensor_bindings) == 1
        assert tensor_bindings[0].kind == "exact"
    elif case == "sum_tiled":
        serial_two_regions = {
            loop.region_id
            for loop in bundle.semantic.loops
            if loop.loop_kind == "finite" and loop.trip_count == 2
        }
        assert serial_two_regions
        assert any(
            region.kind == "loop"
            and set(region.semantic_region_ids).intersection(serial_two_regions)
            for region in graph.execution_regions
        )
    elif case == "fft_c2c":
        assert set(graph.consumed_physical_group_ids) == {
            *[item.id for item in overlay.instruction_groups],
            *[item.id for item in overlay.control_groups],
            *[item.id for item in overlay.unknown_groups],
        }
    elif case == "persistent_attention":
        assert graph.unresolved_periodic_loop_ids
        consumer_actors = tuple(
            actor for actor in graph.actors if actor.role == "consumer"
        )
        assert len(consumer_actors) == 2
        assert all(
            any(phase.actor_id == actor.id for phase in graph.phases)
            for actor in consumer_actors
        )
        assert all(
            len(fact_index.view(phase.id).physical_thread_groups) == 1
            for actor in consumer_actors
            for phase in graph.phases
            if phase.actor_id == actor.id
        )
        semantic_regions = {item.id: item for item in bundle.semantic.regions}

        def is_ancestor(ancestor_id: str, region_id: str) -> bool:
            current_id: str | None = region_id
            seen: set[str] = set()
            while current_id is not None and current_id not in seen:
                if current_id == ancestor_id:
                    return True
                seen.add(current_id)
                current = semantic_regions.get(current_id)
                current_id = None if current is None else current.parent_id
            return False

        bindings_by_id = {item.id: item for item in graph.bindings}
        for actor in consumer_actors:
            actor_region_ids = {
                semantic_id
                for binding_id in actor.binding_ids
                for semantic_id in bindings_by_id[binding_id].semantic_fact_ids
            }
            assert all(
                all(
                    any(
                        is_ancestor(actor_region_id, phase_region_id)
                        for actor_region_id in actor_region_ids
                    )
                    for phase_region_id in phase.semantic_region_ids
                )
                for phase in graph.phases
                if phase.actor_id == actor.id
            )
        consumer_physical_identities = {
            group_id
            for actor in consumer_actors
            for binding_id in actor.binding_ids
            for binding in graph.bindings
            if binding.id == binding_id
            for group_id in binding.physical_group_ids
        }
        assert len(consumer_physical_identities) == 2
        assert any(
            region.kind == "persistent_loop" for region in graph.execution_regions
        )
        persistent_control_ids = {
            control.id
            for control in bundle.semantic.controls
            if control.kind in {"persistent_break", "loop_control"}
            or control.work_assignment_expr_id is not None
        }
        phase_semantics = {
            fact_id
            for phase in graph.phases
            for fact_id in _semantic_ids(bundle, phase)
        }
        assert persistent_control_ids <= phase_semantics
    return checks


def main() -> int:
    arguments = _arguments()
    import torch

    from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
    from tilesight_for_tilelang.compiler import TileLangCompiler
    from tilesight_for_tilelang.physical_overlay import (
        PhysicalArtifactInputs,
        build_physical_overlay,
    )
    from tilesight_for_tilelang.schedule_resolver import resolve_schedule
    from tilesight_for_tilelang.vnext_codec import (
        decode_analysis_plan_bundle,
        encode_analysis_plan_bundle,
    )
    from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

    torch.cuda.set_device(arguments.device)
    prim_func, specialization, kernel_id = _case(
        arguments.case, torch, arguments.device
    )
    _snapshot, _census, semantic = analyze_semantic_primfunc_vnext(
        prim_func,
        kernel_id=kernel_id,
        target_arch="sm_90a",
        specialization=specialization,
    )
    compilation = TileLangCompiler(cache_dir=None).compile(
        prim_func,
        target_arch="sm_90a",
        artifact_dir=arguments.artifact_dir / arguments.case,
    )
    if compilation.artifact is None or compilation.runtime_kernel is None:
        raise RuntimeError(
            "fresh compilation failed: "
            + "; ".join(item.message for item in compilation.diagnostics)
        )
    if compilation.artifact.cache_hit:
        raise RuntimeError("Phase-3 gate unexpectedly used a compilation cache")
    physical = build_physical_overlay(
        semantic,
        PhysicalArtifactInputs(
            compilation.artifact,
            kernel_name=phase2_gate._compiled_kernel_name(
                compilation.artifact.generated_device_source
            ),
        ),
    )
    if arguments.case in PHYSICAL_CASES:
        phase2_gate._case_assertions(arguments.case, physical)
    bundle = resolve_schedule(physical)
    validation = validate_vnext_bundle(bundle)
    if not validation.valid:
        raise RuntimeError(
            "invalid vNext resolved bundle: "
            + "; ".join(item.code for item in validation.diagnostics)
        )
    encoded = encode_analysis_plan_bundle(bundle)
    clone = decode_analysis_plan_bundle(encoded)
    if clone.facts_digest != bundle.facts_digest:
        raise RuntimeError("strict resolved codec round-trip changed facts digest")
    checks = _case_checks(arguments.case, clone)
    result = {
        "case": arguments.case,
        "schema_version": clone.semantic.schema_version,
        "coverage_state": clone.resolved_schedule.coverage_state,
        "fresh_compilation": True,
        "cache_hit": compilation.artifact.cache_hit,
        "source_hash": compilation.artifact.source_hash,
        "binary_hash": compilation.artifact.binary_hash,
        "facts_digest": clone.facts_digest,
        "strict_round_trip": True,
        "checks": checks,
    }
    if arguments.bundle_output is not None:
        arguments.bundle_output.parent.mkdir(parents=True, exist_ok=True)
        arguments.bundle_output.write_text(
            json.dumps(encoded, indent=2, sort_keys=True), encoding="utf-8"
        )
    text = json.dumps(result, indent=2, sort_keys=True)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
