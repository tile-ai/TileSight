"""Cross-reference validation for adapter-owned analysis plans."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from .models import (
    AnalysisPlanBundle,
    Diagnostic,
    KernelPlan,
    LoopRegionPlan,
    PeriodicLoopPlan,
    PhaseRegionPlan,
    RegionTreePlan,
    SchedulePlan,
    SequenceRegionPlan,
)


@dataclass(frozen=True)
class PlanValidationReport:
    valid: bool
    diagnostics: tuple[Diagnostic, ...]


def _error(code: str, message: str, **details: object) -> Diagnostic:
    return Diagnostic(code, "error", message, details=dict(details))


def _duplicates(values: Iterable[str]) -> tuple[str, ...]:
    counts = Counter(values)
    return tuple(sorted(value for value, count in counts.items() if count > 1))


def _validate_semantic_plan(plan: KernelPlan) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []
    buffer_ids = tuple(item.id for item in plan.buffers)
    loop_ids = tuple(item.id for item in plan.loops)
    operation_ids = tuple(item.id for item in plan.operations)
    for label, values in (
        ("buffer", buffer_ids),
        ("loop", loop_ids),
        ("operation", operation_ids),
    ):
        if duplicate := _duplicates(values):
            diagnostics.append(
                _error(
                    "DUPLICATE_SEMANTIC_ID",
                    f"semantic plan has duplicate {label} ids",
                    kind=label,
                    ids=duplicate,
                )
            )

    stable_items = tuple(plan.buffers) + tuple(plan.loops) + tuple(plan.operations)
    present_stable_ids = tuple(
        str(item.stable_id)
        for item in stable_items
        if getattr(item, "stable_id", None) is not None
    )
    if duplicate := _duplicates(present_stable_ids):
        diagnostics.append(
            _error(
                "DUPLICATE_STABLE_ID",
                "canonical stable ids must be unique within one specialization",
                ids=duplicate,
            )
        )
    missing_stable = tuple(
        item.id
        for item in stable_items
        if getattr(item, "stable_id", None) is None
    )
    if missing_stable:
        diagnostics.append(
            Diagnostic(
                "MISSING_STABLE_ID",
                "warning",
                "legacy/handwritten semantic nodes have no canonical stable identity",
                details={"ids": missing_stable},
            )
        )

    known_loops = set(loop_ids)
    for loop in plan.loops:
        if loop.parent_id is not None and loop.parent_id not in known_loops:
            diagnostics.append(
                _error(
                    "UNKNOWN_PARENT_LOOP",
                    f"loop {loop.id!r} references an unknown parent",
                    parent_id=loop.parent_id,
                )
            )
    for operation in plan.operations:
        unknown_loops = set(operation.loop_ids) - known_loops
        if unknown_loops:
            diagnostics.append(
                _error(
                    "UNKNOWN_OPERATION_LOOP",
                    f"operation {operation.id!r} references unknown loops",
                    loop_ids=tuple(sorted(unknown_loops)),
                )
            )

    known_operations = set(operation_ids)
    known_buffers = set(buffer_ids)
    for edge in plan.dependencies:
        if edge.source_op_id not in known_operations or edge.destination_op_id not in known_operations:
            diagnostics.append(
                _error(
                    "DANGLING_SEMANTIC_EDGE",
                    "semantic dependency references an unknown operation",
                    source_op_id=edge.source_op_id,
                    destination_op_id=edge.destination_op_id,
                )
            )
        if edge.buffer_id is not None and edge.buffer_id not in known_buffers:
            diagnostics.append(
                _error(
                    "UNKNOWN_EDGE_BUFFER",
                    "semantic dependency references an unknown buffer",
                    buffer_id=edge.buffer_id,
                )
            )
    return diagnostics


def _region_phase_ids(region: RegionTreePlan) -> tuple[str, ...]:
    if isinstance(region, PhaseRegionPlan):
        return (region.phase_id,)
    if isinstance(region, SequenceRegionPlan):
        return tuple(
            phase_id
            for child in region.children
            for phase_id in _region_phase_ids(child)
        )
    if isinstance(region, LoopRegionPlan):
        result: list[str] = []
        if region.prologue is not None:
            result.extend(_region_phase_ids(region.prologue))
        result.extend(_region_phase_ids(region.body))
        if region.epilogue is not None:
            result.extend(_region_phase_ids(region.epilogue))
        return tuple(result)
    raise TypeError(f"unknown region plan {type(region)!r}")


def _region_axes(region: RegionTreePlan) -> tuple[tuple[str, int | str], ...]:
    if isinstance(region, PhaseRegionPlan):
        return ()
    if isinstance(region, SequenceRegionPlan):
        return tuple(item for child in region.children for item in _region_axes(child))
    if isinstance(region, LoopRegionPlan):
        result: list[tuple[str, int | str]] = []
        if region.periodic_axis is not None:
            result.append((region.periodic_axis.loop_id, region.trip_count))
        if region.prologue is not None:
            result.extend(_region_axes(region.prologue))
        result.extend(_region_axes(region.body))
        if region.epilogue is not None:
            result.extend(_region_axes(region.epilogue))
        return tuple(result)
    raise TypeError(f"unknown region plan {type(region)!r}")


def _validate_loop(loop: PeriodicLoopPlan) -> list[Diagnostic]:
    errors: list[Diagnostic] = []
    phase_ids = tuple(phase.id for phase in loop.phases)
    actor_ids = tuple(actor.id for actor in loop.actors)
    buffer_ids = tuple(buffer.id for buffer in loop.buffers)
    state_ids = tuple(state.id for state in loop.states)

    for label, values in (
        ("phase", phase_ids),
        ("actor", actor_ids),
        ("buffer", buffer_ids),
        ("state", state_ids),
    ):
        duplicate = _duplicates(values)
        if duplicate:
            errors.append(
                _error(
                    "DUPLICATE_SCHEDULE_ID",
                    f"loop {loop.id!r} has duplicate {label} ids",
                    ids=duplicate,
                )
            )

    known_phases = set(phase_ids)
    known_actors = set(actor_ids)
    known_buffers = set(buffer_ids)
    known_states = set(state_ids)
    phases_by_actor = {
        actor_id: {phase.id for phase in loop.phases if phase.actor_id == actor_id}
        for actor_id in known_actors
    }

    for phase in loop.phases:
        if phase.actor_id not in known_actors:
            errors.append(
                _error(
                    "UNKNOWN_PHASE_ACTOR",
                    f"phase {phase.id!r} references unknown actor {phase.actor_id!r}",
                    loop_id=loop.id,
                )
            )
        unknown_buffers = (
            set(phase.read_buffer_ids) | set(phase.write_buffer_ids)
        ) - known_buffers
        if unknown_buffers:
            errors.append(
                _error(
                    "UNKNOWN_PHASE_BUFFER",
                    f"phase {phase.id!r} references unknown buffers",
                    loop_id=loop.id,
                    buffer_ids=tuple(sorted(unknown_buffers)),
                )
            )

    for actor in loop.actors:
        declared = set(actor.phase_ids)
        actual = phases_by_actor.get(actor.id, set())
        if declared != actual or len(actor.phase_ids) != len(declared):
            errors.append(
                _error(
                    "ACTOR_PHASE_MEMBERSHIP_MISMATCH",
                    f"actor {actor.id!r} phase_ids do not match owned phases",
                    loop_id=loop.id,
                    declared=tuple(actor.phase_ids),
                    actual=tuple(sorted(actual)),
                )
            )
        for occurrence in actor.sequence:
            if occurrence.phase_id not in actual:
                errors.append(
                    _error(
                        "INVALID_ACTOR_SEQUENCE",
                        f"actor {actor.id!r} sequence references a foreign phase",
                        loop_id=loop.id,
                        phase_id=occurrence.phase_id,
                    )
                )

    def validate_event(phase_id: str, label: str) -> None:
        if phase_id not in known_phases:
            errors.append(
                _error(
                    "UNKNOWN_EVENT_PHASE",
                    f"{label} references unknown phase {phase_id!r}",
                    loop_id=loop.id,
                )
            )

    for dependency in loop.dependencies:
        validate_event(dependency.source.phase_id, "dependency source")
        validate_event(dependency.target.phase_id, "dependency target")
        if dependency.target.kind != "start":
            errors.append(
                _error(
                    "UNSUPPORTED_DEPENDENCY_TARGET",
                    "TileSight new API v0 dependencies must target phase start",
                    loop_id=loop.id,
                    phase_id=dependency.target.phase_id,
                )
            )
        if dependency.lag_s != 0.0:
            errors.append(
                _error(
                    "TIMING_LEAKED_INTO_PLAN",
                    "dependency lag belongs to timed-DAG binding, not SchedulePlan",
                    loop_id=loop.id,
                    lag_s=dependency.lag_s,
                )
            )
    for carry in loop.carries:
        if carry.state_id not in known_states:
            errors.append(
                _error(
                    "UNKNOWN_CARRY_STATE",
                    f"carry references unknown state {carry.state_id!r}",
                    loop_id=loop.id,
                )
            )
        validate_event(carry.source.phase_id, "carry source")
        validate_event(carry.target.phase_id, "carry target")
        if carry.iteration_distance <= 0:
            errors.append(
                _error(
                    "INVALID_CARRY_DISTANCE",
                    "state carry iteration distance must be positive",
                    loop_id=loop.id,
                    state_id=carry.state_id,
                )
            )
        if carry.lag_s != 0.0:
            errors.append(
                _error(
                    "TIMING_LEAKED_INTO_PLAN",
                    "carry lag belongs to timed-DAG binding, not SchedulePlan",
                    loop_id=loop.id,
                    state_id=carry.state_id,
                    lag_s=carry.lag_s,
                )
            )
    for pipeline_buffer in loop.pipeline_buffers:
        if pipeline_buffer.buffer_id not in known_buffers:
            errors.append(
                _error(
                    "UNKNOWN_PIPELINE_BUFFER",
                    f"pipeline lifetime references unknown buffer {pipeline_buffer.buffer_id!r}",
                    loop_id=loop.id,
                )
            )
        else:
            slots = next(
                item.slots
                for item in loop.buffers
                if item.id == pipeline_buffer.buffer_id
            )
            if not 0 < pipeline_buffer.capacity <= slots:
                errors.append(
                    _error(
                        "INVALID_PIPELINE_CAPACITY",
                        "pipeline capacity must be between one and buffer slots",
                        loop_id=loop.id,
                        buffer_id=pipeline_buffer.buffer_id,
                        capacity=pipeline_buffer.capacity,
                        slots=slots,
                    )
                )
        validate_event(pipeline_buffer.acquire.phase_id, "buffer acquire")
        validate_event(pipeline_buffer.release.phase_id, "buffer release")
        if pipeline_buffer.minimum_residence_s != 0.0:
            errors.append(
                _error(
                    "TIMING_LEAKED_INTO_PLAN",
                    "minimum residence belongs to timed-DAG binding, not SchedulePlan",
                    loop_id=loop.id,
                    buffer_id=pipeline_buffer.buffer_id,
                    minimum_residence_s=pipeline_buffer.minimum_residence_s,
                )
            )

    duplicate_resources = _duplicates(
        order.resource for order in loop.fixed_resource_orders
    )
    if duplicate_resources:
        errors.append(
            _error(
                "DUPLICATE_FIXED_RESOURCE_ORDER",
                "a resource may have at most one fixed cyclic order",
                loop_id=loop.id,
                resources=duplicate_resources,
            )
        )
    for order in loop.fixed_resource_orders:
        if order.mode != "fixed":
            errors.append(
                _error(
                    "NON_FIXED_ORDER_IN_FIXED_COLLECTION",
                    "PeriodicLoopPlan.fixed_resource_orders only accepts fixed constraints",
                    loop_id=loop.id,
                    resource=order.resource,
                    mode=order.mode,
                )
            )
        if order.source.kind in ("model_estimate", "conservative_fallback"):
            errors.append(
                _error(
                    "FIXED_ORDER_WITHOUT_PROGRAM_EVIDENCE",
                    "a model estimate/fallback cannot be promoted to a fixed resource order",
                    loop_id=loop.id,
                    resource=order.resource,
                    source_kind=order.source.kind,
                )
            )
        ordered_phases = tuple(item.phase_id for item in order.sequence)
        if set(ordered_phases) - known_phases or len(ordered_phases) != len(
            set(ordered_phases)
        ):
            errors.append(
                _error(
                    "INVALID_FIXED_RESOURCE_ORDER",
                    f"fixed order for {order.resource!r} has unknown/duplicate phases",
                    loop_id=loop.id,
                    phase_ids=ordered_phases,
                )
            )
    return errors


def validate_schedule_plan(plan: SchedulePlan) -> PlanValidationReport:
    errors: list[Diagnostic] = []
    loop_ids = tuple(loop.id for loop in plan.periodic_loops)
    if duplicate := _duplicates(loop_ids):
        errors.append(
            _error("DUPLICATE_PERIODIC_LOOP", "periodic loop ids are not unique", ids=duplicate)
        )
    for loop in plan.periodic_loops:
        errors.extend(_validate_loop(loop))

    periodic_phases = tuple(
        phase.id for loop in plan.periodic_loops for phase in loop.phases
    )
    standalone_phases = tuple(phase.id for phase in plan.standalone_phases)
    all_phase_ids = periodic_phases + standalone_phases
    if duplicate := _duplicates(all_phase_ids):
        errors.append(
            _error(
                "DUPLICATE_GLOBAL_PHASE",
                "phase ids must be globally unique in one schedule",
                ids=duplicate,
            )
        )

    region_phases = _region_phase_ids(plan.root_region)
    unknown_region_phases = set(region_phases) - set(all_phase_ids)
    if unknown_region_phases:
        errors.append(
            _error(
                "UNKNOWN_REGION_PHASE",
                "region tree references unknown phases",
                phase_ids=tuple(sorted(unknown_region_phases)),
            )
        )
    missing = set(all_phase_ids) - set(region_phases)
    duplicate_region_phases = _duplicates(region_phases)
    if missing or duplicate_region_phases:
        errors.append(
            _error(
                "INCOMPLETE_REGION_PHASE_COVERAGE",
                "each schedule phase must occur exactly once in the region tree",
                missing=tuple(sorted(missing)),
                duplicates=duplicate_region_phases,
            )
        )

    axes = _region_axes(plan.root_region)
    axis_loop_ids = tuple(loop_id for loop_id, _trip_count in axes)
    if duplicate := _duplicates(axis_loop_ids):
        errors.append(
            _error(
                "DUPLICATE_PERIODIC_AXIS",
                "each periodic loop may bind to at most one RegionIR axis",
                loop_ids=duplicate,
            )
        )
    known_loop_ids = set(loop_ids)
    unknown_axes = set(axis_loop_ids) - known_loop_ids
    if unknown_axes:
        errors.append(
            _error(
                "UNKNOWN_PERIODIC_AXIS_LOOP",
                "region periodic axes reference unknown loops",
                loop_ids=tuple(sorted(unknown_axes)),
            )
        )
    for loop in plan.periodic_loops:
        if isinstance(loop.iterations, int) and loop.iterations > 1:
            matches = [trip_count for loop_id, trip_count in axes if loop_id == loop.id]
            if len(matches) != 1:
                errors.append(
                    _error(
                        "MISSING_PERIODIC_AXIS",
                        "a repeated periodic loop needs one RegionIR axis",
                        loop_id=loop.id,
                    )
                )
            elif isinstance(matches[0], int) and matches[0] != loop.iterations:
                errors.append(
                    _error(
                        "PERIODIC_TRIP_COUNT_MISMATCH",
                        "RegionIR trip count differs from PeriodicLoopPlan iterations",
                        loop_id=loop.id,
                        loop_iterations=loop.iterations,
                        region_trip_count=matches[0],
                    )
                )

    if plan.coverage is not None and plan.coverage.total_phases != len(
        all_phase_ids
    ):
        errors.append(
            _error(
                "SCHEDULE_COVERAGE_COUNT_MISMATCH",
                "schedule coverage total does not match phase count",
                declared=plan.coverage.total_phases,
                actual=len(all_phase_ids),
            )
        )
    return PlanValidationReport(not errors, tuple(errors))


def validate_analysis_plan(bundle: AnalysisPlanBundle) -> PlanValidationReport:
    errors: list[Diagnostic] = list(bundle.diagnostics)
    errors.extend(_validate_semantic_plan(bundle.semantic))
    if bundle.schedule is not None:
        errors.extend(validate_schedule_plan(bundle.schedule).diagnostics)
        known_phase_ids = {
            phase.id
            for loop in bundle.schedule.periodic_loops
            for phase in loop.phases
        } | {phase.id for phase in bundle.schedule.standalone_phases}
        for binding in bundle.phase_bindings:
            if binding.phase_id not in known_phase_ids:
                errors.append(
                    _error(
                        "UNKNOWN_PHYSICAL_BINDING_PHASE",
                        "physical binding references an unknown schedule phase",
                        phase_id=binding.phase_id,
                    )
                )
            if binding.confidence == "exact" and not binding.physical_op_ids:
                errors.append(
                    _error(
                        "EMPTY_EXACT_PHYSICAL_BINDING",
                        "an exact physical binding must identify lowered operations",
                        phase_id=binding.phase_id,
                    )
                )
            if binding.confidence == "exact" and not binding.evidence:
                errors.append(
                    _error(
                        "UNSOURCED_EXACT_PHYSICAL_BINDING",
                        "an exact physical binding must retain source evidence",
                        phase_id=binding.phase_id,
                    )
                )
    elif bundle.phase_bindings:
        errors.append(
            _error(
                "PHYSICAL_BINDING_WITHOUT_SCHEDULE",
                "physical phase bindings require a SchedulePlan",
            )
        )
    if bundle.physical is not None:
        block = bundle.physical.physical_block
        if block is not None and any(value <= 0 for value in block):
            errors.append(
                _error("INVALID_PHYSICAL_BLOCK", "physical block dimensions must be positive")
            )
        if block is not None and bundle.physical.thread_groups:
            described_threads = sum(
                group.threads for group in bundle.physical.thread_groups
            )
            if described_threads != block[0] * block[1] * block[2]:
                errors.append(
                    _error(
                        "PHYSICAL_THREAD_GROUP_COVERAGE_MISMATCH",
                        "physical thread groups do not cover the physical block",
                        described_threads=described_threads,
                        block_threads=block[0] * block[1] * block[2],
                    )
                )
    if bundle.occupancy is not None and bundle.occupancy.resident_ctas_per_sm <= 0:
        errors.append(
            _error("INVALID_OCCUPANCY", "resident_ctas_per_sm must be positive")
        )
    if bundle.physical is not None:
        errors.extend(bundle.physical.diagnostics)
        logical_block = bundle.semantic.launch.block
        physical_block = bundle.physical.physical_block
        if physical_block is not None and tuple(logical_block) != tuple(physical_block):
            errors.append(
                Diagnostic(
                    "LOGICAL_PHYSICAL_BLOCK_DIFFER",
                    "info",
                    "logical TIR launch intent and lowered physical block are both retained",
                    details={
                        "logical_block": logical_block,
                        "physical_block": physical_block,
                    },
                )
            )
    if bundle.realized_schedule is not None:
        errors.extend(bundle.realized_schedule.diagnostics)
    return PlanValidationReport(
        not any(item.severity == "error" for item in errors),
        tuple(errors),
    )


def require_valid_analysis_plan(bundle: AnalysisPlanBundle) -> None:
    report = validate_analysis_plan(bundle)
    if report.valid:
        return
    messages = "; ".join(
        f"{item.code}: {item.message}" for item in report.diagnostics
    )
    raise ValueError(f"invalid AnalysisPlanBundle: {messages}")
