"""Assemble source facts and official H200 costs into TileSight PeriodicDAGs."""

from __future__ import annotations

from tilesight_for_tilelang.contracts.results.periodic import (PERIODIC_PROJECTION_SCHEMA_VERSION, PeriodicProjectionStatus, CombinedResourceTimingEvidence, CombinedPhaseTimingEvidence, PeriodicDependencyEvidence, PeriodicTokenBufferEvidence, PeriodicResourceOrderEvidence)
import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal

from tilesight_for_tilelang.contracts.relations import semantic_region_ancestors
from tilesight_for_tilelang.model.analysis import SourceDAG
from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex
from tilesight_for_tilelang.model.graph.synchronization import (
    existing_periodic_async_coverage, periodic_source_context_digest,
)
from tilesight_for_tilelang.model.work.source import resolve_source_integer_bindings
from tilesight_for_tilelang.model.graph.transfer_requests import record_transfer_modeling
from tilesight_for_tilelang.model.backends.tilesight.capabilities import LoadedTileSight, load_official_tilesight
from tilesight_for_tilelang.model.backends.tilesight.memory_costs import TileSightMemoryCostProjection, bind_source_memory_costs
from tilesight_for_tilelang.model.backends.tilesight.operation_costs import (
    TileSightOperationCostProjection,
    bind_source_operation_costs,
)


_USAGE_FIELD = {
    "ddr": "ddr_time",
    "l2": "l2_time",
    "l1_5": "l1_5_time",
    "smem": "smem_time",
    "tmem": "tmem_time",
    "tensor": "tensor_time",
    "cuda": "cuda_time",
    "sfu": "sfu_time",
    "network": "network_time",
}
_RESOLVED_RESOURCE = {
    "dram": "ddr",
    "l2": "l2",
    "shared_memory": "smem",
    "tensor_memory": "tmem",
    "tensor_core": "tensor",
    "cuda_core": "cuda",
    "sfu": "sfu",
    "tma": "tma",
    "barrier": "barrier",
}












@dataclass(frozen=True)
class PeriodicLoopScheduleEvidence:
    annotation_id: str
    resolved_region_id: str
    iterations: int | None
    stages: int | None
    status: PeriodicProjectionStatus
    phase_ids: tuple[str, ...]
    phases: tuple[CombinedPhaseTimingEvidence, ...]
    dependencies: tuple[PeriodicDependencyEvidence, ...] = ()
    token_buffers: tuple[PeriodicTokenBufferEvidence, ...] = ()
    resource_orders: tuple[PeriodicResourceOrderEvidence, ...] = ()
    lower_bounds_s: tuple[tuple[str, float], ...] = ()
    best_ii_s: float | None = None
    worst_ii_s: float | None = None
    best_phase_starts_s: tuple[tuple[str, float], ...] = ()
    worst_phase_starts_s: tuple[tuple[str, float], ...] = ()
    best_resource_orders: tuple[tuple[str, tuple[str, ...]], ...] = ()
    worst_resource_orders: tuple[tuple[str, tuple[str, ...]], ...] = ()
    search_complete: bool | None = None
    orderings_explored: int | None = None
    infeasible_orderings: int | None = None
    unsupported_orderings: int | None = None
    official_callable: str | None = None
    reason: str | None = None
    search_config: tuple[tuple[str, Any], ...] = ()
    _dag: Any | None = field(default=None, repr=False, compare=False)
    _envelope: Any | None = field(default=None, repr=False, compare=False)

    @property
    def dag(self) -> Any | None:
        return self._dag

    @property
    def envelope(self) -> Any | None:
        return self._envelope


@dataclass(frozen=True)
class TileSightPeriodicProjection:
    upstream_revision: str
    architecture: str
    status: PeriodicProjectionStatus
    operation_cost_digest: str
    memory_cost_digest: str
    loops: tuple[PeriodicLoopScheduleEvidence, ...]
    _source_context_digest: str | None = field(default=None, repr=False, compare=False)
    _source_pipeline: Any | None = field(default=None, repr=False, compare=False)
    _source_pipeline_error: str | None = field(default=None, repr=False, compare=False)
    transfer_modeling: Any | None = None

    def payload(self) -> dict[str, Any]:
        loops = []
        for item in self.loops:
            value = asdict(replace(item, _dag=None, _envelope=None))
            value.pop("_dag", None)
            value.pop("_envelope", None)
            loops.append(value)
        return {
            "schema_version": PERIODIC_PROJECTION_SCHEMA_VERSION,
            "upstream_revision": self.upstream_revision,
            "architecture": self.architecture,
            "status": self.status,
            "operation_cost_digest": self.operation_cost_digest,
            "memory_cost_digest": self.memory_cost_digest,
            "loops": loops,
            **({"transfer_modeling": self.transfer_modeling.payload()} if self.transfer_modeling is not None else {}),
            **({"source_pipeline": self._source_pipeline.payload()} if self._source_pipeline is not None else {}),
            **({"source_pipeline_error": self._source_pipeline_error} if self._source_pipeline_error is not None else {}),
        }

    def digest(self) -> str:
        encoded = json.dumps(
            self.payload(),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def _phase_ids_by_annotation(
    source_dag: SourceDAG,
    parameter_bindings: dict[str, object] | None = None,
    scalar_buffer_values: dict[str, int] | None = None,
) -> dict[str, tuple[str, ...]]:
    index = SourceSemanticIndex(source_dag.bundle.semantic)
    bindings = resolve_source_integer_bindings(
        source_dag.bundle.semantic, dict(parameter_bindings or {}), scalar_buffer_values
    )
    integers = {
        key: value for key, value in bindings.items() if type(value) in {int, bool}
    }
    enabled = index.enabled_phase_ids(source_dag.graph.phases, integers)
    semantic_loops = {item.id: item for item in source_dag.bundle.semantic.loops}
    result: dict[str, list[str]] = {
        item.id: [] for item in source_dag.graph.periodic_annotations
    }
    for phase in source_dag.graph.phases:
        if phase.id not in enabled:
            continue
        ancestors = {
            ancestor
            for region_id in phase.semantic_region_ids
            for ancestor in semantic_region_ancestors(
                source_dag.bundle.semantic.regions, region_id
            )
        }
        for annotation in source_dag.graph.periodic_annotations:
            loop_regions = {
                semantic_loops[loop_id].region_id
                for loop_id in annotation.semantic_loop_ids
                if loop_id in semantic_loops
            }
            if ancestors.intersection(loop_regions):
                result[annotation.id].append(phase.id)
    return {key: tuple(value) for key, value in result.items()}


def _combine_phase_timing(
    phase_id: str,
    operation: TileSightOperationCostProjection,
    memory: TileSightMemoryCostProjection,
    loaded: LoadedTileSight,
) -> tuple[CombinedPhaseTimingEvidence, Any | None]:
    operation_evidence = next(
        item for item in operation.phases if item.phase_id == phase_id
    )
    memory_evidence = next(item for item in memory.phases if item.phase_id == phase_id)
    if operation_evidence.status == "unsupported":
        return CombinedPhaseTimingEvidence(
            phase_id,
            operation_evidence.status,
            memory_evidence.status,
            "unsupported",
            reason=operation_evidence.reason,
        ), None
    if memory_evidence.status == "unsupported":
        return CombinedPhaseTimingEvidence(
            phase_id,
            operation_evidence.status,
            memory_evidence.status,
            "unsupported",
            reason=memory_evidence.reason,
        ), None

    operation_timing = operation.timing_for(phase_id)
    memory_timing = memory.timing_for(phase_id)
    if operation_timing is None and memory_timing is None:
        if (
            operation_evidence.status == "not_applicable"
            and memory_evidence.status == "not_applicable"
        ):
            ir_module = loaded.modules["tilesight.tilesight_new_api.ir"]
            timing = ir_module.Timing(latency=0.0, resources=())
            return CombinedPhaseTimingEvidence(
                phase_id=phase_id,
                operation_status=operation_evidence.status,
                memory_status=memory_evidence.status,
                status="complete",
                latency_s=0.0,
                completion_semantics="zero_service_semantic_bookkeeping",
            ), timing
        return CombinedPhaseTimingEvidence(
            phase_id,
            operation_evidence.status,
            memory_evidence.status,
            "unsupported",
            reason="periodic phase has unresolved compute or memory service",
        ), None

    owners: dict[str, str] = {}
    resources: list[CombinedResourceTimingEvidence] = []
    for owner, timing in (("operation", operation_timing), ("memory", memory_timing)):
        if timing is None:
            continue
        for resource in timing.resources:
            if resource.resource in owners:
                return CombinedPhaseTimingEvidence(
                    phase_id,
                    operation_evidence.status,
                    memory_evidence.status,
                    "unsupported",
                    reason=(
                        f"resource {resource.resource!r} has both "
                        f"{owners[resource.resource]} and {owner} cost owners"
                    ),
                ), None
            if resource.resource not in _USAGE_FIELD:
                return CombinedPhaseTimingEvidence(
                    phase_id,
                    operation_evidence.status,
                    memory_evidence.status,
                    "unsupported",
                    reason=(
                        "official full-overlap group has no "
                        f"{resource.resource!r} field"
                    ),
                ), None
            owners[resource.resource] = owner
            resources.append(
                CombinedResourceTimingEvidence(
                    resource.resource,
                    float(resource.service_time),
                    owner,  # type: ignore[arg-type]
                    float(resource.offset),
                )
            )

    overlap = loaded.modules["tilesight.fused_op_pipeline_wave.overlap_analysis"]
    usage_args = {
        _USAGE_FIELD[item.resource]: item.service_time_s for item in resources
    }
    group = overlap.OpGroup(
        phase_id.replace(":", "."),
        overlap.HardwareUsage(**usage_args),
    )
    ir_module = loaded.modules["tilesight.tilesight_new_api.ir"]
    timing = ir_module.Timing(
        latency=float(group.latency),
        resources=tuple(
            ir_module.ResourceTiming(
                item.resource,
                item.service_time_s,
                item.offset_s,
            )
            for item in resources
        ),
    )
    return CombinedPhaseTimingEvidence(
        phase_id=phase_id,
        operation_status=operation_evidence.status,
        memory_status=memory_evidence.status,
        status="complete",
        latency_s=timing.latency,
        resources=tuple(resources),
        completion_semantics="official_op_group_full_resource_overlap_max",
    ), timing


def _dependencies(
    source_dag: SourceDAG,
    selected: set[str],
) -> tuple[PeriodicDependencyEvidence, ...]:
    grouped: dict[tuple[str, str, int], dict[str, list[str]]] = {}
    for item in source_dag.graph.dependencies:
        if item.source_phase_id not in selected or item.target_phase_id not in selected:
            continue
        entry = grouped.setdefault(
            (item.source_phase_id, item.target_phase_id, item.iteration_distance),
            {"ids": [], "kinds": []},
        )
        entry["ids"].append(item.id)
        entry["kinds"].append(item.kind)
    for item in source_dag.graph.carries:
        if item.source_phase_id not in selected or item.target_phase_id not in selected:
            continue
        entry = grouped.setdefault(
            (item.source_phase_id, item.target_phase_id, item.iteration_distance),
            {"ids": [], "kinds": []},
        )
        entry["ids"].extend((item.id, *item.evidence_ids))
        entry["kinds"].append("loop_carried")
    return tuple(
        PeriodicDependencyEvidence(
            source,
            target,
            distance,
            tuple(dict.fromkeys(value["ids"])),
            tuple(dict.fromkeys(value["kinds"])),
        )
        for (source, target, distance), value in sorted(grouped.items())
    )


def _token_buffers(
    source_dag: SourceDAG,
    selected: set[str],
    stages: int | None,
) -> tuple[tuple[PeriodicTokenBufferEvidence, ...], tuple[str, ...]]:
    tokens = []
    errors = []
    for item in source_dag.graph.pipeline_buffers:
        producers = tuple(
            value for value in item.producer_phase_ids if value in selected
        )
        consumers = tuple(
            value for value in item.consumer_phase_ids if value in selected
        )
        if not producers or not consumers:
            continue
        if len(producers) != 1:
            errors.append(f"pipeline buffer {item.id} has multiple periodic endpoints")
            continue
        if type(item.capacity) is int:
            capacity = item.capacity
            capacity_source = "buffer"
        elif stages is not None:
            capacity = stages
            capacity_source = "periodic_stages"
        else:
            errors.append(f"pipeline buffer {item.id} has no source-level capacity")
            continue
        for index, consumer in enumerate(consumers):
            tokens.append(
                PeriodicTokenBufferEvidence(
                    f"{item.id}.consumer.{index}",
                    producers[0],
                    consumer,
                    capacity,
                    capacity_source,  # type: ignore[arg-type]
                    item.evidence_ids,
                )
            )
    return tuple(tokens), tuple(errors)


def _resource_orders(
    source_dag: SourceDAG,
    selected: set[str],
) -> tuple[PeriodicResourceOrderEvidence, ...]:
    result = []
    for item in source_dag.graph.resource_orders:
        phases = tuple(value for value in item.phase_ids if value in selected)
        if not phases:
            continue
        result.append(
            PeriodicResourceOrderEvidence(
                resource=_RESOLVED_RESOURCE[item.resource],
                phase_ids=phases,
                policy=item.policy,
                applied_as="fixed" if item.policy == "fixed" else "not_applied",
                evidence_ids=item.evidence_ids,
            )
        )
    return tuple(result)


def _schedule_loop(
    source_dag: SourceDAG,
    annotation: Any,
    phase_ids: tuple[str, ...],
    operation: TileSightOperationCostProjection,
    memory: TileSightMemoryCostProjection,
    loaded: LoadedTileSight,
    search_config: Any | None,
) -> PeriodicLoopScheduleEvidence:
    selected = set(phase_ids)
    combined = tuple(
        _combine_phase_timing(phase_id, operation, memory, loaded)
        for phase_id in phase_ids
    )
    phase_evidence = tuple(item[0] for item in combined)
    errors = [item.reason for item in phase_evidence if item.status == "unsupported"]
    dependencies = _dependencies(source_dag, selected)
    tokens, token_errors = _token_buffers(source_dag, selected, annotation.stages)
    errors.extend(token_errors)
    successors: dict[str, set[str]] = {}
    for dependency in dependencies:
        if dependency.iteration_distance == 0:
            successors.setdefault(dependency.source_phase_id, set()).add(
                dependency.target_phase_id
            )
    for token in tokens:
        pending = list(successors.get(token.producer_phase_id, ()))
        reached: set[str] = set()
        while pending:
            phase = pending.pop()
            if phase not in reached:
                reached.add(phase)
                pending.extend(successors.get(phase, ()))
        if token.consumer_phase_id not in reached:
            errors.append(
                f"pipeline buffer {token.token_id} has no data-ready dependency"
            )
    orders = _resource_orders(source_dag, selected)
    periodic = loaded.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    if errors:
        return PeriodicLoopScheduleEvidence(
            annotation.id,
            annotation.resolved_region_id,
            annotation.iterations,
            annotation.stages,
            "unsupported",
            phase_ids,
            phase_evidence,
            dependencies,
            tokens,
            orders,
            reason="; ".join(dict.fromkeys(value for value in errors if value)),
        )

    timings = {
        phase_id: timing
        for phase_id, (_item, timing) in zip(phase_ids, combined, strict=True)
    }
    dag = periodic.PeriodicDAG(
        phases=tuple(
            periodic.Phase(
                phase_id,
                timing.latency,
                tuple(
                    periodic.ResourceUse(
                        item.resource,
                        item.service_time,
                        item.offset,
                    )
                    for item in timing.resources
                ),
            )
            for phase_id, timing in timings.items()
        ),
        dependencies=tuple(
            periodic.Dependency(
                item.source_phase_id,
                item.target_phase_id,
                iteration_distance=item.iteration_distance,
                name="|".join(item.evidence_ids),
            )
            for item in dependencies
        ),
        token_buffers=tuple(
            periodic.TokenBuffer(
                item.token_id,
                item.producer_phase_id,
                item.consumer_phase_id,
                item.capacity,
                acquire_offset=item.acquire_offset_s,
                release_offset=item.release_offset_s,
                minimum_residence=item.minimum_residence_s,
            )
            for item in tokens
        ),
        fixed_resource_orders=tuple(
            periodic.FixedResourceOrder(item.resource, item.phase_ids)
            for item in orders
            if item.applied_as == "fixed"
        ),
    )
    config = search_config if search_config is not None else periodic.SearchConfig()
    envelope = periodic.schedule_periodic_dag(dag, config=config)
    lower = envelope.lower_bounds
    return PeriodicLoopScheduleEvidence(
        annotation_id=annotation.id,
        resolved_region_id=annotation.resolved_region_id,
        iterations=annotation.iterations,
        stages=annotation.stages,
        status="complete",
        phase_ids=phase_ids,
        phases=phase_evidence,
        dependencies=dependencies,
        token_buffers=tokens,
        resource_orders=orders,
        lower_bounds_s=(
            ("resource", lower.resource_ii),
            ("recurrence", lower.recurrence_ii),
            ("credit", lower.credit_ii),
            ("overall", lower.overall),
        ),
        best_ii_s=envelope.best.ii,
        worst_ii_s=envelope.worst.ii,
        best_phase_starts_s=tuple(sorted(envelope.best.phase_starts.items())),
        worst_phase_starts_s=tuple(sorted(envelope.worst.phase_starts.items())),
        best_resource_orders=tuple(sorted(envelope.best.resource_orders.items())),
        worst_resource_orders=tuple(sorted(envelope.worst.resource_orders.items())),
        search_complete=envelope.search_complete,
        orderings_explored=envelope.orderings_explored,
        infeasible_orderings=envelope.infeasible_orderings,
        unsupported_orderings=envelope.unsupported_orderings,
        search_config=tuple(sorted(asdict(config).items())),
        reason=None
        if envelope.search_complete
        else "SEARCH_INCOMPLETE: reported witnesses cover only the explored resource orders",
        official_callable=(
            "tilesight.fused_op_pipeline_wave.periodic_schedule.schedule_periodic_dag"
        ),
        _dag=dag,
        _envelope=envelope,
    )


@record_transfer_modeling
def schedule_source_dag(
    source_dag: SourceDAG,
    *,
    source_root: str | None = None,
    parameter_bindings: dict[str, object] | None = None,
    search_config: Any | None = None,
    buffer_shape_overrides: dict[str, tuple[int, ...]] | None = None,
    scalar_buffer_values: dict[str, int] | None = None,
) -> TileSightPeriodicProjection:
    """Calculate generic steady-state II from source facts and official TileSight."""

    from tilesight_for_tilelang.model.frontend.device_execution import validate_device_execution
    validate_device_execution(source_dag, parameter_bindings, buffer_shape_overrides, scalar_buffer_values)

    from tilesight_for_tilelang.model.graph.transfer_requests import unproved_transfer_requests

    loaded = load_official_tilesight(source_root)
    from tilesight_for_tilelang.model.graph.selector_authorization import authorize_joint_selectors
    try:
        authorize_joint_selectors(source_dag, parameter_bindings=parameter_bindings,
            buffer_shape_overrides=buffer_shape_overrides, scalar_buffer_values=scalar_buffer_values)
    except ValueError as error:
        return TileSightPeriodicProjection(loaded.revision, "H200_SXM.microbench", "unsupported",
            "not_computed", "not_computed", (), _source_pipeline_error=str(error))
    gaps = unproved_transfer_requests(source_dag, parameter_bindings=parameter_bindings,
                                     scalar_buffer_values=scalar_buffer_values)
    if gaps:
        return TileSightPeriodicProjection(loaded.revision, "H200_SXM.microbench", "unsupported",
            "not_computed", "not_computed", (),
            _source_pipeline_error="; ".join(f"{reason}:{op}" for op, reason in gaps))
    from tilesight_for_tilelang.model.graph.transfer_requests import resolve_transfer_modeling
    transfer_plan = resolve_transfer_modeling(source_dag, parameter_bindings=parameter_bindings,
                                             scalar_buffer_values=scalar_buffer_values)
    uncovered = tuple(s.operation_id for s in transfer_plan.active) or existing_periodic_async_coverage(source_dag, parameter_bindings=parameter_bindings,
                                               scalar_buffer_values=scalar_buffer_values)
    if uncovered:
        from tilesight_for_tilelang.model.backends.tilesight.source_pipeline_costs import bind_official_pipeline_costs, schedule_official_source_pipeline

        try:
            costs = bind_official_pipeline_costs(source_dag, loaded,
                parameter_bindings=parameter_bindings, buffer_shape_overrides=buffer_shape_overrides,
                scalar_buffer_values=scalar_buffer_values)
            pipeline = schedule_official_source_pipeline(costs, loaded, search_config)
        except ValueError as error:
            return TileSightPeriodicProjection(loaded.revision, "H200_SXM.microbench", "unsupported",
                "not_computed", "not_computed", (), _source_pipeline_error=str(error))
        return TileSightPeriodicProjection(loaded.revision, "H200_SXM.microbench", "complete",
            costs.operation_cost.digest(), costs.memory_cost.digest(), (),
            _source_context_digest=periodic_source_context_digest(source_dag, parameter_bindings,
                buffer_shape_overrides, scalar_buffer_values), _source_pipeline=pipeline)
    if source_dag.periodic_readiness.status == "not_applicable":
        return TileSightPeriodicProjection(
            upstream_revision=loaded.revision,
            architecture="H200_SXM.microbench",
            status="not_applicable",
            operation_cost_digest="not_applicable",
            memory_cost_digest="not_applicable",
            loops=(),
        )
    if source_dag.periodic_readiness.status == "unsupported":
        return TileSightPeriodicProjection(
            upstream_revision=loaded.revision,
            architecture="H200_SXM.microbench",
            status="unsupported",
            operation_cost_digest="not_computed",
            memory_cost_digest="not_computed",
            loops=(),
        )
    phase_ids = _phase_ids_by_annotation(
        source_dag, parameter_bindings, scalar_buffer_values
    )
    # A persistent kernel needs a concrete assignment/sub-work context before
    # loop multiplicity can be costed.  That binding belongs to native.py's
    # persistent composer, not to this generic periodic projector.  Make the
    # policy explicit instead of using a broad exception as hidden routing.
    if any(item.persistent for item in source_dag.bundle.semantic.loops):
        reason = (
            "generic periodic cost is intentionally deferred to the "
            "class-bound persistent native model"
        )
        loops = tuple(
            PeriodicLoopScheduleEvidence(
                annotation.id,
                annotation.resolved_region_id,
                annotation.iterations,
                annotation.stages,
                "unsupported",
                phase_ids[annotation.id],
                (),
                reason=reason,
            )
            for annotation in source_dag.graph.periodic_annotations
        )
        return TileSightPeriodicProjection(
            upstream_revision=loaded.revision,
            architecture="H200_SXM.microbench",
            status="unsupported",
            operation_cost_digest="not_computed",
            memory_cost_digest="not_computed",
            loops=loops,
        )
    operation = bind_source_operation_costs(
        source_dag,
        source_root=str(loaded.source_root),
        parameter_bindings=parameter_bindings,
        buffer_shape_overrides=buffer_shape_overrides,
        scalar_buffer_values=scalar_buffer_values,
    )
    memory = bind_source_memory_costs(
        source_dag,
        source_root=str(loaded.source_root),
        parameter_bindings=parameter_bindings,
        buffer_shape_overrides=buffer_shape_overrides,
        scalar_buffer_values=scalar_buffer_values,
    )
    no_feasible_schedule = loaded.modules[
        "tilesight.fused_op_pipeline_wave.periodic_schedule"
    ].NoFeasibleScheduleError

    def schedule_annotation(annotation: Any) -> PeriodicLoopScheduleEvidence:
        try:
            return _schedule_loop(
                source_dag,
                annotation,
                phase_ids[annotation.id],
                operation,
                memory,
                loaded,
                search_config,
            )
        except no_feasible_schedule as error:
            return PeriodicLoopScheduleEvidence(
                annotation.id,
                annotation.resolved_region_id,
                annotation.iterations,
                annotation.stages,
                "unsupported",
                phase_ids[annotation.id],
                (),
                official_callable=(
                    "tilesight.fused_op_pipeline_wave.periodic_schedule."
                    "schedule_periodic_dag"
                ),
                reason=f"official periodic schedule is infeasible: {error}",
            )

    loops = tuple(
        schedule_annotation(annotation)
        for annotation in source_dag.graph.periodic_annotations
    )
    return TileSightPeriodicProjection(
        upstream_revision=loaded.revision,
        architecture="H200_SXM.microbench",
        status=(
            "complete"
            if loops and all(item.status == "complete" for item in loops)
            else "unsupported"
        ),
        operation_cost_digest=operation.digest(),
        memory_cost_digest=memory.digest(),
        loops=loops,
        _source_context_digest=periodic_source_context_digest(
            source_dag, parameter_bindings, buffer_shape_overrides, scalar_buffer_values),
    )


__all__ = [
    "PERIODIC_PROJECTION_SCHEMA_VERSION",
    "CombinedPhaseTimingEvidence",
    "CombinedResourceTimingEvidence",
    "PeriodicDependencyEvidence",
    "PeriodicLoopScheduleEvidence",
    "PeriodicResourceOrderEvidence",
    "PeriodicTokenBufferEvidence",
    "TileSightPeriodicProjection",
    "schedule_source_dag",
]
