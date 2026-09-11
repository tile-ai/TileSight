"""Project official lowering results into the public model-report contract."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.model.lowering.results import (
    FullNativeArtifact,
    OfficialRequestGraphArtifact,
    PeriodicArtifact,
    TileSightLoweringResult,
    TileSightLoweringSuite,
)
from tilesight_for_tilelang.public_contracts import (
    MODEL_REPORT_SCHEMA_VERSION,
    CarryReport,
    DiagnosisPolicySnapshot,
    EvidenceRecord,
    EvidenceReference,
    ModelCostContextReport,
    ModelPerformanceReport,
    ModelRequestReport,
    NumericRequestResult,
    OfficialRequestGraphSummary,
    PeriodicRegionReport,
    PhaseDependencyReport,
    PhasePerformanceReport,
    PhaseResourceServiceReport,
    PhaseTimingReport,
    PhaseWorkBindingReport,
    PipelineBufferReport,
    RegionMembershipReport,
    ResourceOrderReport,
    TileOperationAccessReport,
    TileOperationBufferReport,
    TileOperationReport,
    WholeKernelModelReport,
)
from tilesight_for_tilelang.vnext_schema import AnalysisPlanBundle


def _reference(
    kind: str, evidence_id: str, digest: str, *, locality: str = "local"
) -> EvidenceReference:
    return EvidenceReference(kind, evidence_id, digest, locality)  # type: ignore[arg-type]


def _region_memberships(
    graph: OfficialRequestGraphArtifact,
) -> tuple[RegionMembershipReport, ...]:
    region_ids = {item.region_id for item in graph.regions}
    phases = set(graph.selected_phase_ids)
    children = {item.region_id: item.child_ids for item in graph.regions}
    memo: dict[str, tuple[str, ...]] = {}

    def descendants(region_id: str) -> tuple[str, ...]:
        if region_id in memo:
            return memo[region_id]
        values: list[str] = []
        for child in children[region_id]:
            if child in phases:
                values.append(child)
            elif child in region_ids:
                values.extend(descendants(child))
        memo[region_id] = tuple(dict.fromkeys(values))
        return memo[region_id]

    parents = {
        child: region.region_id
        for region in graph.regions
        for child in region.child_ids
        if child in region_ids
    }
    periodic_by_phase = {
        phase_id: item.region_id
        for item in graph.periodic_descriptors
        for phase_id in item.phase_ids
    }
    return tuple(
        RegionMembershipReport(
            region_id=item.region_id,
            kind=item.kind,
            phase_ids=descendants(item.region_id),
            parent_region_id=parents.get(item.region_id),
            periodic_region_id=(
                item.region_id
                if item.periodic_descriptor_id is not None
                else next(
                    (
                        periodic_by_phase[phase]
                        for phase in descendants(item.region_id)
                        if phase in periodic_by_phase
                    ),
                    None,
                )
            ),
        )
        for item in graph.regions
    )


def _official_graph_summary(
    graph: OfficialRequestGraphArtifact, evidence_by_id: Mapping[str, Any]
) -> OfficialRequestGraphSummary:
    def refs(ids: Iterable[str]) -> tuple[EvidenceReference, ...]:
        result = []
        for item in ids:
            record = evidence_by_id.get(item)
            kind = (
                f"lowering.{record.kind}"
                if record is not None
                else "lowering.derived_relation"
            )
            payload = (
                {"request_id": graph.request_id, "record": record}
                if record is not None
                else {
                    "request_id": graph.request_id,
                    "evidence_id": item,
                    "static_structure_digest": graph.static_structure_digest,
                }
            )
            result.append(
                _reference(
                    kind,
                    f"{graph.request_id}:{item}",
                    content_digest(payload),
                )
            )
        return tuple(result)

    ownership = tuple(
        sorted(
            (phase_id, actor.actor_id)
            for actor in graph.actors
            for phase_id in actor.phase_ids
        )
    )
    selected_operation_ids = {
        operation_id for phase in graph.phases for operation_id in phase.operation_ids
    }
    return OfficialRequestGraphSummary(
        request_id=graph.request_id,
        selected_phase_ids=graph.selected_phase_ids,
        phase_operation_bindings=tuple(
            (item.phase_id, item.operation_ids) for item in graph.phases
        ),
        operation_kind_bindings=tuple(
            (operation_id, kind)
            for operation_id, kind in graph.operation_kinds
            if operation_id in selected_operation_ids
        ),
        phase_work_bindings=tuple(
            PhaseWorkBindingReport(
                phase_id=phase_id,
                work_kind=work.kind,
                work_schema=work.schema_version,
                work_digest=content_digest(
                    {
                        "schema_version": work.schema_version,
                        "kind": work.kind,
                        "flops": work.flops,
                        "bytes": work.bytes,
                        "attrs": dict(work.attrs),
                        "source_operation_ids": work.source_operation_ids,
                    }
                ),
                workload={
                    "schema_version": work.schema_version,
                    "kind": work.kind,
                    "flops": work.flops,
                    "bytes": work.bytes,
                    "attrs": dict(work.attrs),
                    "source_operation_ids": work.source_operation_ids,
                },
            )
            for phase_id, work in graph.phase_work
        ),
        actor_ownership=ownership,
        actor_sequences=tuple(
            (item.actor_id, item.sequence) for item in graph.actors
        ),
        region_memberships=_region_memberships(graph),
        dependencies=tuple(
            PhaseDependencyReport(
                item.dependency_id,
                item.source_phase_id,
                item.source_event,
                item.target_phase_id,
                item.target_event,
                item.kind,
                item.iteration_distance,
                refs(item.evidence_ids),
            )
            for item in graph.dependencies
        ),
        carries=tuple(
            CarryReport(
                item.carry_id,
                item.state_id,
                item.source_phase_id,
                item.target_phase_id,
                item.iteration_distance,
                refs(item.evidence_ids),
            )
            for item in graph.carries
        ),
        pipeline_buffers=tuple(
            PipelineBufferReport(
                item.pipeline_id,
                item.buffer_fact_id,
                item.capacity,
                item.acquire_phase_id,
                item.release_phase_id,
                refs(item.evidence_ids),
            )
            for item in graph.pipeline_buffers
        ),
        resource_orders=tuple(
            ResourceOrderReport(
                item.resource,
                item.phase_ids,
                "adapter_proved_total_order",
                refs(item.evidence_ids),
            )
            for item in graph.resource_orders
        ),
        static_structure_digest=graph.static_structure_digest,
        producer_request_digest=graph.producer_request_digest,
        result_artifact_digest=graph.result_artifact_digest,
    )


def _context(value: Any) -> ModelCostContextReport:
    return ModelCostContextReport.create(
        wave_kind=value.wave_kind,
        physical_sm_count=value.physical_sm_count,
        logical_slot_count=value.logical_slot_count,
        active_physical_sms=value.active_physical_sms,
        active_logical_slots=value.active_logical_slots,
        resident_work_units_per_slot=value.resident_work_units_per_slot,
        work_units=value.work_units,
        topology=value.topology,
        estimate_scope=value.estimate_scope,
    )


def _timing(value: Any) -> PhaseTimingReport:
    evidence = value.evidence
    if evidence is None:
        raise ValueError("a reportable phase timing requires cost evidence")
    calibration_candidates = (
        _reference(
            "calibration.profile",
            evidence.profile_id,
            evidence.profile_digest,
            locality="external",
        ),
        _reference(
            "calibration.key",
            f"{evidence.calibration_id}:{evidence.key_digest}",
            evidence.key_digest,
            locality="external",
        ),
        _reference(
            "calibration.source",
            evidence.source_id,
            evidence.payload_digest,
            locality="external",
        ),
        *(
            _reference(
                "calibration.source", source_id, digest, locality="external"
            )
            for source_id, digest in evidence.supporting_source_evidence
        ),
    )
    calibration = tuple(
        {
            (item.kind, item.evidence_id): item
            for item in calibration_candidates
        }.values()
    )
    memory_digests = tuple(
        digest
        for digest in (
            evidence.memory_demand_digest,
            *evidence.memory_hierarchy_evidence_digests,
            *evidence.shared_memory_evidence_digests,
            evidence.memory_capacity_digest,
        )
        if digest is not None
    )
    return PhaseTimingReport(
        phase_id=value.phase_id,
        context_digest=evidence.context_digest,
        modeled_latency_s=evidence.latency_s,
        resources=tuple(
            PhaseResourceServiceReport(
                item.resource, item.service_time_s, item.offset_s
            )
            for item in evidence.resources
        ),
        calibration_refs=calibration,
        memory_evidence_refs=tuple(
            _reference("memory.model", digest, digest) for digest in memory_digests
        ),
    )


def _placement(graph: OfficialRequestGraphArtifact, phase_id: str) -> str:
    if any(phase_id in item.phase_ids for item in graph.periodic_descriptors):
        return "inner"
    roles = {
        item.role
        for item in graph.regions
        if phase_id in item.child_ids
    }
    if "first_iteration" in roles:
        return "pre_loop"
    if roles & {"last_iteration", "repeated_finalize"}:
        return "post_loop"
    return "finite" if roles else "unknown"


def _whole_kernel(
    request_id: str, artifact: FullNativeArtifact
) -> WholeKernelModelReport:
    result_ref = _reference(
        "tilesight.native_result",
        request_id,
        artifact.producer_live_payload_digest,
    )
    return WholeKernelModelReport(
        kernel_body_s=artifact.kernel_body_s,
        launch_s=artifact.launch_s,
        host_dispatch_s=artifact.host_dispatch_s,
        total_s=artifact.total_s,
        per_work_unit_s=artifact.per_work_unit_s,
        resident_group_s=artifact.resident_group_s,
        sm_count=artifact.sm_count,
        work_units=artifact.work_units,
        physical_programs=artifact.physical_programs,
        active_work_units=artifact.active_work_units,
        active_physical_ctas=artifact.active_physical_ctas,
        resident_ctas_per_sm=artifact.resident_ctas_per_sm,
        effective_resident_ctas_per_sm=artifact.effective_resident_ctas_per_sm,
        wave_capacity=artifact.wave_capacity,
        waves=artifact.waves,
        full_waves=artifact.full_waves,
        tail_work_units=artifact.tail_work_units,
        tail_factor=artifact.tail_factor,
        tail_wave_s=artifact.tail_wave_s,
        evidence_refs=(result_ref,),
    )


def _tile_operations(
    graph: OfficialRequestGraphArtifact,
    phases: tuple[PhasePerformanceReport, ...],
    bundle: AnalysisPlanBundle,
) -> tuple[TileOperationReport, ...]:
    """Project semantic facts without inventing per-operation timing."""

    semantic = bundle.semantic
    operations = {item.id: item for item in semantic.operations}
    accesses = {item.id: item for item in semantic.accesses}
    buffers = {item.id: item for item in semantic.buffers}
    domains = {item.id: item for item in semantic.domains}
    layouts_by_domain: dict[str, list[Any]] = {}
    for layout in semantic.layouts:
        layouts_by_domain.setdefault(layout.logical_domain_id, []).append(layout)
    phase_operations = {
        item.phase_id: item.operation_ids for item in graph.phases
    }
    phases_by_operation: dict[str, list[str]] = {}
    for phase_id in graph.selected_phase_ids:
        for operation_id in phase_operations[phase_id]:
            phases_by_operation.setdefault(operation_id, []).append(phase_id)
    phase_work = {phase_id: work.kind for phase_id, work in graph.phase_work}
    resources_by_phase = {
        item.phase_id: tuple(
            dict.fromkeys(
                service.resource
                for timing in item.timings
                for service in timing.resources
            )
        )
        for item in phases
    }
    kind_by_operation = dict(graph.operation_kinds)
    result = []
    for operation_id in sorted(phases_by_operation):
        try:
            operation = operations[operation_id]
        except KeyError as error:
            raise ValueError(
                f"official graph operation {operation_id!r} has no semantic fact"
            ) from error
        operation_accesses = []
        for access_id in operation.access_ids:
            try:
                access = accesses[access_id]
            except KeyError as error:
                raise ValueError(
                    f"operation {operation_id!r} references unknown access {access_id!r}"
                ) from error
            operation_accesses.append(
                TileOperationAccessReport(
                    access_id=access.id,
                    buffer_id=access.buffer_id,
                    access_kind=access.access_kind,
                    requested_transport=access.requested_transport,
                    region_shape=access.region_shape,
                    predicate_expr_id=access.predicate_expr_id,
                )
            )
        operation_buffers = []
        for buffer_id in dict.fromkeys(item.buffer_id for item in operation_accesses):
            try:
                buffer = buffers[buffer_id]
            except KeyError as error:
                raise ValueError(
                    f"operation {operation_id!r} references unknown buffer {buffer_id!r}"
                ) from error
            operation_buffers.append(
                TileOperationBufferReport(
                    buffer_id=buffer.id,
                    stable_id=buffer.stable_id,
                    name=buffer.name,
                    shape=buffer.shape,
                    dtype=buffer.dtype,
                    scope=buffer.scope,
                    role=buffer.role,
                    access_ids=tuple(
                        item.access_id
                        for item in operation_accesses
                        if item.buffer_id == buffer_id
                    ),
                )
            )
        phase_ids = tuple(phases_by_operation[operation_id])
        composite = any(len(phase_operations[phase_id]) > 1 for phase_id in phase_ids)
        phase_relation = (
            "composite_split"
            if len(phase_ids) > 1 and composite
            else "split_operation"
            if len(phase_ids) > 1
            else "composite_phase"
            if composite
            else "one_to_one"
        )
        attribution = {
            "one_to_one": "exact_phase_binding",
            "composite_phase": "composite_phase_only",
            "split_operation": "split_phase_set",
            "composite_split": "composite_split",
        }[phase_relation]
        domain = None if operation.domain_id is None else domains.get(operation.domain_id)
        if operation.domain_id is not None and domain is None:
            raise ValueError(
                f"operation {operation_id!r} references unknown domain "
                f"{operation.domain_id!r}"
            )
        layouts = (
            ()
            if operation.domain_id is None
            else tuple(layouts_by_domain.get(operation.domain_id, ()))
        )
        source = operation.source
        result.append(
            TileOperationReport(
                operation_id=operation.id,
                stable_id=operation.stable_id,
                kind=kind_by_operation[operation.id],
                region_id=operation.region_id,
                domain_id=operation.domain_id,
                source_kind=source.kind,
                source_extractor_id=source.extractor_id,
                source_checkpoint=source.checkpoint,
                source_confidence=source.confidence,
                source_ref=source.source_ref,
                source_extractor_version=source.extractor_version,
                primitive_identity=operation.primitive_identity,
                call_identity=operation.call_identity,
                side_effect_status=operation.side_effect_status,
                occurrence_ids=operation.occurrence_ids,
                control_ids=operation.control_ids,
                accesses=tuple(operation_accesses),
                buffers=tuple(operation_buffers),
                logical_shape=() if domain is None else domain.shape,
                layout_kinds=tuple(item.layout_kind for item in layouts),
                tile_shapes=tuple(item.tile_shape for item in layouts),
                phase_ids=phase_ids,
                phase_relation=phase_relation,  # type: ignore[arg-type]
                work_kinds=tuple(dict.fromkeys(phase_work[item] for item in phase_ids)),
                resource_kinds=tuple(
                    dict.fromkeys(
                        resource
                        for phase_id in phase_ids
                        for resource in resources_by_phase[phase_id]
                    )
                ),
                cost_attribution=attribution,  # type: ignore[arg-type]
            )
        )
    return tuple(result)


def _request_report(
    value: TileSightLoweringResult,
    numeric: NumericRequestResult,
    bundle: AnalysisPlanBundle,
) -> ModelRequestReport:
    graph = value.official_graph
    evidence_by_id = {item.evidence_id: item for item in value.evidence.records}
    graph_summary = (
        None if graph is None else _official_graph_summary(graph, evidence_by_id)
    )
    phase_records = () if graph is None else graph.phases
    operation_kinds = {} if graph is None else dict(graph.operation_kinds)
    ownership = (
        {}
        if graph is None
        else {
            phase_id: actor.actor_id
            for actor in graph.actors
            for phase_id in actor.phase_ids
        }
    )
    resolutions: dict[str, list[Any]] = {}
    for resolution in value.cost_resolutions:
        resolutions.setdefault(resolution.phase_id, []).append(resolution)
    phases = tuple(
        PhasePerformanceReport(
            phase_id=item.phase_id,
            region_id=item.region_id,
            actor_id=ownership.get(item.phase_id),
            placement=_placement(graph, item.phase_id),  # type: ignore[arg-type]
            semantic_operation_ids=item.operation_ids,
            semantic_operation_kinds=tuple(
                dict.fromkeys(operation_kinds[op] for op in item.operation_ids)
            ),
            work_kinds=(dict(graph.phase_work)[item.phase_id].kind,),  # type: ignore[union-attr]
            timings=tuple(
                _timing(resolution)
                for resolution in resolutions.get(item.phase_id, ())
                if resolution.evidence is not None
            ),
            cost_status=(
                "complete"
                if any(
                    resolution.evidence is not None
                    for resolution in resolutions.get(item.phase_id, ())
                )
                else "failed"
            ),
            diagnostics=tuple(
                diagnostic
                for resolution in resolutions.get(item.phase_id, ())
                for diagnostic in resolution.diagnostics
            ),
        )
        for item in phase_records
    )
    periodic = ()
    whole = None
    if isinstance(value.artifact, PeriodicArtifact):
        periodic = tuple(
            PeriodicRegionReport(
                item.region_id,
                item.selected_ii_s,
                item.best_ii_s,
                item.worst_ii_s,
                item.resource_ii_s,
                item.recurrence_ii_s,
                item.credit_ii_s,
                item.search_complete,
                item.endpoint_scope,
                item.orderings_explored,
                item.phase_starts,
                item.resource_orders,
                (
                    _reference(
                        "tilesight.periodic_result",
                        f"{value.request_id}:{item.region_id}",
                        value.artifact.producer_live_payload_digest,
                    ),
                ),
            )
            for _region_id, item in sorted(value.artifact.schedules.items())
        )
    elif isinstance(value.artifact, FullNativeArtifact):
        whole = _whole_kernel(value.request_id, value.artifact)
    return ModelRequestReport(
        request_id=value.request_id,
        request_scope=value.request_scope,
        executable_scope=value.executable_scope,
        numeric_scope=value.numeric_scope,
        status=value.overall_status,  # type: ignore[arg-type]
        error_code=value.error_code,
        official_graph=graph_summary,
        cost_contexts=tuple(_context(item) for item in value.cost_contexts),
        tile_operations=(
            () if graph is None else _tile_operations(graph, phases, bundle)
        ),
        phases=phases,
        periodic_regions=periodic,
        whole_kernel=whole,
        memory=numeric.memory_analysis,
        diagnosis_ids=(),
        assumptions=(),
        limitations=("performance diagnoses are added in report milestone M3",),
        diagnostics=value.diagnostics,
    )


def _all_references(requests: Iterable[ModelRequestReport]) -> tuple[EvidenceReference, ...]:
    refs: list[EvidenceReference] = []
    for request in requests:
        for phase in request.phases:
            for timing in phase.timings:
                refs.extend(timing.calibration_refs)
                refs.extend(timing.memory_evidence_refs)
        if request.official_graph is not None:
            for item in request.official_graph.dependencies:
                refs.extend(item.evidence_refs)
            for item in request.official_graph.carries:
                refs.extend(item.evidence_refs)
            for item in request.official_graph.pipeline_buffers:
                refs.extend(item.evidence_refs)
            for item in request.official_graph.resource_orders:
                refs.extend(item.evidence_refs)
        for item in request.periodic_regions:
            refs.extend(item.evidence_refs)
        if request.whole_kernel is not None:
            refs.extend(request.whole_kernel.evidence_refs)
    by_key: dict[tuple[str, str], EvidenceReference] = {}
    for item in refs:
        key = (item.kind, item.evidence_id)
        previous = by_key.get(key)
        if previous is not None and previous != item:
            raise ValueError(f"conflicting evidence identity {key!r}")
        by_key[key] = item
    return tuple(by_key[key] for key in sorted(by_key))


def build_model_performance_report(
    suite: TileSightLoweringSuite,
    numeric_results: tuple[NumericRequestResult, ...],
    bundle: AnalysisPlanBundle,
) -> ModelPerformanceReport:
    """Build the public evidence report from typed model and semantic facts."""

    numeric_by_id = {item.request_id: item for item in numeric_results}
    if set(numeric_by_id) != set(suite.results):
        raise ValueError("numeric results and lowering suite requests differ")
    requests = tuple(
        _request_report(suite.results[request_id], numeric_by_id[request_id], bundle)
        for request_id in sorted(suite.results)
    )
    refs = _all_references(requests)
    inventory = tuple(
        EvidenceRecord(item.kind, item.evidence_id, item.digest, item.locality)
        for item in refs
    )
    policy = DiagnosisPolicySnapshot.create(
        policy_id="model-report-m2-no-diagnosis",
        policy_version="1",
        thresholds=(),
        resource_taxonomy_version="tilesight-logical-resources/v1",
    )
    base = ModelPerformanceReport.create(
        schema_version=MODEL_REPORT_SCHEMA_VERSION,
        status=(
            "complete"
            if requests and all(item.status == "complete" for item in requests)
            else "partial"
        ),
        request_reports=requests,
        diagnoses=(),
        diagnosis_policy=policy,
        evidence_inventory=inventory,
        semantic_facts_digest=bundle.facts_digest,
    )
    from tilesight_for_tilelang.diagnosis import diagnose_model_report

    return diagnose_model_report(base)


__all__ = ["build_model_performance_report"]
