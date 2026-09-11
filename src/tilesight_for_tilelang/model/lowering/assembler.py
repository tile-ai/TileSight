"""Private static assembly from semantic facts to the pinned TileSight API.

The module is deliberately the only new-path owner that may see both the
package-private :class:`StructuralProjection` and official TileSight objects.
It never reads calibration payloads and every production ``Phase`` is created
with ``timing=None``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
from hashlib import sha256
from math import prod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tilesight_for_tilelang.model.lowering.costs import (
        PhaseCostResolution,
        TileLangWorkloadCostOracle,
        WorkCostContext,
        WorkCostCoverageReport,
        WorkCostCoverageSuite,
        WorkCostEnvironment,
        WorkCostProfile,
    )
    from tilesight_for_tilelang.model.lowering.results import (
        PeriodicScheduleSummary,
        TileSightLoweringResult,
        TileSightLoweringSuite,
    )

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.dag_lowering_contract import PROBE_BY_SCOPE
from tilesight_for_tilelang.contracts.core import Diagnostic
from tilesight_for_tilelang.vnext_schema import AnalysisPlanBundle, KernelPlan, PhysicalOccupancyEvidence
from tilesight_for_tilelang.model.lowering._projection import (
    CarryProjection,
    DependencyProjection,
    PeriodicRegionDescriptor,
    PhaseProjection,
    PipelineBufferProjection,
    RegionProjection,
    StructuralProjection,
)
from tilesight_for_tilelang.model.lowering.actors import DefaultModelingActorAssigner, validate_actor_assignments
from tilesight_for_tilelang.model.lowering.components import WorkComponentRegistry, builtin_work_component_registry
from tilesight_for_tilelang.contracts.work import (
    ActorAssignment,
    CalibrationRequirement,
    CostBindingDescriptor,
    DimensionProvenance,
    FieldProvenance,
    InterpretedWork,
    LaunchModelBinding,
    LaunchTopologyBinding,
    LogicalWorkSpec,
    LoweringEvidence,
    LoweringEvidenceRecord,
    LoweringRequestTemplate,
    MultiplicityLedger,
    NativeExecutionBinding,
    NonExecutableIRSummary,
    PhaseTopologyCostContext,
    PhaseWorkProjection,
    PipelineReleaseBinding,
    ReadinessFacts,
    ResourceOrderBinding,
    ResultObservations,
    SemanticAnalysisReport,
    StructuralProbeReceipt,
    TileSightReadinessReport,
    TileSightReadinessSuite,
    TopologySummary,
    derive_result_state,
    join_status,
    validate_tilesight_readiness,
)
from tilesight_for_tilelang.model.lowering.postconditions import validate_production_phases
from tilesight_for_tilelang.model.lowering.resource_order import (
    DefaultResourceOrderBinder,
    resolve_pipeline_releases,
    validate_pipeline_release_bindings,
    validate_resource_orders,
)
from tilesight_for_tilelang.model.lowering.topology import SemanticStructuralDeriver, _Facts
from tilesight_for_tilelang.model.lowering.transfer_contracts import AccessStreamProjectionSet
from tilesight_for_tilelang.model.lowering.work import (
    TileLangSemanticInterpreter,
    build_work_domain_ownership,
    build_work_multiplicity,
    project_direct_access_streams,
    project_phase_work,
    project_phase_work_projections,
    validate_work_multiplicity,
)

_HOPPER_WARPGROUP_THREADS = 128


def _region_descendant_phases(
    topology: StructuralProjection, region_id: str
) -> tuple[str, ...]:
    regions = {item.region_id: item for item in topology.regions}
    phases = set(topology.phase_ids)
    result: list[str] = []

    def visit(item_id: str) -> None:
        if item_id in phases:
            result.append(item_id)
            return
        for child_id in regions[item_id].child_ids:
            visit(child_id)

    visit(region_id)
    return tuple(result)


def _phase_topology_cost_contexts(
    topology: StructuralProjection,
    *,
    semantic_threads: int,
    actors: tuple[ActorAssignment, ...],
) -> dict[str, PhaseTopologyCostContext]:
    """Freeze only phase-local topology facts needed by cost components."""

    regions = {item.region_id: item for item in topology.regions}
    parent = {
        child_id: item.region_id
        for item in topology.regions
        for child_id in item.child_ids
    }
    actor_threads = {
        phase_id: (
            _HOPPER_WARPGROUP_THREADS
            if actor.execution_scope == "warpgroup"
            else semantic_threads
        )
        for actor in actors
        for phase_id in actor.phase_ids
    }
    if set(actor_threads) != set(topology.phase_ids):
        raise ValueError("phase-local thread context requires complete actor ownership")
    result: dict[str, PhaseTopologyCostContext] = {}
    for phase_id in topology.phase_ids:
        owner_region_id = parent.get(phase_id)
        while owner_region_id is not None and regions[owner_region_id].kind not in {
            "loop",
            "periodic_loop",
        }:
            owner_region_id = parent.get(owner_region_id)
        owner = (
            None
            if owner_region_id is None
            else (
                owner_region_id,
                _region_descendant_phases(topology, owner_region_id),
            )
        )
        if owner is None:
            stages: int | str = "not_applicable"
            owner_phases: tuple[str, ...] = ()
            evidence_ids: list[str] = []
        else:
            owner_phases = owner[1]
            capacities = tuple(
                item.capacity
                for item in topology.pipeline_buffers
                if item.acquire_phase_id in owner_phases
            )
            stages = max(capacities, default=1)
            evidence_ids = list(regions[owner[0]].evidence_ids)
            evidence_ids.extend(
                evidence_id
                for item in topology.pipeline_buffers
                if item.acquire_phase_id in owner_phases
                for evidence_id in item.evidence_ids
            )
        pattern: list[tuple[Any, ...]] = []
        for item in topology.dependencies:
            if item.source_phase_id == phase_id:
                pattern.append(
                    (
                        "out",
                        item.kind,
                        item.source_event,
                        item.target_event,
                        item.iteration_distance,
                    )
                )
                evidence_ids.extend(item.evidence_ids)
            if item.target_phase_id == phase_id:
                pattern.append(
                    (
                        "in",
                        item.kind,
                        item.source_event,
                        item.target_event,
                        item.iteration_distance,
                    )
                )
                evidence_ids.extend(item.evidence_ids)
        for item in topology.carries:
            if item.source_phase_id == phase_id:
                pattern.append(
                    ("carry_out", "carry", "done", "start", item.iteration_distance)
                )
                evidence_ids.extend(item.evidence_ids)
            if item.target_phase_id == phase_id:
                pattern.append(
                    ("carry_in", "carry", "done", "start", item.iteration_distance)
                )
                evidence_ids.extend(item.evidence_ids)
        pattern_counts: dict[tuple[Any, ...], int] = {}
        for item in pattern:
            pattern_counts[item] = pattern_counts.get(item, 0) + 1
        result[phase_id] = PhaseTopologyCostContext(
            phase_id=phase_id,
            semantic_threads=actor_threads[phase_id],
            pipeline_stages=stages,
            dependency_pattern=tuple(
                (*item, count) for item, count in sorted(pattern_counts.items())
            ),
            evidence_ids=tuple(dict.fromkeys(evidence_ids)),
        )
    return result


_TILESIGHT_REVISION = "48e4158459bee5df830ae4ab7dda541edaa3dc4d"


def _token(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_.-]+", ".", value).strip(".")
    if not result:
        raise ValueError("cannot form an official identifier from an empty token")
    return result


def _diagnostic(
    code: str,
    message: str,
    *,
    category: str = "unsupported",
    stage: str = "tilesight_static_assembly",
) -> Diagnostic:
    return Diagnostic(
        code=code,
        severity="error",
        message=message,
        category=category,
        stage=stage,
        boundary="adapter.lowering.assembler",
    )


@dataclass(frozen=True)
class _PreparedLowering:
    bundle: AnalysisPlanBundle | None
    semantic: KernelPlan
    facts: _Facts
    topology: StructuralProjection
    interpreted: tuple[InterpretedWork, ...]
    phase_work: dict[str, LogicalWorkSpec]
    phase_projections: dict[str, PhaseWorkProjection]
    operation_access_streams: dict[str, AccessStreamProjectionSet]
    multiplicity: MultiplicityLedger
    actors: tuple[ActorAssignment, ...]
    cost_bindings: tuple[CostBindingDescriptor, ...]
    resource_orders: tuple[ResourceOrderBinding, ...]
    release_bindings: tuple[PipelineReleaseBinding, ...]
    evidence: LoweringEvidence
    analysis: SemanticAnalysisReport
    parameter_bindings: tuple[tuple[str, Any], ...]
    multiplicity_complete: bool
    static_ready: bool


@dataclass(frozen=True)
class _LoopAssembly:
    kernel_ir: Any
    loop_name: str
    phases: tuple[Any, ...]


@dataclass(frozen=True)
class _AssembledTileSightProgram:
    request: LoweringRequestTemplate
    periodic: tuple[tuple[str, _LoopAssembly], ...]
    kernel_ir: Any | None
    region_ir: Any | None
    phases: tuple[Any, ...]
    selected_phase_ids: tuple[str, ...]
    actors: tuple[ActorAssignment, ...]
    cost_bindings: tuple[CostBindingDescriptor, ...]
    resource_orders: tuple[ResourceOrderBinding, ...]
    dependency_ids: tuple[str, ...]
    carry_ids: tuple[str, ...]
    pipeline_buffer_ids: tuple[str, ...]
    multiplicity_entry_ids: tuple[str, ...]
    phase_projection_records: tuple[PhaseProjection, ...]
    phase_work_records: tuple[tuple[str, LogicalWorkSpec], ...]
    operation_kinds: tuple[tuple[str, str], ...]
    region_records: tuple[RegionProjection, ...]
    dependency_records: tuple[DependencyProjection, ...]
    carry_records: tuple[CarryProjection, ...]
    pipeline_buffer_records: tuple[PipelineBufferProjection, ...]
    periodic_descriptor_records: tuple[PeriodicRegionDescriptor, ...]
    structure_fingerprint: str


@dataclass(frozen=True)
class _CostedTileSightProgram:
    """Package-private handoff from Stage 5 to the official-call Stage 6."""

    assembled: _AssembledTileSightProgram
    oracle: TileLangWorkloadCostOracle
    coverage: WorkCostCoverageReport
    cache_integration: Any


def _merge_evidence(
    topology: StructuralProjection, interpreted: tuple[InterpretedWork, ...]
) -> LoweringEvidence:
    records = list(topology.evidence.records)
    for item in interpreted:
        for facet in (item.compute, item.access, item.synchronization):
            if facet is None:
                continue
            records.extend(
                LoweringEvidenceRecord(
                    evidence_id=evidence.evidence_id,
                    kind=(
                        "logical_work_formula"
                        if facet.facet == "compute"
                        else f"{facet.facet}_work_formula"
                    ),
                    semantic_fact_ids=evidence.semantic_fact_ids,
                    proof=evidence.formula,
                    attributes={
                        "facet": facet.facet,
                        "operation_ids": evidence.operation_ids,
                        "unit": evidence.unit,
                        "proof_kind": evidence.proof_kind,
                        "parameter_bindings": evidence.parameter_bindings,
                    },
                )
                for evidence in facet.evidence
            )
    return LoweringEvidence(tuple(records))


def _prepare(
    plan: AnalysisPlanBundle | KernelPlan,
    *,
    parameter_bindings: tuple[tuple[str, Any], ...],
    registry: WorkComponentRegistry,
) -> _PreparedLowering:
    if type(plan) is AnalysisPlanBundle:
        bundle: AnalysisPlanBundle | None = plan
        semantic = plan.semantic
    elif type(plan) is KernelPlan:
        # Temporary compatibility boundary for repository-local Stage-4/6
        # tests and reproducers.  Production vNext entry points pass the full
        # bundle; cache projection is never enabled on this semantic-only path.
        bundle = None
        semantic = plan
    else:
        raise TypeError("lowering requires AnalysisPlanBundle or exact KernelPlan")
    facts = _Facts(semantic)
    topology = SemanticStructuralDeriver().derive(
        semantic=semantic, parameter_bindings=parameter_bindings
    )
    interpreter = TileLangSemanticInterpreter()
    domain_ownership = build_work_domain_ownership(semantic=semantic, topology=topology)
    interpreted = interpreter.interpret_all(
        facts=facts,
        domain_ownership=domain_ownership,
        parameter_bindings=parameter_bindings,
    )
    operation_access_streams = {
        operation.id: projection
        for operation in semantic.operations
        if (
            projection := project_direct_access_streams(
                operation=operation,
                facts=facts,
                domain_ownership=domain_ownership,
                parameter_bindings=parameter_bindings,
            )
        )
        is not None
    }
    phase_work, phase_diagnostics = project_phase_work(
        topology=topology, interpreted=interpreted
    )
    phase_projections = project_phase_work_projections(
        topology=topology, interpreted=interpreted, phase_work=phase_work
    )
    multiplicity = build_work_multiplicity(
        semantic=semantic,
        topology=topology,
        interpreted=interpreted,
        base=topology.multiplicity,
    )
    diagnostics = [
        *(item for work in interpreted for item in work.diagnostics),
        *phase_diagnostics,
        *topology.diagnostics,
    ]
    static_diagnostics: list[Diagnostic] = []
    semantic_status = "complete" if semantic.coverage_state == "complete" else "partial"
    work_status = join_status("work", (item.status for item in interpreted))
    unsupported_launch_topology = any(
        item.code == "DAG_MULTIPLE_LAUNCH_DOMAINS_UNSUPPORTED"
        for item in topology.diagnostics
    )
    if unsupported_launch_topology:
        work_status = "opaque"
        diagnostics.append(
            _diagnostic(
                "DAG_MULTIPLE_LAUNCH_WORKLOAD_UNASSEMBLED",
                "a multi-launch semantic topology cannot be assembled as one "
                "single-kernel TileSight workload",
                stage="work_interpret",
            )
        )

    multiplicity_issues: tuple[str, ...] = ()
    if (
        semantic_status == "complete"
        and work_status == "complete"
        and topology.status == "complete"
    ):
        multiplicity_issues = validate_work_multiplicity(
            semantic=semantic,
            topology=topology,
            interpreted=interpreted,
            ledger=multiplicity,
        )
        static_diagnostics.extend(
            _diagnostic("DAG_MULTIPLICITY_INCOMPLETE", item, stage="multiplicity")
            for item in multiplicity_issues
        )

    actors: tuple[ActorAssignment, ...] = ()
    bindings: tuple[CostBindingDescriptor, ...] = ()
    resource_orders: tuple[ResourceOrderBinding, ...] = ()
    release_bindings: tuple[PipelineReleaseBinding, ...] = ()
    if (
        semantic_status == "complete"
        and work_status == "complete"
        and topology.status == "complete"
        and set(phase_work) == set(topology.phase_ids)
    ):
        try:
            actors = DefaultModelingActorAssigner().assign(
                topology=topology, interpreted=interpreted
            )
        except ValueError as error:
            static_diagnostics.append(
                _diagnostic("DAG_ACTOR_ASSIGNMENT_INCOMPLETE", str(error))
            )
        try:
            if semantic.launch is None:
                raise ValueError("phase cost context requires semantic launch")
            topology_contexts = _phase_topology_cost_contexts(
                topology,
                semantic_threads=prod(semantic.launch.block),
                actors=actors,
            )
        except ValueError as error:
            topology_contexts = {}
            static_diagnostics.append(
                _diagnostic("DAG_COST_CONTEXT_INCOMPLETE", str(error))
            )
        selections = (
            tuple(
                registry.select(
                    projection=phase_projections[phase_id],
                    topology_context=topology_contexts[phase_id],
                )
                for phase_id in topology.phase_ids
            )
            if len(topology_contexts) == len(topology.phase_ids)
            else ()
        )
        diagnostics.extend(
            item for selection in selections for item in selection.diagnostics
        )
        bindings = tuple(
            selection.binding
            for selection in selections
            if selection.binding is not None
        )
        if len(bindings) == len(topology.phase_ids) and actors:
            try:
                resource_orders = DefaultResourceOrderBinder().bind(
                    topology=topology,
                    actors=actors,
                    cost_bindings=bindings,
                )
            except ValueError as error:
                static_diagnostics.append(
                    _diagnostic("DAG_RESOURCE_ORDER_INCOMPLETE", str(error))
                )
            requirements = tuple(
                item.release_requirement
                for item in topology.pipeline_buffers
                if item.release_requirement is not None
            )
            if resource_orders:
                try:
                    release_bindings, release_errors = resolve_pipeline_releases(
                        requirements=requirements,
                        phase_work_families={
                            phase_id: work.kind for phase_id, work in phase_work.items()
                        },
                        cost_bindings=bindings,
                        resource_orders=resource_orders,
                    )
                except ValueError as error:
                    release_bindings, release_errors = (), (str(error),)
                static_diagnostics.extend(
                    _diagnostic("DAG_PIPELINE_RELEASE_UNRESOLVED", item)
                    for item in release_errors
                )
                static_diagnostics.extend(
                    _diagnostic("DAG_PIPELINE_RELEASE_UNRESOLVED", item)
                    for item in validate_pipeline_release_bindings(
                        requirements=requirements, bindings=release_bindings
                    )
                )

    diagnostics.extend(static_diagnostics)
    static_ready = (
        semantic_status == "complete"
        and work_status == "complete"
        and topology.status == "complete"
        and set(phase_work) == set(topology.phase_ids)
        and len(bindings) == len(topology.phase_ids)
        and not validate_actor_assignments(
            phase_ids=topology.phase_ids, assignments=actors
        )
        and not validate_resource_orders(
            phase_ids=topology.phase_ids,
            cost_bindings=bindings,
            resource_orders=resource_orders,
        )
        and not static_diagnostics
    )

    evidence = _merge_evidence(topology, interpreted)
    analysis = SemanticAnalysisReport(
        semantic_status=semantic_status,
        work_status=work_status,
        topology_status=topology.status,
        interpreted_work=interpreted,
        topology_summary=TopologySummary(
            phase_ids=topology.phase_ids,
            region_ids=topology.region_ids,
            dependency_count=len(topology.dependencies),
            carry_count=len(topology.carries),
            pipeline_buffer_count=len(topology.pipeline_buffers),
            actor_count=len(actors),
            multiplicity_entry_count=len(multiplicity.entries),
        ),
        evidence=evidence,
        diagnostics=tuple(diagnostics),
    )
    return _PreparedLowering(
        bundle=bundle,
        semantic=semantic,
        facts=facts,
        topology=topology,
        interpreted=interpreted,
        phase_work=phase_work,
        phase_projections=phase_projections,
        operation_access_streams=operation_access_streams,
        multiplicity=multiplicity,
        actors=actors,
        cost_bindings=bindings,
        resource_orders=resource_orders,
        release_bindings=release_bindings,
        evidence=evidence,
        analysis=analysis,
        parameter_bindings=parameter_bindings,
        multiplicity_complete=not multiplicity_issues,
        static_ready=static_ready,
    )


def _dimension_provenance(
    values: tuple[int | str, ...],
    *,
    source_kind: str,
    source_id: str,
) -> tuple[DimensionProvenance, ...]:
    return tuple(
        DimensionProvenance(
            axis=index,
            source_kind=source_kind,
            source_ids=(source_id,),
        )
        for index, _value in enumerate(values)
    )


def _field_provenance(
    field: str,
    *,
    source_kind: str,
    source_ids: tuple[str, ...],
    rule_id: str | None = None,
    dimensions: tuple[DimensionProvenance, ...] = (),
) -> FieldProvenance:
    return FieldProvenance(
        field=field,
        source_kind=source_kind,
        source_ids=source_ids,
        rule_id=rule_id,
        dimensions=dimensions,
    )


def _periodic_launch(semantic: KernelPlan) -> LaunchModelBinding:
    launch = semantic.launch
    fields = (
        "name",
        "work_grid",
        "physical_grid",
        "threads",
        "cluster",
        "residency",
        "scheduler",
        "swizzle",
    )
    values: dict[str, Any] = {
        "name": "main",
        "work_grid": launch.grid,
        "physical_grid": launch.grid,
        "threads": prod(launch.block),
        "cluster": (1,),
        "residency": "auto",
        "scheduler": "adapter_periodic_container_v1",
        "swizzle": (),
    }
    provenance = tuple(
        _field_provenance(
            f"launch.{field}",
            source_kind="periodic_container_projection",
            source_ids=(launch.id,),
            dimensions=(
                _dimension_provenance(
                    values[field],
                    source_kind="periodic_container_projection",
                    source_id=launch.id,
                )
                if field in {"work_grid", "physical_grid", "cluster"}
                else ()
            ),
        )
        for field in fields
    )
    return LaunchModelBinding(**values, provenance=provenance)


def _swizzle_policy(
    semantic: KernelPlan,
) -> tuple[str, tuple[tuple[str, Any], ...], tuple[str, ...], str]:
    annotations = tuple(
        item
        for item in semantic.annotations
        if item.key == "threadblock_swizzle_pattern"
    )
    if not annotations:
        return (
            "tilelang_static_grid_v1",
            (),
            (semantic.launch.id,),
            "tilelang.launch.static_grid.v1",
        )
    if len(annotations) != 1:
        raise ValueError("multiple threadblock swizzle annotations are ambiguous")
    annotation = annotations[0]
    expressions = {item.id: item for item in semantic.expressions}
    if len(annotation.value_expr_ids) != 1:
        raise ValueError("swizzle annotation lacks one typed payload")
    root = expressions[annotation.value_expr_ids[0]]
    literals = tuple(expressions[item].literal for item in root.operand_ids)
    if (
        len(literals) != 2
        or type(literals[0]) is not str
        or not literals[0].startswith("rasterization2D")
        or type(literals[1]) is not int
        or literals[1] <= 0
    ):
        raise ValueError("unregistered threadblock swizzle payload")
    return (
        "tilelang_swizzle_v1",
        (("enabled", True), ("panel_size", literals[1])),
        (annotation.id, *annotation.value_expr_ids, *root.operand_ids),
        "tilelang.launch.rasterization2d.v1",
    )


def _native_launch(
    semantic: KernelPlan,
    occupancy: PhysicalOccupancyEvidence | None = None,
) -> LaunchModelBinding:
    launch = semantic.launch
    if any(
        type(item) is not int or item <= 0 for item in (*launch.grid, *launch.block)
    ):
        raise ValueError(
            "native launch requires concrete positive grid and block extents"
        )
    scheduler, swizzle, scheduler_sources, scheduler_rule = _swizzle_policy(semantic)
    cluster = launch.cluster if launch.cluster is not None else (1,)
    if any(type(item) is not int or item <= 0 for item in cluster):
        raise ValueError("native cluster dimensions must be concrete and positive")
    provenance = (
        _field_provenance(
            "launch.name",
            source_kind="model_policy",
            source_ids=("policy.launch.main.v1",),
        ),
        _field_provenance(
            "launch.work_grid",
            source_kind="semantic_fact",
            source_ids=(launch.id,),
            dimensions=_dimension_provenance(
                launch.grid, source_kind="semantic_extent", source_id=launch.id
            ),
        ),
        _field_provenance(
            "launch.physical_grid",
            source_kind="semantic_fact",
            source_ids=(launch.id,),
            dimensions=_dimension_provenance(
                launch.grid, source_kind="semantic_extent", source_id=launch.id
            ),
        ),
        _field_provenance(
            "launch.threads",
            source_kind="semantic_fact",
            source_ids=(launch.id,),
        ),
        _field_provenance(
            "launch.cluster",
            source_kind="semantic_fact",
            source_ids=(launch.id,),
            dimensions=tuple(
                DimensionProvenance(
                    axis=index,
                    source_kind=(
                        "semantic_extent"
                        if launch.cluster is not None
                        else "proved_identity_dimension"
                    ),
                    source_ids=(launch.id,),
                )
                for index, _value in enumerate(cluster)
            ),
        ),
        _field_provenance(
            "launch.residency",
            source_kind="physical_fact" if occupancy is not None else "model_policy",
            source_ids=(
                (occupancy.id,)
                if occupancy is not None
                else ("policy.launch.auto_residency.v1",)
            ),
        ),
        _field_provenance(
            "launch.scheduler",
            source_kind="registered_semantic_rule",
            source_ids=scheduler_sources,
            rule_id=scheduler_rule,
        ),
        _field_provenance(
            "launch.swizzle",
            source_kind="registered_semantic_rule",
            source_ids=scheduler_sources,
            rule_id=scheduler_rule,
        ),
    )
    return LaunchModelBinding(
        name="main",
        work_grid=launch.grid,
        physical_grid=launch.grid,
        threads=prod(launch.block),
        cluster=cluster,
        residency=(
            occupancy.resident_ctas_per_sm
            if occupancy is not None
            else "auto"
        ),
        scheduler=scheduler,
        swizzle=swizzle,
        provenance=provenance,
    )


def _native_execution(
    occupancy: PhysicalOccupancyEvidence | None = None,
) -> NativeExecutionBinding:
    resident_ctas = (
        None if occupancy is None else occupancy.resident_ctas_per_sm
    )
    values: dict[str, Any] = {
        "ii_mode": "periodic_best",
        "unroll_threshold": 4,
        "max_inline_iterations": 64,
        "max_finite_iterations": 4096,
        "cost_source": "phase_timing",
        "launch_name": "main",
        "launch_topology": LaunchTopologyBinding(
            kind="resident" if resident_ctas is not None and resident_ctas > 1 else "single"
        ),
        "multi_cta_policy": (
            "resource_bound"
            if resident_ctas is not None and resident_ctas > 1
            else "reject"
        ),
        "resident_schedule": None,
        "resident_ctas_per_sm": resident_ctas,
        "boundary_policy": "periodic_witness",
        "wave_policy": "native",
        "liveness_policy": "require_witness",
        "small_tile": None,
        "kernel_launch_s": 0.0,
        "host_dispatch_s": 0.0,
        "reject_proven_infeasible": True,
    }
    provenance = tuple(
        _field_provenance(
            f"native_execution.{name}",
            source_kind=(
                "explicit_kernel_duration_scope"
                if name in {"kernel_launch_s", "host_dispatch_s"}
                else "physical_fact"
                if occupancy is not None
                and name
                in {
                    "launch_topology",
                    "multi_cta_policy",
                    "resident_ctas_per_sm",
                }
                else "model_policy"
            ),
            source_ids=(
                (occupancy.id,)
                if occupancy is not None
                and name
                in {
                    "launch_topology",
                    "multi_cta_policy",
                    "resident_ctas_per_sm",
                }
                else (f"policy.native.{name}.v1",)
            ),
        )
        for name, value in values.items()
        if value is not None
    )
    return NativeExecutionBinding(**values, provenance=provenance)


def _request_templates(
    prepared: _PreparedLowering,
) -> tuple[LoweringRequestTemplate, ...]:
    topology = prepared.topology
    bindings = prepared.parameter_bindings
    occupancy = None
    overlay = None if prepared.bundle is None else prepared.bundle.physical_overlay
    if overlay is not None:
        resolved = tuple(
            item
            for item in overlay.occupancy
            if item.resident_ctas_per_sm is not None
        )
        if len(resolved) > 1:
            raise ValueError("multiple resolved occupancy facts are ambiguous")
        occupancy = resolved[0] if resolved else None
    result: list[LoweringRequestTemplate] = []
    if topology.periodic_descriptors:
        result.append(
            LoweringRequestTemplate(
                request_id="periodic.primary",
                scope="periodic_dag",
                numeric_scope=(
                    "homogeneous_persistent_steady_middle_ii_only"
                    if topology.persistent_work_unit_classes
                    else "semantic_loop_steady_ii"
                ),
                parameter_bindings=bindings,
                periodic_region_ids=tuple(
                    item.region_id for item in topology.periodic_descriptors
                ),
                launch_binding=_periodic_launch(prepared.semantic),
            )
        )
    for root_id in topology.native_root_region_ids:
        result.append(
            LoweringRequestTemplate(
                request_id="native.full_kernel",
                scope="full_native",
                numeric_scope="kernel_duration_no_host_dispatch",
                parameter_bindings=bindings,
                root_region_id=root_id,
                launch_binding=_native_launch(prepared.semantic, occupancy),
                native_execution=_native_execution(occupancy),
            )
        )
    return tuple(result)


def _region_phase_ids(topology: StructuralProjection, root_id: str) -> tuple[str, ...]:
    regions = {item.region_id: item for item in topology.regions}
    phases = set(topology.phase_ids)
    result: list[str] = []

    def visit(item_id: str) -> None:
        if item_id in phases:
            result.append(item_id)
            return
        for child_id in regions[item_id].child_ids:
            visit(child_id)

    visit(root_id)
    if len(result) != len(set(result)):
        raise ValueError(f"region {root_id!r} repeats a phase occurrence")
    return tuple(result)


def _selected_phase_ids(
    topology: StructuralProjection, request: LoweringRequestTemplate
) -> tuple[str, ...]:
    if request.scope == "full_native":
        assert request.root_region_id is not None
        return _region_phase_ids(topology, request.root_region_id)
    descriptors = {item.region_id: item for item in topology.periodic_descriptors}
    result: list[str] = []
    for region_id in request.periodic_region_ids:
        descriptor = descriptors.get(region_id)
        if descriptor is None:
            raise ValueError(f"unknown periodic region {region_id!r}")
        for phase_id in descriptor.phase_ids:
            if phase_id not in result:
                result.append(phase_id)
    return tuple(result)


def _filter_actors(
    actors: tuple[ActorAssignment, ...], selected: tuple[str, ...]
) -> tuple[ActorAssignment, ...]:
    selected_set = set(selected)
    result = tuple(
        ActorAssignment(
            actor_id=item.actor_id,
            role=item.role,
            phase_ids=tuple(phase for phase in item.phase_ids if phase in selected_set),
            sequence=tuple(phase for phase in item.sequence if phase in selected_set),
            execution_scope=item.execution_scope,
            hint_fact_ids=item.hint_fact_ids,
        )
        for item in actors
        if selected_set.intersection(item.phase_ids)
    )
    errors = validate_actor_assignments(phase_ids=selected, assignments=result)
    if errors:
        raise ValueError("; ".join(errors))
    return result


def _filter_bindings(
    bindings: tuple[CostBindingDescriptor, ...], selected: tuple[str, ...]
) -> tuple[CostBindingDescriptor, ...]:
    by_phase = {item.phase_id: item for item in bindings}
    return tuple(by_phase[item] for item in selected)


def _filter_resource_orders(
    orders: tuple[ResourceOrderBinding, ...],
    bindings: tuple[CostBindingDescriptor, ...],
    selected: tuple[str, ...],
) -> tuple[ResourceOrderBinding, ...]:
    selected_set = set(selected)
    result = tuple(
        ResourceOrderBinding(
            resource=item.resource,
            phase_ids=tuple(phase for phase in item.phase_ids if phase in selected_set),
            evidence_ids=item.evidence_ids,
        )
        for item in orders
        if selected_set.intersection(item.phase_ids)
    )
    errors = validate_resource_orders(
        phase_ids=selected,
        cost_bindings=bindings,
        resource_orders=result,
    )
    if errors:
        raise ValueError("; ".join(errors))
    return result


def _work(work: LogicalWorkSpec, binding: CostBindingDescriptor) -> Any:
    from tilesight.tilesight_new_api import Work

    attrs = dict(work.attrs)
    identity = {
        "tl.work.kind": work.kind,
        "tl.work.flops": work.flops,
        "tl.work.bytes": work.bytes,
    }
    binding_fields = dict(binding.calibration_key_fields)
    missing_identity = set(identity) - set(binding_fields)
    if missing_identity:
        raise ValueError(
            f"cost binding lacks Work identity fields {sorted(missing_identity)}"
        )
    for name, value in binding_fields.items():
        if not name.startswith("tl.work."):
            continue
        if name in identity:
            if identity[name] != value:
                raise ValueError(f"Work identity {name!r} disagrees with cost binding")
            continue
        if name in attrs and attrs[name] != value:
            raise ValueError(f"Work attr {name!r} disagrees with cost binding")
        attrs[name] = value
    return Work(kind=work.kind, flops=work.flops, bytes=work.bytes, attrs=attrs)


def _phase_cost_binding(
    prepared: _PreparedLowering, phase_id: str
) -> CostBindingDescriptor:
    matches = tuple(
        item for item in prepared.cost_bindings if item.phase_id == phase_id
    )
    if len(matches) != 1:
        raise ValueError(f"phase {phase_id!r} requires exactly one cost binding")
    return matches[0]


def _event(phase: Any, kind: str) -> Any:
    return phase.start if kind == "start" else phase.done


def _storage_scope(scope: str) -> str:
    """Map semantic storage spelling to a programmed TileSight endpoint."""

    return {
        "dynamic_shared": "shared",
        "fragment": "register",
        "local": "register",
        "scalar_state": "register",
    }.get(scope, scope)


def _loop_ssa_buffers(
    *,
    loop: Any,
    prepared: _PreparedLowering,
    phase_ids: tuple[str, ...],
) -> tuple[dict[str, tuple[tuple[Any, ...], tuple[Any, ...]]], dict[str, Any]]:
    """Materialize semantic storage as one-writer TileSight Buffer versions.

    Slot-family members are first canonicalized to their representative
    semantic storage.  Every phase write then creates a reaching-definition
    version.  Reads bind to the nearest preceding version (or an input version),
    while all versions share one alias group.  This preserves storage identity
    without violating TileSight's single-writer Buffer contract.
    """

    selected = set(phase_ids)
    phases = {item.phase_id: item for item in prepared.topology.phases}
    accesses = {item.id: item for item in prepared.semantic.accesses}
    semantic_buffers = {item.id: item for item in prepared.semantic.buffers}
    canonical: dict[str, str] = {item: item for item in semantic_buffers}

    for pipeline in prepared.topology.pipeline_buffers:
        members = (
            pipeline.buffer_fact_id,
            *pipeline.slot_buffer_fact_ids,
        )
        representative = pipeline.buffer_fact_id
        for member in members:
            canonical[member] = representative

    def storage_ids(access_ids: tuple[str, ...], *, write: bool) -> tuple[str, ...]:
        allowed = {"write", "read_write", "atomic"} if write else {"read", "read_write"}
        return tuple(
            dict.fromkeys(
                canonical[accesses[item].buffer_id]
                for item in access_ids
                if accesses[item].access_kind in allowed
            )
        )

    reads_by_phase = {
        phase_id: storage_ids(phases[phase_id].read_access_ids, write=False)
        for phase_id in phase_ids
    }
    writes_by_phase = {
        phase_id: storage_ids(phases[phase_id].write_access_ids, write=True)
        for phase_id in phase_ids
    }
    writer_positions: dict[str, list[int]] = {}
    for position, phase_id in enumerate(phase_ids):
        for buffer_id in writes_by_phase[phase_id]:
            writer_positions.setdefault(buffer_id, []).append(position)

    pipeline_by_storage: dict[str, Any] = {}
    for pipeline in prepared.topology.pipeline_buffers:
        if pipeline.acquire_phase_id not in selected:
            continue
        buffer_id = canonical[pipeline.buffer_fact_id]
        previous = pipeline_by_storage.setdefault(buffer_id, pipeline)
        if previous.pipeline_id != pipeline.pipeline_id:
            raise ValueError(
                f"semantic storage {buffer_id!r} has multiple pipeline owners"
            )

    input_buffers: dict[str, Any] = {}
    version_buffers: dict[tuple[str, int], Any] = {}
    required = set(writer_positions)
    required.update(item for values in reads_by_phase.values() for item in values)
    for buffer_id in sorted(required):
        fact = semantic_buffers[buffer_id]
        alias_group = _token(buffer_id)
        positions = writer_positions.get(buffer_id, [])
        needs_input = fact.role == "input" or any(
            not any(writer < reader for writer in positions)
            for reader, phase_id in enumerate(phase_ids)
            if buffer_id in reads_by_phase[phase_id]
        )
        if needs_input:
            input_buffers[buffer_id] = loop.buffer(
                f"{alias_group}.input",
                scope=_storage_scope(fact.scope),
                shape=fact.shape,
                dtype=fact.dtype,
                execution_scope="cta",
                alias_group=alias_group,
            )
        for version, writer in enumerate(positions):
            pipeline = pipeline_by_storage.get(buffer_id)
            slots = (
                pipeline.capacity
                if pipeline is not None
                and phase_ids[writer] == pipeline.acquire_phase_id
                else 1
            )
            version_buffers[(buffer_id, writer)] = loop.buffer(
                f"{alias_group}.v{version}",
                scope=_storage_scope(fact.scope),
                shape=fact.shape,
                dtype=fact.dtype,
                slots=slots,
                execution_scope="cta",
                alias_group=alias_group,
            )

    io: dict[str, tuple[tuple[Any, ...], tuple[Any, ...]]] = {}
    for position, phase_id in enumerate(phase_ids):
        read_values: list[Any] = []
        for buffer_id in reads_by_phase[phase_id]:
            reaching = tuple(
                writer
                for writer in writer_positions.get(buffer_id, ())
                if writer < position
            )
            if reaching:
                read_values.append(version_buffers[(buffer_id, reaching[-1])])
            else:
                read_values.append(input_buffers[buffer_id])
        write_values = tuple(
            version_buffers[(buffer_id, position)]
            for buffer_id in writes_by_phase[phase_id]
        )
        io[phase_id] = (tuple(read_values), write_values)

    pipeline_buffers: dict[str, Any] = {}
    for buffer_id, pipeline in pipeline_by_storage.items():
        position = phase_ids.index(pipeline.acquire_phase_id)
        try:
            pipeline_buffers[pipeline.pipeline_id] = version_buffers[
                (buffer_id, position)
            ]
        except KeyError as error:
            raise ValueError(
                f"pipeline producer {pipeline.acquire_phase_id!r} does not write "
                f"semantic storage {buffer_id!r}"
            ) from error
    return io, pipeline_buffers


def _assemble_loop(
    *,
    prepared: _PreparedLowering,
    request: LoweringRequestTemplate,
    loop_name: str,
    phase_ids: tuple[str, ...],
    iterations: int | str,
    stages: int | None,
    kernel_name: str,
) -> _LoopAssembly:
    from tilesight.tilesight_new_api import ExecutionDomain, Kernel

    launch_binding = request.launch_binding
    if launch_binding is None:
        raise ValueError("static assembly requires a launch binding")
    kernel = Kernel(kernel_name, params={"adapter_schema": "semantic-lowering/v1"})
    with kernel.launch(
        work_grid=launch_binding.work_grid,
        physical_grid=launch_binding.physical_grid,
        threads=launch_binding.threads,
        cluster=launch_binding.cluster,
        residency=launch_binding.residency,
        scheduler=launch_binding.scheduler,
        swizzle=dict(launch_binding.swizzle or ()),
        name=launch_binding.name,
    ) as launch:
        loop = launch.periodic(loop_name, iterations=iterations, stages=stages)
        selected_actors = _filter_actors(prepared.actors, phase_ids)
        actor_builders = {
            item.actor_id: loop.actor(
                item.actor_id,
                execution_scope=item.execution_scope,
                execution_domain=ExecutionDomain(
                    scope=item.execution_scope,
                    instances_per_cta=1,
                    members_per_instance=1,
                    provenance="semantic_modeling_actor",
                ),
            )
            for item in selected_actors
        }
        owner_by_phase = {
            phase_id: item.actor_id
            for item in selected_actors
            for phase_id in item.phase_ids
        }
        phase_io, pipeline_buffers = _loop_ssa_buffers(
            loop=loop, prepared=prepared, phase_ids=phase_ids
        )
        phases = {
            phase_id: actor_builders[owner_by_phase[phase_id]].phase(
                phase_id,
                work=_work(
                    prepared.phase_work[phase_id],
                    _phase_cost_binding(prepared, phase_id),
                ),
                timing=None,
                reads=phase_io[phase_id][0],
                writes=phase_io[phase_id][1],
            )
            for phase_id in phase_ids
        }
        for actor in selected_actors:
            actor_builders[actor.actor_id].sequence(
                *(phases[item].at(0) for item in actor.sequence), order="issue"
            )
        selected_set = set(phase_ids)
        for order in _filter_resource_orders(
            prepared.resource_orders,
            _filter_bindings(prepared.cost_bindings, phase_ids),
            phase_ids,
        ):
            loop.resource_sequence(
                order.resource, *(phases[item].at(0) for item in order.phase_ids)
            )
        for dependency in prepared.topology.dependencies:
            if {
                dependency.source_phase_id,
                dependency.target_phase_id,
            }.issubset(selected_set):
                if dependency.kind == "raw":
                    if dependency.iteration_distance != 0:
                        raise ValueError(
                            "loop-carried RAW must be represented by StateCarry"
                        )
                    # The one-writer SSA Buffer is the sole authority for
                    # same-iteration RAW.  TileSight derives writer.done ->
                    # reader.start during lowering; adding loop.after here
                    # would duplicate the same semantic constraint.
                    continue
                loop.after(
                    _event(phases[dependency.source_phase_id], dependency.source_event),
                    _event(phases[dependency.target_phase_id], dependency.target_event),
                    distance=dependency.iteration_distance,
                    name=dependency.dependency_id,
                )
        states: dict[str, Any] = {}
        for carry in prepared.topology.carries:
            if {carry.source_phase_id, carry.target_phase_id}.issubset(selected_set):
                state = states.get(carry.state_id)
                if state is None:
                    state = loop.state(carry.state_id)
                    states[carry.state_id] = state
                loop.carry(
                    state,
                    source=phases[carry.source_phase_id].done,
                    target=phases[carry.target_phase_id].start,
                    distance=carry.iteration_distance,
                )
        release_by_pipeline = {
            item.pipeline_id: item for item in prepared.release_bindings
        }
        for pipeline in prepared.topology.pipeline_buffers:
            release_id = (
                pipeline.release_phase_id
                if pipeline.release_phase_id is not None
                else release_by_pipeline[pipeline.pipeline_id].release_phase_id
            )
            if {pipeline.acquire_phase_id, release_id}.issubset(selected_set):
                loop.pipeline_buffer(
                    pipeline_buffers[pipeline.pipeline_id],
                    acquire=phases[pipeline.acquire_phase_id].start,
                    release=phases[release_id].done,
                    capacity=pipeline.capacity,
                )
    kernel_ir = kernel.build()
    phase_values = tuple(phases[item] for item in phase_ids)
    errors = validate_production_phases(
        phases=phase_values, expected_phase_ids=phase_ids
    )
    if errors:
        raise ValueError("; ".join(errors))
    return _LoopAssembly(kernel_ir, loop_name, phase_values)


def _lower_region(
    *,
    topology: StructuralProjection,
    item_id: str,
    phases: dict[str, Any],
    loop_names: dict[str, str],
) -> Any:
    from tilesight.tilesight_new_api import (
        LoopRegion,
        PeriodicAxisIR,
        PhaseRegion,
        SequenceRegion,
    )

    if item_id in phases:
        return PhaseRegion(phases[item_id], label=item_id)
    regions = {item.region_id: item for item in topology.regions}
    region = regions[item_id]
    children = tuple(
        _lower_region(
            topology=topology,
            item_id=child,
            phases=phases,
            loop_names=loop_names,
        )
        for child in region.child_ids
    )
    body = SequenceRegion(f"{region.region_id}.body", children)
    if region.kind in {"loop", "periodic_loop"}:
        if region.trip_count is None:
            raise ValueError(f"region {region.region_id!r} lacks a concrete trip count")
        axis = None
        if region.kind == "periodic_loop" and region.trip_count > 1:
            loop_name = loop_names.get(region.region_id)
            if loop_name is None:
                raise ValueError("periodic RegionIR has no matching PeriodicLoopIR")
            axis = PeriodicAxisIR(
                loop_name=loop_name,
                ii_mode="inherit",
                summary_policy="auto",
            )
        return LoopRegion(
            region.region_id,
            trip_count=region.trip_count,
            body=body,
            periodic_axis=axis,
        )
    return SequenceRegion(region.region_id, children)


def _assemble_periodic(
    prepared: _PreparedLowering, request: LoweringRequestTemplate
) -> tuple[tuple[str, _LoopAssembly], ...]:
    descriptors = {
        item.region_id: item for item in prepared.topology.periodic_descriptors
    }
    result: list[tuple[str, _LoopAssembly]] = []
    for region_id in request.periodic_region_ids:
        descriptor = descriptors[region_id]
        capacities = tuple(
            item.capacity
            for item in prepared.topology.pipeline_buffers
            if item.acquire_phase_id in descriptor.phase_ids
        )
        result.append(
            (
                region_id,
                _assemble_loop(
                    prepared=prepared,
                    request=request,
                    loop_name=descriptor.tilesight_loop_name,
                    phase_ids=descriptor.phase_ids,
                    iterations=descriptor.iteration_semantics,
                    stages=max(capacities, default=None),
                    kernel_name=f"{_token(prepared.semantic.kernel_id)}.{_token(region_id)}",
                ),
            )
        )
    return tuple(result)


def _flatten_periodic_phases(
    periodic: tuple[tuple[str, _LoopAssembly], ...],
) -> tuple[Any, ...]:
    """Return the phases consumed by every loop in one periodic request."""

    return tuple(
        phase for _region_id, assembly in periodic for phase in assembly.phases
    )


def _unique_cost_coverage_phases(
    assembled: _AssembledTileSightProgram,
) -> tuple[Any, ...]:
    """Return one representative object for every selected semantic phase.

    A persistent request may evaluate several iteration classes.  Each class
    owns a separate official loop but intentionally reuses the same semantic
    phase IDs.  Stage-5 coverage proves that each distinct phase has a cost
    model; it must not confuse repeated class evaluation with duplicate phase
    ownership.  Stage 6 still lowers every loop and audits every context.
    """

    by_name: dict[str, Any] = {}
    for phase in assembled.phases:
        by_name.setdefault(phase.name, phase)
    if set(by_name) != set(assembled.selected_phase_ids):
        raise ValueError(
            "cost coverage representatives differ from selected semantic phases"
        )
    return tuple(by_name[phase_id] for phase_id in assembled.selected_phase_ids)


def _assemble_native(
    prepared: _PreparedLowering, request: LoweringRequestTemplate
) -> tuple[Any, Any, tuple[Any, ...]]:
    from tilesight.tilesight_new_api import Kernel

    assert request.root_region_id is not None
    launch_binding = request.launch_binding
    if launch_binding is None:
        raise ValueError("native assembly requires launch binding")
    selected = _region_phase_ids(prepared.topology, request.root_region_id)
    regions = {item.region_id: item for item in prepared.topology.regions}
    root = regions[request.root_region_id]
    owner_regions = tuple(regions[item] for item in root.child_ids)
    owner_phase_ids = tuple(
        _region_phase_ids(prepared.topology, item.region_id) for item in owner_regions
    )
    flattened = tuple(phase for values in owner_phase_ids for phase in values)
    if flattened != selected or len(flattened) != len(set(flattened)):
        raise ValueError(
            "native root children must be an ordered disjoint phase partition"
        )
    kernel = Kernel(
        f"{_token(prepared.semantic.kernel_id)}.native",
        params={"adapter_schema": "semantic-lowering/v1"},
    )
    phase_values: dict[str, Any] = {}
    loop_names: dict[str, str] = {}
    with kernel.launch(
        work_grid=launch_binding.work_grid,
        physical_grid=launch_binding.physical_grid,
        threads=launch_binding.threads,
        cluster=launch_binding.cluster,
        residency=launch_binding.residency,
        scheduler=launch_binding.scheduler,
        swizzle=dict(launch_binding.swizzle or ()),
        name=launch_binding.name,
    ) as launch:
        for index, (region, owned) in enumerate(
            zip(owner_regions, owner_phase_ids, strict=True)
        ):
            loop_name = next(
                (
                    item.tilesight_loop_name
                    for item in prepared.topology.periodic_descriptors
                    if item.region_id == region.region_id
                ),
                f"native_owner_{index}",
            )
            if region.kind in {"loop", "periodic_loop"}:
                loop_names[region.region_id] = loop_name
            iterations = (
                region.trip_count if region.kind in {"loop", "periodic_loop"} else 1
            )
            if iterations is None:
                raise ValueError(
                    f"native owner region {region.region_id!r} lacks trip count"
                )
            loop = launch.periodic(
                loop_name,
                iterations=iterations,
                stages=max(
                    (
                        item.capacity
                        for item in prepared.topology.pipeline_buffers
                        if item.acquire_phase_id in owned
                    ),
                    default=None,
                ),
            )
            selected_actors = _filter_actors(prepared.actors, owned)
            from tilesight.tilesight_new_api import ExecutionDomain

            actor_builders = {
                item.actor_id: loop.actor(
                    item.actor_id,
                    execution_scope=item.execution_scope,
                    execution_domain=ExecutionDomain(
                        scope=item.execution_scope,
                        provenance="semantic_modeling_actor",
                    ),
                )
                for item in selected_actors
            }
            owner_by_phase = {
                phase_id: item.actor_id
                for item in selected_actors
                for phase_id in item.phase_ids
            }
            phase_io, pipeline_buffers = _loop_ssa_buffers(
                loop=loop, prepared=prepared, phase_ids=owned
            )
            for phase_id in owned:
                phase_values[phase_id] = actor_builders[owner_by_phase[phase_id]].phase(
                    phase_id,
                    work=_work(
                        prepared.phase_work[phase_id],
                        _phase_cost_binding(prepared, phase_id),
                    ),
                    timing=None,
                    reads=phase_io[phase_id][0],
                    writes=phase_io[phase_id][1],
                )
            for actor in selected_actors:
                actor_builders[actor.actor_id].sequence(
                    *(phase_values[item].at(0) for item in actor.sequence),
                    order="issue",
                )
            loop_bindings = _filter_bindings(prepared.cost_bindings, owned)
            for order in _filter_resource_orders(
                prepared.resource_orders, loop_bindings, owned
            ):
                loop.resource_sequence(
                    order.resource,
                    *(phase_values[item].at(0) for item in order.phase_ids),
                )
            owned_set = set(owned)
            for dependency in prepared.topology.dependencies:
                if {
                    dependency.source_phase_id,
                    dependency.target_phase_id,
                }.issubset(owned_set):
                    if dependency.kind == "raw":
                        if dependency.iteration_distance != 0:
                            raise ValueError(
                                "loop-carried RAW must be represented by StateCarry"
                            )
                        continue
                    loop.after(
                        _event(
                            phase_values[dependency.source_phase_id],
                            dependency.source_event,
                        ),
                        _event(
                            phase_values[dependency.target_phase_id],
                            dependency.target_event,
                        ),
                        distance=dependency.iteration_distance,
                        name=dependency.dependency_id,
                    )
            states: dict[str, Any] = {}
            for carry in prepared.topology.carries:
                if {carry.source_phase_id, carry.target_phase_id}.issubset(owned_set):
                    state = states.get(carry.state_id)
                    if state is None:
                        state = loop.state(carry.state_id)
                        states[carry.state_id] = state
                    loop.carry(
                        state,
                        source=phase_values[carry.source_phase_id].done,
                        target=phase_values[carry.target_phase_id].start,
                        distance=carry.iteration_distance,
                    )
            release_by_pipeline = {
                item.pipeline_id: item for item in prepared.release_bindings
            }
            for pipeline in prepared.topology.pipeline_buffers:
                release_id = (
                    pipeline.release_phase_id
                    if pipeline.release_phase_id is not None
                    else release_by_pipeline[pipeline.pipeline_id].release_phase_id
                )
                if {pipeline.acquire_phase_id, release_id}.issubset(owned_set):
                    loop.pipeline_buffer(
                        pipeline_buffers[pipeline.pipeline_id],
                        acquire=phase_values[pipeline.acquire_phase_id].start,
                        release=phase_values[release_id].done,
                        capacity=pipeline.capacity,
                    )
    kernel_ir = kernel.build()
    if set(phase_values) != set(selected):
        raise ValueError("native official owners do not cover every selected phase")
    ordered_phases = tuple(phase_values[item] for item in selected)
    errors = validate_production_phases(
        phases=ordered_phases, expected_phase_ids=selected
    )
    if errors:
        raise ValueError("; ".join(errors))
    region_ir = _lower_region(
        topology=prepared.topology,
        item_id=request.root_region_id,
        phases=phase_values,
        loop_names=loop_names,
    )
    return kernel_ir, region_ir, ordered_phases


def _canonical_structure(value: Any) -> Any:
    """Project private/official assembly into a deterministic timing-free tree."""

    if is_dataclass(value):
        return (
            type(value).__module__,
            type(value).__qualname__,
            tuple(
                (item.name, _canonical_structure(getattr(value, item.name)))
                for item in fields(value)
                if item.name != "timing"
            ),
        )
    if isinstance(value, Mapping):
        return tuple(
            (str(key), _canonical_structure(item))
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        )
    if isinstance(value, (tuple, list)):
        return tuple(_canonical_structure(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_canonical_structure(item) for item in value), key=repr))
    if value is None or type(value) in {str, int, float, bool}:
        return value
    if isinstance(value, Enum):
        return (
            type(value).__module__,
            type(value).__qualname__,
            _canonical_structure(value.value),
        )
    raise TypeError(
        f"unsupported fingerprint node {type(value).__module__}."
        f"{type(value).__qualname__}"
    )


def _structure_fingerprint(*values: Any) -> str:
    payload = _canonical_structure(values)
    return sha256(repr(payload).encode("utf-8")).hexdigest()


def _selected_region_records(
    topology: StructuralProjection, selected_phase_ids: tuple[str, ...]
) -> tuple[RegionProjection, ...]:
    """Return the minimal region closure that owns the selected phases."""

    selected: set[str] = set(selected_phase_ids)
    kept: set[str] = set()
    changed = True
    while changed:
        changed = False
        for region in topology.regions:
            if region.region_id in kept:
                continue
            if any(child in selected or child in kept for child in region.child_ids):
                kept.add(region.region_id)
                changed = True
    allowed = selected | kept
    return tuple(
        replace(
            region,
            child_ids=tuple(child for child in region.child_ids if child in allowed),
        )
        for region in topology.regions
        if region.region_id in kept
    )


def _assembled_data_fields(
    prepared: _PreparedLowering,
    selected: tuple[str, ...],
    dependencies: tuple[DependencyProjection, ...],
    carries: tuple[CarryProjection, ...],
    pipelines: tuple[PipelineBufferProjection, ...],
) -> dict[str, Any]:
    selected_set = set(selected)
    phase_records = tuple(
        item for item in prepared.topology.phases if item.phase_id in selected_set
    )
    operation_ids = {
        operation_id
        for phase in phase_records
        for operation_id in phase.operation_ids
    }
    operation_kinds = tuple(
        sorted(
            (item.id, item.kind)
            for item in prepared.semantic.operations
            if item.id in operation_ids
        )
    )
    release_by_pipeline = {
        item.pipeline_id: item.release_phase_id for item in prepared.release_bindings
    }
    resolved_pipelines = tuple(
        item
        if item.release_phase_id is not None
        else replace(
            item,
            release_phase_id=release_by_pipeline[item.pipeline_id],
            release_candidate_phase_ids=(release_by_pipeline[item.pipeline_id],),
            release_policy="proved_last_consumer",
            release_requirement=None,
        )
        for item in pipelines
    )
    return {
        "phase_projection_records": phase_records,
        "phase_work_records": tuple(
            (phase_id, prepared.phase_work[phase_id]) for phase_id in selected
        ),
        "operation_kinds": operation_kinds,
        "region_records": _selected_region_records(prepared.topology, selected),
        "dependency_records": dependencies,
        "carry_records": carries,
        "pipeline_buffer_records": resolved_pipelines,
        "periodic_descriptor_records": tuple(
            item
            for item in prepared.topology.periodic_descriptors
            if set(item.phase_ids).issubset(selected_set)
        ),
    }


def _assemble(
    prepared: _PreparedLowering, request: LoweringRequestTemplate
) -> _AssembledTileSightProgram:
    selected = _selected_phase_ids(prepared.topology, request)
    actors = _filter_actors(prepared.actors, selected)
    bindings = _filter_bindings(prepared.cost_bindings, selected)
    orders = _filter_resource_orders(prepared.resource_orders, bindings, selected)
    selected_set = set(selected)
    dependency_ids = tuple(
        item.dependency_id
        for item in prepared.topology.dependencies
        if {item.source_phase_id, item.target_phase_id}.issubset(selected_set)
    )
    carry_ids = tuple(
        item.carry_id
        for item in prepared.topology.carries
        if {item.source_phase_id, item.target_phase_id}.issubset(selected_set)
    )
    release_by_pipeline = {
        item.pipeline_id: item.release_phase_id for item in prepared.release_bindings
    }
    pipeline_ids = tuple(
        item.pipeline_id
        for item in prepared.topology.pipeline_buffers
        if item.acquire_phase_id in selected_set
        and (
            item.release_phase_id
            if item.release_phase_id is not None
            else release_by_pipeline.get(item.pipeline_id)
        )
        in selected_set
    )
    multiplicity_ids = tuple(item.entry_id for item in prepared.multiplicity.entries)
    selected_dependencies = tuple(
        item
        for item in prepared.topology.dependencies
        if item.dependency_id in dependency_ids
    )
    selected_carries = tuple(
        item for item in prepared.topology.carries if item.carry_id in carry_ids
    )
    selected_pipelines = tuple(
        item
        for item in prepared.topology.pipeline_buffers
        if item.pipeline_id in pipeline_ids
    )
    data_fields = _assembled_data_fields(
        prepared,
        selected,
        selected_dependencies,
        selected_carries,
        selected_pipelines,
    )
    if request.scope == "periodic_dag":
        periodic = _assemble_periodic(prepared, request)
        phases = _flatten_periodic_phases(periodic)
        fingerprint = _structure_fingerprint(
            request,
            tuple((region_id, item.kernel_ir) for region_id, item in periodic),
            phases,
            selected_dependencies,
            selected_carries,
            selected_pipelines,
            prepared.release_bindings,
            prepared.multiplicity.entries,
            actors,
            bindings,
            orders,
        )
        return _AssembledTileSightProgram(
            request=request,
            periodic=periodic,
            kernel_ir=None,
            region_ir=None,
            phases=phases,
            selected_phase_ids=selected,
            actors=actors,
            cost_bindings=bindings,
            resource_orders=orders,
            dependency_ids=dependency_ids,
            carry_ids=carry_ids,
            pipeline_buffer_ids=pipeline_ids,
            multiplicity_entry_ids=multiplicity_ids,
            **data_fields,
            structure_fingerprint=fingerprint,
        )
    kernel_ir, region_ir, phases = _assemble_native(prepared, request)
    fingerprint = _structure_fingerprint(
        request,
        kernel_ir,
        region_ir,
        phases,
        selected_dependencies,
        selected_carries,
        selected_pipelines,
        prepared.release_bindings,
        prepared.multiplicity.entries,
        actors,
        bindings,
        orders,
    )
    return _AssembledTileSightProgram(
        request=request,
        periodic=(),
        kernel_ir=kernel_ir,
        region_ir=region_ir,
        phases=phases,
        selected_phase_ids=selected,
        actors=actors,
        cost_bindings=bindings,
        resource_orders=orders,
        dependency_ids=dependency_ids,
        carry_ids=carry_ids,
        pipeline_buffer_ids=pipeline_ids,
        multiplicity_entry_ids=multiplicity_ids,
        **data_fields,
        structure_fingerprint=fingerprint,
    )


class _StructuralProbeOracle:
    """Gate-only positive sentinel oracle; its results are never published."""

    def __init__(self, bindings: tuple[CostBindingDescriptor, ...]) -> None:
        self._by_phase = {item.phase_id: item for item in bindings}

    def resolve(self, phase: Any) -> Any:
        from tilesight.tilesight_new_api import ResourceTiming, Timing

        binding = self._by_phase[phase.name]
        latency = 1e-9
        service = latency / len(binding.logical_resources)
        return Timing(
            latency=latency,
            resources=tuple(
                ResourceTiming(resource=item, service_time=service)
                for item in binding.logical_resources
            ),
        )


def _native_options(binding: NativeExecutionBinding) -> Any:
    from tilesight.tilesight_new_api import LaunchTopology, NativeModelOptions

    topology = binding.launch_topology
    assert topology is not None
    official_topology = LaunchTopology(
        kind=topology.kind,
        cluster_size=topology.cluster_size,
        tma_multicast=topology.tma_multicast,
        operand_plan=topology.operand_plan,
        peer_smem_resources=topology.peer_smem_resources,
        cluster_barrier_s=topology.cluster_barrier_s,
        cluster_issue_s=topology.cluster_issue_s,
    )
    return NativeModelOptions(
        ii_mode=binding.ii_mode,
        unroll_threshold=binding.unroll_threshold,
        max_inline_iterations=binding.max_inline_iterations,
        max_finite_iterations=binding.max_finite_iterations,
        cost_source=binding.cost_source,
        launch_name=binding.launch_name,
        boundary_policy=binding.boundary_policy,
        wave_policy=binding.wave_policy,
        launch_topology=official_topology,
        resident_ctas_per_sm=binding.resident_ctas_per_sm,
        multi_cta_policy=binding.multi_cta_policy,
        liveness_policy=binding.liveness_policy,
        kernel_launch_s=binding.kernel_launch_s,
        host_dispatch_s=binding.host_dispatch_s,
        reject_proven_infeasible=binding.reject_proven_infeasible,
    )


def _probe(
    assembled: _AssembledTileSightProgram,
    *,
    arch: Any,
    tilesight_revision: str,
) -> StructuralProbeReceipt:
    oracle = _StructuralProbeOracle(assembled.cost_bindings)
    if assembled.request.scope == "periodic_dag":
        for _region_id, item in assembled.periodic:
            item.kernel_ir.lower_periodic(item.loop_name, oracle=oracle)
        api = "KernelIR.lower_periodic"
    else:
        from tilesight.tilesight_new_api import KernelIR
        from tilesight.tilesight_new_api.regions import is_region

        if arch is None:
            raise ValueError("full-native structural probe requires an architecture")
        assert assembled.kernel_ir is not None and assembled.region_ir is not None
        assert assembled.request.native_execution is not None
        if not isinstance(assembled.kernel_ir, KernelIR) or not is_region(
            assembled.region_ir
        ):
            raise TypeError("full-native assembly did not produce official TileSight IR")
        # Readiness certifies static assembly, not achievable latency.  Calling
        # model_native here performs the same schedule search again before the
        # cost-bearing producer and can take minutes for large finite regions.
        # The sole model_native call is therefore deferred to Stage 6.
        api = "model_native.deferred_to_numeric"
    return StructuralProbeReceipt(
        scope=assembled.request.scope,
        official_api=api,
        tilesight_revision=tilesight_revision,
        structure_fingerprint=assembled.structure_fingerprint,
        phase_count=len(assembled.selected_phase_ids),
        status=PROBE_BY_SCOPE[assembled.request.scope],
    )


def _readiness_facts(
    prepared: _PreparedLowering,
    assembled: _AssembledTileSightProgram,
    receipt: StructuralProbeReceipt,
) -> ReadinessFacts:
    calibration = tuple(
        CalibrationRequirement(
            phase_id=item.phase_id,
            component_id=item.component_id,
            calibration_key_fields=item.calibration_key_fields,
            logical_resources=item.logical_resources,
            context_fields=item.context_fields,
            conflict_policy=item.conflict_policy,
            composition_policy=item.composition_policy,
        )
        for item in assembled.cost_bindings
    )
    summary = NonExecutableIRSummary(
        scope=assembled.request.scope,
        kernel_name=prepared.semantic.kernel_id,
        selected_region_ids=(
            assembled.request.periodic_region_ids
            if assembled.request.scope == "periodic_dag"
            else (assembled.request.root_region_id,)
        ),
        phase_count=len(assembled.selected_phase_ids),
        actor_count=len(assembled.actors),
        dependency_count=len(assembled.dependency_ids),
        carry_count=len(assembled.carry_ids),
        pipeline_buffer_count=len(assembled.pipeline_buffer_ids),
        resource_sequence_count=len(assembled.resource_orders),
        multiplicity_entry_count=len(assembled.multiplicity_entry_ids),
        structure_fingerprint=assembled.structure_fingerprint,
    )
    return ReadinessFacts(
        semantic_status=prepared.analysis.semantic_status,
        work_status=prepared.analysis.work_status,
        topology_status=prepared.analysis.topology_status,
        phase_partition_complete=True,
        dependencies_complete=True,
        carries_complete=True,
        pipeline_complete=True,
        actors_complete=True,
        resource_declarations_complete=True,
        resource_orders_complete=True,
        multiplicity_complete=prepared.multiplicity_complete,
        component_selection_complete=True,
        calibration_key_skeleton_complete=True,
        context_requirements_complete=True,
        production_timing_absent=True,
        static_assembly_status="passed",
        official_probe_status=receipt.status,
        request_template=assembled.request,
        selected_region_ids=summary.selected_region_ids,
        selected_phase_ids=assembled.selected_phase_ids,
        actor_assignments=assembled.actors,
        cost_bindings=assembled.cost_bindings,
        resource_orders=assembled.resource_orders,
        dependency_ids=assembled.dependency_ids,
        carry_ids=assembled.carry_ids,
        pipeline_buffer_ids=assembled.pipeline_buffer_ids,
        multiplicity_entry_ids=assembled.multiplicity_entry_ids,
        calibration_requirements=calibration,
        non_executable_summary=summary,
        probe_receipt=receipt,
        evidence=prepared.evidence,
    )


def _not_ready_suite(
    *, case_id: str, prepared: _PreparedLowering
) -> TileSightReadinessSuite:
    blockers = tuple(prepared.analysis.diagnostics) or (
        _diagnostic(
            "DAG_READINESS_NO_REQUEST",
            "semantic analysis did not produce a complete TileSight request",
        ),
    )
    request_id = "lowering.unresolved"
    report = TileSightReadinessReport(
        request_id=request_id,
        readiness="not_ready",
        request_template=None,
        requested_scope=None,
        selected_region_ids=(),
        static_assembly_status="not_run",
        official_probe_status="not_run",
        calibration_requirements=(),
        non_executable_summary=None,
        probe_receipt=None,
        static_closure_receipt=None,
        evidence=prepared.evidence,
        blockers=blockers,
    )
    return TileSightReadinessSuite(case_id=case_id, reports={request_id: report})


def _failed_request_report(
    *,
    prepared: _PreparedLowering,
    request: LoweringRequestTemplate,
    code: str,
    message: str,
    assembly_passed: bool,
) -> TileSightReadinessReport:
    """Turn an internal assembly/probe exception into a stable failed report."""

    selected_regions = (
        request.periodic_region_ids
        if request.scope == "periodic_dag"
        else (request.root_region_id,)
    )
    return TileSightReadinessReport(
        request_id=request.request_id,
        readiness="failed",
        request_template=request,
        requested_scope=request.scope,
        selected_region_ids=selected_regions,
        static_assembly_status="passed" if assembly_passed else "failed",
        official_probe_status="failed" if assembly_passed else "not_run",
        calibration_requirements=(),
        non_executable_summary=None,
        probe_receipt=None,
        static_closure_receipt=None,
        evidence=prepared.evidence,
        blockers=(
            _diagnostic(
                code,
                message,
                category="internal",
                stage=(
                    "tilesight_official_probe"
                    if assembly_passed
                    else "tilesight_static_assembly"
                ),
            ),
        ),
    )


def _semantic_shared_bytes(plan: AnalysisPlanBundle) -> int | None:
    """Return exact declared semantic shared bytes, or unknown if symbolic."""

    from tilesight_for_tilelang.model.frontend.ir import dtype_bytes

    total = 0
    for buffer in plan.semantic.buffers:
        if buffer.scope not in {"shared", "dynamic_shared"}:
            continue
        if any(type(extent) is not int for extent in buffer.shape):
            return None
        width = dtype_bytes(buffer.dtype)
        if type(width) is not int:
            return None
        total += prod(buffer.shape) * width
    return total


def _compiled_shared_bytes(
    plan: AnalysisPlanBundle,
) -> tuple[int | None, int | None]:
    overlay = plan.physical_overlay
    if overlay is None:
        return None, None
    allocations = tuple(
        item for item in overlay.memory_allocations if item.scope == "shared"
    )
    static_allocations = tuple(
        item
        for item in allocations
        if item.source.details.get("allocation_kind") == "static"
    )
    unknown_allocations = tuple(
        item
        for item in allocations
        if item.source.details.get("allocation_kind") not in {"static", "dynamic"}
    )
    static = (
        sum(item.size_bytes for item in static_allocations)
        if static_allocations
        and all(
            type(item.size_bytes) is int and not item.reused_with_allocation_ids
            for item in static_allocations
        )
        else None
    )
    if unknown_allocations:
        static = None
    dynamic_values = {
        item.dynamic_smem_bytes
        for item in overlay.launches
        if type(item.dynamic_smem_bytes) is int
    }
    dynamic = next(iter(dynamic_values)) if len(dynamic_values) == 1 else None
    return static, dynamic


def _cache_augmented_prepared_with_outcome(
    prepared: _PreparedLowering,
    request: LoweringRequestTemplate,
    *,
    arch: Any,
    tilesight_revision: str,
) -> tuple[_PreparedLowering, Any | None, Any]:
    """Bind cache-owned hierarchy resources before official IR assembly."""

    from tilesight_for_tilelang.model.lowering.cache_cost import (
        CacheIntegrationOutcome,
        SharedMemoryPhaseEvidence,
        build_cache_phase_cost_provider_detailed,
    )

    plan = prepared.bundle
    if (
        type(plan) is not AnalysisPlanBundle
        or plan.resolved_schedule is None
        or arch is None
        or type(arch).__name__ != "H200_SXM"
        or not all(
            hasattr(arch, name)
            for name in (
                "sm_count",
                "l2_capacity",
                "ddr_bandwidth",
                "l2_bandwidth",
                "smem_bandwidth",
            )
        )
    ):
        return (
            prepared,
            None,
            CacheIntegrationOutcome.fallback(
                "CACHE_ARCH_INCOMPLETE",
                "cache refinement requires a resolved bundle and H200 memory capacities",
            ),
        )
    graph = plan.resolved_schedule
    modeling_region_ids = (
        tuple(item.resolved_region_id for item in graph.periodic_annotations)
        if request.scope == "periodic_dag"
        else (graph.root_execution_region_id,)
    )
    provider_outcome = build_cache_phase_cost_provider_detailed(
        plan,
        modeling_region_ids=modeling_region_ids,
        arch=arch,
        tilesight_revision=tilesight_revision,
        multiplicity=prepared.multiplicity,
    )
    provider = provider_outcome.provider
    if provider is None:
        return (
            prepared,
            None,
            CacheIntegrationOutcome.fallback(
                "CACHE_PROJECTION_INSUFFICIENT_EVIDENCE",
                "one or more selected regions cannot be represented by the cache model",
                provider_outcome.blockers,
            ),
        )

    actions = {item.id: item for item in plan.candidate_actions}
    phase_mapping: dict[str, str] = {}
    demanded = {item.phase_id for item in provider.demands}
    for phase in graph.phases:
        if phase.id not in demanded:
            continue
        operation_ids = {
            operation_id
            for action_id in phase.candidate_action_ids
            for operation_id in actions[action_id].operation_ids
        }
        matches = tuple(
            item.phase_id
            for item in prepared.topology.phases
            if operation_ids and operation_ids.issubset(set(item.operation_ids))
        )
        if len(matches) != 1:
            raise ValueError(
                "resolved cache phase has no unique official phase identity"
            )
        phase_mapping[phase.id] = matches[0]
    try:
        provider = provider.remap_phase_ids(phase_mapping)
    except ValueError as error:
        # Cache modeling is an optional refinement of the already validated
        # official TileSight route.  A many-to-one phase mapping with unequal
        # demands needs a typed branch-frequency contract that v1 does not yet
        # have, so preserve the pre-cache lowering instead of inventing an
        # average or making the formal entry unusable.
        return (
            prepared,
            None,
            CacheIntegrationOutcome.fallback(
                "CACHE_PHASE_FREQUENCY_UNRESOLVED", str(error)
            ),
        )

    # CacheProblem owns only the global side.  Replace the old whole-path
    # bandwidth only after the same phase's exact access facet also supplies
    # the shared-memory side under the documented ideal/no-bank-conflict
    # policy.  Guarded alternatives must agree; otherwise retain the old path.
    enriched_demands = []
    shared_evidence = []
    for demand in provider.demands:
        projection = prepared.phase_projections.get(demand.phase_id)
        if projection is None:
            return (
                prepared,
                None,
                CacheIntegrationOutcome.fallback(
                    "CACHE_PHASE_BINDING_UNRESOLVED",
                    "cache demand has no matching phase work projection",
                ),
            )
        alternative_footprints = tuple(
            (
                alternative.access.value.access_footprints
                if alternative.access.status == "complete"
                and alternative.access.value is not None
                else None
            )
            for alternative in projection.alternatives
        )
        if (
            any(item is None for item in alternative_footprints)
            or len(set(alternative_footprints)) != 1
        ):
            return (
                prepared,
                None,
                CacheIntegrationOutcome.fallback(
                    "CACHE_SHARED_ACCESS_UNRESOLVED",
                    "shared-memory accesses differ across unresolved alternatives",
                ),
            )
        footprints = alternative_footprints[0]
        assert footprints is not None
        shared_read_bytes = sum(
            amount
            for direction, scope, _dtype, amount in footprints
            if scope in {"shared", "dynamic_shared"}
            and direction in {"read", "read_write"}
        )
        shared_write_bytes = sum(
            amount
            for direction, scope, _dtype, amount in footprints
            if scope in {"shared", "dynamic_shared"}
            and direction in {"write", "read_write"}
        )
        shared_bytes = shared_read_bytes + shared_write_bytes
        resources = dict(demand.resource_bytes_per_occurrence)
        shared_evidence_digests = demand.shared_memory_evidence_digests
        if shared_bytes > 0:
            resources["memory.smem"] = float(shared_bytes)
            shared_payload = {
                "schema_version": "shared-memory-phase-evidence/v1",
                "phase_id": demand.phase_id,
                "source_operation_ids": projection.work.source_operation_ids,
                "access_footprints": footprints,
                "read_bytes_per_occurrence": shared_read_bytes,
                "write_bytes_per_occurrence": shared_write_bytes,
                "assumption": "ideal_bank_conflict_free",
            }
            shared_evidence_digests = (content_digest(shared_payload),)
            shared_evidence.append(
                SharedMemoryPhaseEvidence(
                    demand.phase_id,
                    float(shared_read_bytes),
                    float(shared_write_bytes),
                    shared_evidence_digests[0],
                    projection.work.source_operation_ids,
                )
            )
        enriched_demands.append(
            replace(
                demand,
                resource_bytes_per_occurrence=tuple(sorted(resources.items())),
                shared_memory_evidence_digests=shared_evidence_digests,
            )
        )
    provider = replace(provider, demands=tuple(enriched_demands))
    demand_by_phase = {item.phase_id: item for item in provider.demands}
    legacy_global_resources = {"memory_copy", "tma", "hbm_read", "hbm_write"}
    legacy_shared_resources = {"smem_read", "smem_write"}

    def enriched_resources(binding: CostBindingDescriptor) -> tuple[str, ...]:
        demand_resources = tuple(
            resource
            for resource, _amount in demand_by_phase[
                binding.phase_id
            ].resource_bytes_per_occurrence
        )
        replaced = set(legacy_global_resources)
        if "memory.smem" in demand_resources:
            # The shared-memory binder and its evidence now own this service.
            # Keeping the old directional calibration resources would both
            # double count the bytes and leave resource-order occurrences that
            # the cache-aware oracle intentionally no longer emits.
            replaced.update(legacy_shared_resources)
        return tuple(
            dict.fromkeys(
                (
                    *(
                        resource
                        for resource in binding.logical_resources
                        if resource not in replaced
                    ),
                    *demand_resources,
                )
            )
        )

    bindings = tuple(
        replace(
            binding,
            logical_resources=enriched_resources(binding),
        )
        if binding.phase_id in demand_by_phase
        else binding
        for binding in prepared.cost_bindings
    )
    orders = DefaultResourceOrderBinder().bind(
        topology=prepared.topology,
        actors=prepared.actors,
        cost_bindings=bindings,
    )
    release_requirements = tuple(
        item.release_requirement
        for item in prepared.topology.pipeline_buffers
        if item.release_requirement is not None
    )
    releases, errors = resolve_pipeline_releases(
        requirements=release_requirements,
        phase_work_families={
            phase_id: work.kind for phase_id, work in prepared.phase_work.items()
        },
        cost_bindings=bindings,
        resource_orders=orders,
    )
    if errors:
        raise ValueError("; ".join(errors))
    static_smem, dynamic_smem = _compiled_shared_bytes(plan)
    status = (
        "cache_approximate"
        if any(item.status == "approximate" for item in provider.hierarchy_evidence)
        else "cache_complete"
    )
    outcome = CacheIntegrationOutcome(
        status,
        provider,
        provider.hierarchy_evidence,
        tuple(shared_evidence),
        tuple(sorted(phase_mapping.items())),
        semantic_shared_bytes_per_cta=_semantic_shared_bytes(plan),
        compiled_static_smem_bytes_per_cta=static_smem,
        compiled_dynamic_smem_bytes_per_cta=dynamic_smem,
        capacity_bytes_per_sm=int(arch.configurable_smem_capacity),
    )
    return (
        replace(
            prepared,
            cost_bindings=bindings,
            resource_orders=orders,
            release_bindings=releases,
        ),
        provider,
        outcome,
    )


def _cache_augmented_prepared(
    prepared: _PreparedLowering,
    request: LoweringRequestTemplate,
    *,
    arch: Any,
    tilesight_revision: str,
) -> tuple[_PreparedLowering, Any | None]:
    """Compatibility wrapper; product paths retain the typed outcome."""

    augmented, provider, _outcome = _cache_augmented_prepared_with_outcome(
        prepared,
        request,
        arch=arch,
        tilesight_revision=tilesight_revision,
    )
    return augmented, provider


def _build_direct_access_cost_provider(
    prepared: _PreparedLowering,
    request: LoweringRequestTemplate,
    cache_provider: Any | None,
) -> Any | None:
    """Bind proved write-only streams to the promoted finite-launch model.

    Structural lowering remains calibration-free.  This helper is called only
    by the Stage-5 cost handoff, after the cache projector has established the
    physical DDR bytes and their evidence ownership.
    """

    if (
        request.scope != "full_native"
        or cache_provider is None
        or request.launch_binding is None
        or type(request.launch_binding.residency) is not int
        or request.launch_binding.work_grid is None
        or request.launch_binding.threads is None
        or any(type(item) is not int for item in request.launch_binding.work_grid)
    ):
        return None

    from tilesight_for_tilelang.model.lowering.direct_access_cost import (
        H200DirectAccessCostProvider,
        default_direct_store_v4_pack_path,
        direct_store_v4_domain_issues,
        load_direct_store_v4_pack,
        phase_binding_from_projections,
    )

    demands = {item.phase_id: item for item in cache_provider.demands}
    pack = load_direct_store_v4_pack(default_direct_store_v4_pack_path())
    bindings = []
    for phase in prepared.topology.phases:
        alternatives = tuple(
            prepared.operation_access_streams[operation_id]
            for operation_id in phase.operation_ids
            if operation_id in prepared.operation_access_streams
        )
        # Absence, mixed global read/write, or an unresolved stream is not a
        # direct-store-v4 claim.  Existing Work/cache costing remains owner.
        if len(alternatives) != len(phase.operation_ids) or any(
            item.status != "exact"
            or len(item.streams) != 1
            or item.streams[0].direction != "write"
            for item in alternatives
        ):
            continue
        demand = demands.get(phase.phase_id)
        if demand is None:
            continue
        ddr_bytes = dict(demand.resource_bytes_per_occurrence).get("memory.ddr")
        if (
            ddr_bytes is None
            or not float(ddr_bytes).is_integer()
            or ddr_bytes <= 0
        ):
            raise ValueError(
                "exact direct-store phase lacks cache-owned integral DDR bytes"
            )
        binding = phase_binding_from_projections(
            phase_id=phase.phase_id,
            alternatives=alternatives,
            physical_bytes_per_cta=((int(ddr_bytes) + 127) // 128) * 128,
            memory_demand_digest=demand.digest,
            memory_hierarchy_evidence_digests=demand.evidence_digests,
            shared_memory_evidence_digests=(demand.shared_memory_evidence_digests),
            memory_capacity_digest=content_digest(cache_provider.capacity),
        )
        # Automatic discovery is an optional precision upgrade.  A proved
        # stream outside the promoted calibration domain keeps the existing
        # Work/cache route; only an explicitly constructed provider rejects it.
        if direct_store_v4_domain_issues(
            pack=pack,
            stream=binding.stream,
            block_threads=request.launch_binding.threads,
            configured_residency=request.launch_binding.residency,
        ):
            continue
        bindings.append(binding)
    if not bindings:
        return None
    return H200DirectAccessCostProvider(
        pack=pack,
        bindings=tuple(bindings),
        total_work_units=prod(request.launch_binding.work_grid),
        block_threads=request.launch_binding.threads,
        configured_residency=request.launch_binding.residency,
    )


def build_stage4_reports(
    plan: AnalysisPlanBundle | KernelPlan,
    *,
    case_id: str,
    arch: Any = None,
    parameter_bindings: tuple[tuple[str, Any], ...] = (),
    registry: WorkComponentRegistry | None = None,
    tilesight_revision: str = _TILESIGHT_REVISION,
) -> tuple[SemanticAnalysisReport, TileSightReadinessSuite]:
    """Build auditable Stage-4 analysis and readiness reports.

    Official probe results and sentinel timings are intentionally discarded;
    only a non-executable receipt enters the public report.
    """

    if registry is None:
        registry = builtin_work_component_registry()
    prepared = _prepare(
        plan,
        parameter_bindings=parameter_bindings,
        registry=registry,
    )
    if (
        prepared.analysis.semantic_status != "complete"
        or prepared.analysis.work_status != "complete"
        or prepared.analysis.topology_status != "complete"
        or not prepared.static_ready
    ):
        return prepared.analysis, _not_ready_suite(case_id=case_id, prepared=prepared)
    templates = _request_templates(prepared)
    if not templates:
        return prepared.analysis, _not_ready_suite(case_id=case_id, prepared=prepared)
    reports: dict[str, TileSightReadinessReport] = {}
    for request in templates:
        request_prepared = prepared
        try:
            request_prepared, _cache_provider, _cache_outcome = (
                _cache_augmented_prepared_with_outcome(
                    prepared,
                    request,
                    arch=arch,
                    tilesight_revision=tilesight_revision,
                )
            )
            assembled = _assemble(request_prepared, request)
        except Exception as error:  # noqa: BLE001 - report boundary is deliberately total
            reports[request.request_id] = _failed_request_report(
                prepared=request_prepared,
                request=request,
                code="DAG_STATIC_ASSEMBLY_FAILED",
                message=(
                    "official static assembly failed "
                    f"({type(error).__name__}): {error}"
                ),
                assembly_passed=False,
            )
            continue
        try:
            receipt = _probe(
                assembled,
                arch=arch,
                tilesight_revision=tilesight_revision,
            )
        except Exception as error:  # noqa: BLE001 - external API boundary is total
            reports[request.request_id] = _failed_request_report(
                prepared=prepared,
                request=request,
                code="DAG_OFFICIAL_PROBE_FAILED",
                message=f"official structural probe failed ({type(error).__name__})",
                assembly_passed=True,
            )
            continue
        facts = _readiness_facts(request_prepared, assembled, receipt)
        reports[request.request_id] = validate_tilesight_readiness(
            request_id=request.request_id, facts=facts
        )
    return prepared.analysis, TileSightReadinessSuite(case_id=case_id, reports=reports)


def _build_costed_programs(
    plan: AnalysisPlanBundle | KernelPlan,
    *,
    case_id: str,
    profile: WorkCostProfile,
    environment: WorkCostEnvironment,
    arch: Any = None,
    parameter_bindings: tuple[tuple[str, Any], ...] = (),
    registry: WorkComponentRegistry | None = None,
    tilesight_revision: str = _TILESIGHT_REVISION,
) -> tuple[
    SemanticAnalysisReport,
    TileSightReadinessSuite,
    tuple[_CostedTileSightProgram, ...],
]:
    """Bind cost without changing the already validated Stage-4 structure."""

    from tilesight_for_tilelang.model.lowering.costs import TileLangWorkloadCostOracle

    analysis, readiness = build_stage4_reports(
        plan,
        case_id=case_id,
        arch=arch,
        parameter_bindings=parameter_bindings,
        registry=registry,
        tilesight_revision=tilesight_revision,
    )
    if not readiness.reports or not any(
        item.readiness == "complete_except_cost" for item in readiness.reports.values()
    ):
        return analysis, readiness, ()
    if registry is None:
        registry = builtin_work_component_registry()
    prepared = _prepare(
        plan,
        parameter_bindings=parameter_bindings,
        registry=registry,
    )
    templates = {item.request_id: item for item in _request_templates(prepared)}
    programs: list[_CostedTileSightProgram] = []
    for request_id, ready in readiness.reports.items():
        if ready.readiness != "complete_except_cost":
            continue
        request = templates[request_id]
        request_prepared, cache_provider, cache_outcome = (
            _cache_augmented_prepared_with_outcome(
                prepared,
                request,
                arch=arch,
                tilesight_revision=tilesight_revision,
            )
        )
        assembled = _assemble(request_prepared, request)
        requirements = tuple(
            CalibrationRequirement(
                phase_id=item.phase_id,
                component_id=item.component_id,
                calibration_key_fields=item.calibration_key_fields,
                logical_resources=item.logical_resources,
                context_fields=item.context_fields,
                conflict_policy=item.conflict_policy,
                composition_policy=item.composition_policy,
            )
            for item in assembled.cost_bindings
        )
        if requirements != ready.calibration_requirements:
            raise ValueError("Stage-5 requirements drifted from Stage-4 readiness")
        direct_access_cost_provider = _build_direct_access_cost_provider(
            request_prepared,
            request,
            cache_provider,
        )
        oracle = TileLangWorkloadCostOracle(
            requirements,
            profile,
            environment,
            memory_cost_provider=cache_provider,
            direct_access_cost_provider=direct_access_cost_provider,
        )
        coverage = oracle.coverage(
            _unique_cost_coverage_phases(assembled),
            request_id=request_id,
        )
        programs.append(
            _CostedTileSightProgram(assembled, oracle, coverage, cache_outcome)
        )
    return analysis, readiness, tuple(programs)


def build_stage5_cost_reports(
    plan: AnalysisPlanBundle | KernelPlan,
    *,
    case_id: str,
    profile: WorkCostProfile,
    environment: WorkCostEnvironment,
    arch: Any = None,
    parameter_bindings: tuple[tuple[str, Any], ...] = (),
    registry: WorkComponentRegistry | None = None,
    tilesight_revision: str = _TILESIGHT_REVISION,
) -> tuple[SemanticAnalysisReport, TileSightReadinessSuite, WorkCostCoverageSuite]:
    """Return Stage-4 reports plus auditable Work-cost coverage.

    The function performs no TileSight scheduling call.  The reference full
    wave is used only to prove that every selected phase has a valid workload
    model; Stage 6 rebinds the same oracle to each official wave context.
    """

    from tilesight_for_tilelang.model.lowering.costs import WorkCostCoverageSuite

    analysis, readiness, programs = _build_costed_programs(
        plan,
        case_id=case_id,
        profile=profile,
        environment=environment,
        arch=arch,
        parameter_bindings=parameter_bindings,
        registry=registry,
        tilesight_revision=tilesight_revision,
    )
    reports = {item.coverage.request_id: item.coverage for item in programs}
    return analysis, readiness, WorkCostCoverageSuite(case_id, reports)


def _periodic_schedule_summary(
    region_id: str, envelope: Any
) -> PeriodicScheduleSummary:
    from tilesight_for_tilelang.model.lowering.results import PeriodicScheduleSummary

    witness = envelope.best
    lower = envelope.lower_bounds
    return PeriodicScheduleSummary(
        region_id=region_id,
        selected_ii_s=witness.ii,
        best_ii_s=envelope.best.ii,
        worst_ii_s=envelope.worst.ii,
        resource_ii_s=lower.resource_ii,
        recurrence_ii_s=lower.recurrence_ii,
        credit_ii_s=lower.credit_ii,
        search_complete=envelope.search_complete,
        endpoint_scope=("model_exhaustive" if envelope.search_complete else "searched"),
        phase_starts=tuple(sorted(witness.phase_starts.items())),
        resource_orders=tuple(
            (resource, tuple(phases))
            for resource, phases in sorted(witness.resource_orders.items())
        ),
        orderings_explored=envelope.orderings_explored,
    )


def _official_graph_artifact(
    assembled: _AssembledTileSightProgram,
    *,
    producer_request_digest: str,
    result_artifact_digest: str | None = None,
) -> Any:
    from tilesight_for_tilelang.model.lowering.results import OfficialRequestGraphArtifact

    return OfficialRequestGraphArtifact(
        request_id=assembled.request.request_id,
        selected_phase_ids=assembled.selected_phase_ids,
        phases=assembled.phase_projection_records,
        phase_work=assembled.phase_work_records,
        operation_kinds=assembled.operation_kinds,
        actors=assembled.actors,
        regions=assembled.region_records,
        dependencies=assembled.dependency_records,
        carries=assembled.carry_records,
        pipeline_buffers=assembled.pipeline_buffer_records,
        resource_orders=assembled.resource_orders,
        periodic_descriptors=assembled.periodic_descriptor_records,
        static_structure_digest=assembled.structure_fingerprint,
        producer_request_digest=producer_request_digest,
        result_artifact_digest=result_artifact_digest,
    )


def _validate_official_cost_consumption(
    selected_phase_ids: tuple[str, ...],
    resolutions: tuple[PhaseCostResolution, ...],
    contexts: tuple[WorkCostContext, ...],
    *,
    estimate_scope: str,
) -> None:
    """Prove that one official call consumed exactly its selected phase set."""

    expected_phase_ids = set(selected_phase_ids)
    actual_phase_ids = {item.phase_id for item in resolutions}
    if actual_phase_ids != expected_phase_ids:
        raise ValueError(
            "official cost consumption differs from selected phases: "
            f"missing={sorted(expected_phase_ids - actual_phase_ids)}, "
            f"extra={sorted(actual_phase_ids - expected_phase_ids)}"
        )
    if any(item.status != "complete" or item.evidence is None for item in resolutions):
        raise ValueError("official cost consumption contains unresolved phase timing")
    if not contexts:
        raise ValueError("official cost consumption did not record a context")
    if {item.estimate_scope for item in contexts} != {estimate_scope}:
        raise ValueError("official cost contexts have the wrong estimate scope")
    context_digests = {content_digest(item) for item in contexts}
    if len(context_digests) != len(contexts):
        raise ValueError("official cost contexts contain duplicate payloads")
    actual_identities = {
        (item.evidence.context_digest, item.phase_id)
        for item in resolutions
        if item.evidence is not None
    }
    expected_identities = {
        (context_digest, phase_id)
        for context_digest in context_digests
        for phase_id in expected_phase_ids
    }
    if (
        len(actual_identities) != len(resolutions)
        or actual_identities != expected_identities
    ):
        raise ValueError(
            "official phase timings do not form the selected-phase/context "
            "Cartesian product"
        )


def _lowering_result(
    *,
    analysis: SemanticAnalysisReport,
    ready: TileSightReadinessReport,
    program: _CostedTileSightProgram,
    arch: Any,
    authorized_preflight: Any | None = None,
) -> TileSightLoweringResult:
    """Perform exactly one cost-bearing official TileSight request."""

    from tilesight_for_tilelang.model.lowering.results import (
        FullNativeArtifact,
        PeriodicArtifact,
        TileSightLoweringResult,
    )

    assembled = program.assembled
    request = assembled.request
    coverage = program.coverage
    if authorized_preflight is None:
        producer_request_digest = content_digest(
            {
                "schema_version": "legacy-stage6-producer/v1",
                "request": request,
                "structure": assembled.structure_fingerprint,
            }
        )
        producer_artifact_context_digest = content_digest(
            {
                "schema_version": "legacy-stage6-artifact-context/v1",
                "request_digest": producer_request_digest,
                "structure": assembled.structure_fingerprint,
            }
        )
    else:
        from tilesight_for_tilelang.model.lowering.capability import PreflightDecisionV2

        if type(authorized_preflight) is not PreflightDecisionV2:
            raise TypeError("authorized official producer requires PreflightDecisionV2")
        expected_kind = "periodic" if request.scope == "periodic_dag" else "full_native"
        if (
            not authorized_preflight.official_call_allowed
            or authorized_preflight.request_scope != request.scope
            or authorized_preflight.expected_artifact_kind != expected_kind
        ):
            raise ValueError("preflight does not authorize this official producer")
        if (
            authorized_preflight.official_static_structure_digest
            != assembled.structure_fingerprint
        ):
            raise ValueError("preflight structure differs from official producer")
        expected_execution_digest = (
            content_digest("periodic-execution-not-requested")
            if request.scope == "periodic_dag"
            else content_digest(request.native_execution)
        )
        if authorized_preflight.execution_binding_digest != expected_execution_digest:
            raise ValueError("preflight execution differs from official producer")
        producer_request_digest = authorized_preflight.request_key.digest
        producer_artifact_context_digest = authorized_preflight.artifact_context_digest
    launch_status = (
        "projected_periodic_container"
        if request.scope == "periodic_dag"
        else "complete"
    )
    execution_status = (
        "not_requested" if request.scope == "periodic_dag" else "complete"
    )
    observations = ResultObservations(
        request_scope=request.scope,
        semantic_statuses=(analysis.semantic_status,),
        work_statuses=(analysis.work_status,),
        topology_statuses=(analysis.topology_status,),
        launch_statuses=(launch_status,),
        cost_statuses=(coverage.cost_status,),
        execution_statuses=(execution_status,),
    )
    decision = derive_result_state(observations)
    diagnostics = tuple(analysis.diagnostics) + tuple(coverage.diagnostics)
    if not decision.official_call_allowed:
        return TileSightLoweringResult(
            request_id=request.request_id,
            request_scope=request.scope,
            executable_scope="none",
            artifact=None,
            official_graph=_official_graph_artifact(
                assembled, producer_request_digest=producer_request_digest
            ),
            semantic_status=decision.semantic_status,
            work_status=decision.work_status,
            topology_status=decision.topology_status,
            launch_status=decision.launch_status,
            cost_status=decision.cost_status,
            execution_status=decision.execution_status,
            execution_reason=None,
            overall_status=decision.overall_status,
            error_code=decision.error_code,
            numeric_scope=None,
            cost_resolutions=coverage.resolutions,
            cost_contexts=program.oracle.audit_contexts(),
            cache_integration=program.cache_integration,
            evidence=ready.evidence,
            diagnostics=diagnostics,
            decision=decision,
        )

    # Stage-5 coverage is a readiness proof, not evidence that the official
    # scheduler consumed a phase.  Start a clean, call-scoped audit here.
    program.oracle.begin_audit_session()
    try:
        if request.scope == "periodic_dag":
            from tilesight.fused_op_pipeline_wave.periodic_schedule import (
                SearchConfig,
                schedule_periodic_dag,
            )

            dags: dict[str, Any] = {}
            schedules: dict[str, Any] = {}
            summaries: dict[str, NonExecutableIRSummary] = {}
            assert ready.non_executable_summary is not None
            for region_id, item in assembled.periodic:
                dag = item.kernel_ir.lower_periodic(
                    item.loop_name, oracle=program.oracle
                )
                envelope = schedule_periodic_dag(dag, SearchConfig(strategy="auto"))
                dags[region_id] = dag
                schedules[region_id] = _periodic_schedule_summary(region_id, envelope)
                summaries[region_id] = ready.non_executable_summary
            from tilesight_for_tilelang.model.lowering.capability import live_payload_digest, periodic_live_payload

            producer_live_payload_digest = live_payload_digest(
                periodic_live_payload(dags, schedules, summaries)
            )
            artifact: Any = PeriodicArtifact(
                dags,
                schedules,
                summaries,
                producer_request_digest=producer_request_digest,
                producer_artifact_context_digest=(producer_artifact_context_digest),
                producer_live_payload_digest=producer_live_payload_digest,
            )
            numeric_scope = request.numeric_scope
            actual_resolutions = program.oracle.audit_resolutions(
                estimate_scope="calibration_reference"
            )
            actual_contexts = program.oracle.audit_contexts(
                estimate_scope="calibration_reference"
            )
            _validate_official_cost_consumption(
                tuple(item.name for item in assembled.phases),
                actual_resolutions,
                actual_contexts,
                estimate_scope="calibration_reference",
            )
        else:
            from tilesight.tilesight_new_api import model_native

            if arch is None:
                raise ValueError(
                    "full-native numeric lowering requires an architecture"
                )
            assert assembled.kernel_ir is not None and assembled.region_ir is not None
            assert request.native_execution is not None
            native = model_native(
                assembled.kernel_ir,
                assembled.region_ir,
                arch,
                _native_options(request.native_execution),
                oracle=program.oracle,
            )
            from tilesight_for_tilelang.model.lowering.capability import full_native_live_payload, live_payload_digest

            producer_live_payload_digest = live_payload_digest(
                full_native_live_payload(
                    kernel_ir=assembled.kernel_ir,
                    region_ir=assembled.region_ir,
                    execution_binding=request.native_execution,
                    native_result=native,
                    static_structure_digest=assembled.structure_fingerprint,
                    kernel_body_s=native.kernel_body_s,
                    total_s=native.total_s,
                    per_work_unit_s=native.per_work_unit_s,
                    resident_ctas_per_sm=native.resident_ctas_per_sm,
                    effective_resident_ctas_per_sm=(
                        native.effective_resident_ctas_per_sm
                    ),
                    waves=native.grid.waves,
                )
            )
            artifact = FullNativeArtifact(
                kernel_ir=assembled.kernel_ir,
                region_ir=assembled.region_ir,
                execution_binding=request.native_execution,
                native_result=native,
                static_structure_digest=assembled.structure_fingerprint,
                kernel_body_s=native.kernel_body_s,
                launch_s=native.launch_s,
                host_dispatch_s=native.host_dispatch_s,
                total_s=native.total_s,
                per_work_unit_s=native.per_work_unit_s,
                resident_group_s=native.resident_group_s,
                tail_wave_s=native.tail_wave_s,
                sm_count=native.sm_count,
                work_units=native.grid.work_units,
                physical_programs=native.grid.physical_programs,
                active_work_units=native.grid.active_work_units,
                active_physical_ctas=native.grid.active_physical_ctas,
                resident_ctas_per_sm=native.resident_ctas_per_sm,
                effective_resident_ctas_per_sm=(native.effective_resident_ctas_per_sm),
                wave_capacity=int(
                    dict(native.provenance)["wave_capacity_work_units"]
                ),
                waves=native.grid.waves,
                full_waves=native.grid.full_waves,
                tail_work_units=native.grid.tail_work_units,
                tail_factor=native.grid.tail_factor,
                producer_request_digest=producer_request_digest,
                producer_artifact_context_digest=(producer_artifact_context_digest),
                producer_live_payload_digest=producer_live_payload_digest,
            )
            numeric_scope = request.numeric_scope
            actual_resolutions = program.oracle.audit_resolutions(
                estimate_scope="official_wave"
            )
            actual_contexts = program.oracle.audit_contexts(
                estimate_scope="official_wave"
            )
            _validate_official_cost_consumption(
                tuple(item.name for item in assembled.phases),
                actual_resolutions,
                actual_contexts,
                estimate_scope="official_wave",
            )
    except Exception as error:  # noqa: BLE001 - typed external boundary
        failed_observations = ResultObservations(
            request_scope=request.scope,
            semantic_statuses=(analysis.semantic_status,),
            work_statuses=(analysis.work_status,),
            topology_statuses=(analysis.topology_status,),
            launch_statuses=(launch_status,),
            cost_statuses=(
                "failed" if request.scope == "periodic_dag" else coverage.cost_status,
            ),
            execution_statuses=(
                "not_requested" if request.scope == "periodic_dag" else "failed",
            ),
            failure_error_code="EXTERNAL_COMPONENT_FAILED",
        )
        failed_decision = derive_result_state(failed_observations)
        failure = _diagnostic(
            "DAG_OFFICIAL_NUMERIC_FAILED",
            f"official numeric lowering failed ({type(error).__name__}): {error}",
            category="internal",
            stage="tilesight_official_numeric",
        )
        return TileSightLoweringResult(
            request_id=request.request_id,
            request_scope=request.scope,
            executable_scope="none",
            artifact=None,
            official_graph=_official_graph_artifact(
                assembled, producer_request_digest=producer_request_digest
            ),
            semantic_status=failed_decision.semantic_status,
            work_status=failed_decision.work_status,
            topology_status=failed_decision.topology_status,
            launch_status=failed_decision.launch_status,
            cost_status=failed_decision.cost_status,
            execution_status=failed_decision.execution_status,
            execution_reason=str(error),
            overall_status=failed_decision.overall_status,
            error_code=failed_decision.error_code,
            numeric_scope=None,
            cost_resolutions=program.oracle.audit_resolutions(),
            cost_contexts=program.oracle.audit_contexts(),
            cache_integration=program.cache_integration,
            evidence=ready.evidence,
            diagnostics=(*diagnostics, failure),
            decision=failed_decision,
        )

    return TileSightLoweringResult(
        request_id=request.request_id,
        request_scope=request.scope,
        executable_scope=decision.executable_scope,
        artifact=artifact,
        official_graph=_official_graph_artifact(
            assembled,
            producer_request_digest=producer_request_digest,
            result_artifact_digest=artifact.producer_live_payload_digest,
        ),
        semantic_status=decision.semantic_status,
        work_status=decision.work_status,
        topology_status=decision.topology_status,
        launch_status=decision.launch_status,
        cost_status=decision.cost_status,
        execution_status=decision.execution_status,
        execution_reason=None,
        overall_status=decision.overall_status,
        error_code=decision.error_code,
        numeric_scope=numeric_scope,
        cost_resolutions=actual_resolutions,
        cost_contexts=actual_contexts,
        cache_integration=program.cache_integration,
        evidence=ready.evidence,
        diagnostics=diagnostics,
        decision=decision,
    )


def build_stage6_lowering_results(
    plan: AnalysisPlanBundle | KernelPlan,
    *,
    case_id: str,
    profile: WorkCostProfile,
    environment: WorkCostEnvironment,
    arch: Any = None,
    parameter_bindings: tuple[tuple[str, Any], ...] = (),
    registry: WorkComponentRegistry | None = None,
    tilesight_revision: str = _TILESIGHT_REVISION,
    authorized_preflights: Mapping[str, Any] | None = None,
    result_observer: Callable[[TileSightLoweringResult], None] | None = None,
) -> tuple[
    SemanticAnalysisReport,
    TileSightReadinessSuite,
    TileSightLoweringSuite,
]:
    """Run the pinned official TileSight API after Stage-4/5 closure.

    Unsupported launch topologies and future not-ready cases retain their readiness report and return
    an empty numeric suite.  No fallback graph/backend is consulted.
    """

    from tilesight_for_tilelang.model.lowering.results import TileSightLoweringSuite

    analysis, readiness, programs = _build_costed_programs(
        plan,
        case_id=case_id,
        profile=profile,
        environment=environment,
        arch=arch,
        parameter_bindings=parameter_bindings,
        registry=registry,
        tilesight_revision=tilesight_revision,
    )
    ready_by_id = readiness.reports
    preflights = dict(authorized_preflights or {})
    request_ids = {item.assembled.request.request_id for item in programs}
    unknown_preflights = set(preflights) - request_ids
    if unknown_preflights:
        raise ValueError(
            "authorized preflight has no matching official request: "
            f"{sorted(unknown_preflights)}"
        )
    results: dict[str, TileSightLoweringResult] = {}
    for item in programs:
        request_id = item.assembled.request.request_id
        result = _lowering_result(
            analysis=analysis,
            ready=ready_by_id[request_id],
            program=item,
            arch=arch,
            authorized_preflight=preflights.get(request_id),
        )
        results[request_id] = result
        if result_observer is not None:
            result_observer(result)
    return analysis, readiness, TileSightLoweringSuite(case_id, results)


__all__ = [
    "build_stage4_reports",
    "build_stage5_cost_reports",
    "build_stage6_lowering_results",
]
