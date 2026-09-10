"""Full finite/grid latency from a source DAG and official TileSight costs.

This module deliberately owns no hardware cost formula.  It projects the
canonical source phases into TileSight ``KernelIR``/``RegionIR`` and delegates
finite-loop boundaries plus static-grid waves to TileSight ``model_native``.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from itertools import product
from math import prod
from typing import Any, Literal

from ...branch_partition import infer_warp_specialized_partitions
from ...phase_facts import PhaseFactIndex
from ...semantic_order import semantic_region_precedes
from ...source_dag import SourceDAG
from ...source_regions import (
    ExecutionRegionNode,
    ExecutionRegionPlan,
    build_execution_region_plan,
)
from ...source_semantics import SourceSemanticIndex
from ...source_work import (
    SourceWorkPhase,
    SourceWorkProjection,
    build_source_multiplicity_ledger,
    project_source_work,
    resolve_source_dimension,
    resolve_source_integer_bindings,
)
from .capabilities import LoadedTileSight, load_official_tilesight
from .memory_costs import TileSightMemoryCostProjection, bind_source_memory_costs
from .operation_costs import (
    TileSightOperationCostProjection,
    bind_source_operation_costs,
)
from .periodic import (
    CombinedPhaseTimingEvidence,
    TileSightPeriodicProjection,
    _combine_phase_timing,
    schedule_source_dag,
)

NATIVE_PROJECTION_SCHEMA_VERSION = "tilesight-h200-source-native/v2"
NativeProjectionStatus = Literal["complete", "unsupported"]


class SourceStructureUnsupported(ValueError):
    """A proved source structure has no approved native projection policy."""


@dataclass(frozen=True)
class AxisMultiplicityEvidence:
    """The sole consumer of one semantic axis multiplicity."""

    axis_fact_id: str
    extent: int | str
    owner: Literal[
        "work", "work_grid", "finite_region", "periodic", "persistent", "non_work"
    ]
    source: str


@dataclass(frozen=True)
class SourceRegionEvidence:
    """One source region selected for finite execution."""

    region_id: str
    kind: Literal[
        "sequence",
        "finite_loop",
        "conditional",
        "periodic_loop",
        "persistent_loop",
        "phase",
    ]
    child_ids: tuple[str, ...]
    source_region_ids: tuple[str, ...]
    source_phase_id: str | None = None
    occurrence_id: str | None = None
    trip_count: int | None = None


@dataclass(frozen=True)
class PhaseTimingBinding:
    """Serializable binding that exactly matches one official phase Timing."""

    source_phase_id: str
    occurrence_id: str
    role: Literal[
        "prologue",
        "periodic",
        "epilogue",
        "first",
        "middle",
        "last",
        "finalize",
        "cta_boundary",
        "assignment_boundary",
        "serialized",
    ]
    latency_s: float
    resources: tuple[tuple[str, float, float], ...]
    operation_status: str
    memory_status: str


@dataclass(frozen=True)
class FiniteOrderResult:
    """A finite result for one periodic resource-order witness."""

    ii_mode: Literal["periodic_best", "periodic_worst", "not_applicable"]
    periodic_ii_s: float | None
    kernel_body_s: float
    per_work_unit_s: float
    resident_group_s: float
    tail_wave_s: float
    waves: int
    full_waves: int
    tail_work_units: int
    tail_factor: float
    boundary_policy: str
    estimate_scope: str
    official_callable: str
    assumptions: tuple[str, ...]
    boundary_anchor_phase: str | None = None
    max_finite_iterations: int | None = None
    search_complete: bool | None = None
    resource_orders: tuple[tuple[str, tuple[str, ...]], ...] = ()
    _result: Any | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class SourceRegionProjection:
    """Complete static-grid region projection with explicit multiplicity owners."""

    root_region_id: str
    regions: tuple[SourceRegionEvidence, ...]
    phase_ids: tuple[str, ...]
    periodic_region_ids: tuple[str, ...]
    axis_ownership: tuple[AxisMultiplicityEvidence, ...]
    multiplicity_entry_ids: tuple[str, ...] = ()
    multiplicity_digest: str | None = None
    topology_disposition_ids: tuple[str, ...] = ()
    topology_digest: str | None = None


@dataclass(frozen=True)
class ScenarioLatencyResult:
    """One mutually exclusive whole-kernel scenario submitted to TileSight."""

    scenario_id: str
    selected_scenario_ids: tuple[str, ...]
    active_phase_ids: tuple[str, ...]
    kernel_body_s: float
    region_digest: str
    submitted_timing_digest: str
    official_callable: str


@dataclass(frozen=True)
class PersistentAssignmentEvidence:
    assignment_id: int
    physical_cta_id: int
    wave_index: int
    subwork_loop_ranges: tuple[int, ...]


@dataclass(frozen=True)
class GuardedAlternativeEvidence:
    """One proved equivalent branch collapsed to one cost-bearing phase."""

    control_fact_id: str
    representative_phase_id: str
    excluded_phase_ids: tuple[str, ...]
    source_operation_ids: tuple[str, ...]
    proof_evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class PersistentCompositionEvidence:
    """Typed proof/policy for one persistent sequential composition boundary."""

    scope: Literal["subwork", "assignment"]
    policy: Literal["drained_serial"]
    semantic_loop_ids: tuple[str, ...]
    completion_source: str
    proof_fact_ids: tuple[str, ...]
    evidence_scope: Literal["local_tensor_queue", "source_control_order"]
    source_proves_full_drain: bool


@dataclass(frozen=True)
class PersistentAssignmentProjection:
    physical_cta_count: int
    logical_assignment_count: int
    subworks_per_assignment: int
    work_class_values: tuple[int, ...]
    class_multiplicities: tuple[int, ...]
    cta_assignment_sequences: tuple[tuple[PersistentAssignmentEvidence, ...], ...]
    persistent_loop_ids: tuple[str, ...]
    subwork_loop_ids: tuple[str, ...]
    iteration_loop_ids: tuple[str, ...]
    externally_iterated_axis_ids: tuple[str, ...]
    guarded_alternatives: tuple[GuardedAlternativeEvidence, ...] = ()
    composition_evidence: tuple[PersistentCompositionEvidence, ...] = ()


@dataclass(frozen=True)
class PersistentClassTiming:
    loop_range: int
    first_phase_ids: tuple[str, ...]
    middle_phase_ids: tuple[str, ...]
    last_phase_ids: tuple[str, ...]
    finalize_phase_ids: tuple[str, ...]
    middle_iterations: int
    best_subwork_s: float
    worst_subwork_s: float
    best_middle_ii_s: float | None
    worst_middle_ii_s: float | None
    official_callable: str
    assumptions: tuple[str, ...]
    boundary_anchor_phase_ids: tuple[str, ...] = ()
    search_config: tuple[tuple[str, int | str], ...] = ()
    search_complete: bool | None = None
    best_resource_orders: tuple[tuple[str, tuple[str, ...]], ...] = ()
    worst_resource_orders: tuple[tuple[str, tuple[str, ...]], ...] = ()
    best_segment_resource_orders: tuple[
        tuple[str, tuple[tuple[str, tuple[str, ...]], ...]], ...
    ] = ()
    worst_segment_resource_orders: tuple[
        tuple[str, tuple[tuple[str, tuple[str, ...]], ...]], ...
    ] = ()


@dataclass(frozen=True)
class SourceNativeLatencyProjection:
    """Auditable whole-grid latency produced by generic source-DAG lowering."""

    upstream_revision: str
    architecture: str
    status: NativeProjectionStatus
    execution_kind: Literal["static_grid", "persistent_grid", "unsupported"]
    region: SourceRegionProjection | None = None
    phase_timings: tuple[PhaseTimingBinding, ...] = ()
    periodic_best_order: FiniteOrderResult | None = None
    periodic_worst_order: FiniteOrderResult | None = None
    ordered_range_s: tuple[float, float] | None = None
    operation_cost_digest: str | None = None
    memory_cost_digest: str | None = None
    periodic_digest: str | None = None
    execution_plan_digest: str | None = None
    persistent_assignment: PersistentAssignmentProjection | None = None
    persistent_class_timings: tuple[PersistentClassTiming, ...] = ()
    scenario_results: tuple[ScenarioLatencyResult, ...] = ()
    assumptions: tuple[str, ...] = ()
    reason: str | None = None
    _kernel_ir: Any | None = field(default=None, repr=False, compare=False)
    _region_ir: Any | None = field(default=None, repr=False, compare=False)
    _execution_region_plan: ExecutionRegionPlan | None = field(
        default=None, repr=False, compare=False
    )
    source_pipeline_evidence: dict[str, Any] | None = None

    @property
    def effective_execution_region_plan(self) -> ExecutionRegionPlan | None:
        """Return the exact multiplicity/topology plan consumed by this result."""

        return self._execution_region_plan

    def payload(self) -> dict[str, Any]:
        def order(value: FiniteOrderResult | None) -> dict[str, Any] | None:
            if value is None:
                return None
            result = asdict(value)
            result.pop("_result", None)
            return result

        return {
            "schema_version": NATIVE_PROJECTION_SCHEMA_VERSION,
            "upstream_revision": self.upstream_revision,
            "architecture": self.architecture,
            "status": self.status,
            "execution_kind": self.execution_kind,
            "region": None if self.region is None else asdict(self.region),
            "phase_timings": [asdict(item) for item in self.phase_timings],
            "periodic_best_order": order(self.periodic_best_order),
            "periodic_worst_order": order(self.periodic_worst_order),
            "ordered_range_s": self.ordered_range_s,
            "operation_cost_digest": self.operation_cost_digest,
            "memory_cost_digest": self.memory_cost_digest,
            "periodic_digest": self.periodic_digest,
            "execution_plan_digest": self.execution_plan_digest,
            "persistent_assignment": (
                None
                if self.persistent_assignment is None
                else asdict(self.persistent_assignment)
            ),
            "persistent_class_timings": [
                asdict(item) for item in self.persistent_class_timings
            ],
            "scenario_results": [asdict(item) for item in self.scenario_results],
            "assumptions": self.assumptions,
            "reason": self.reason,
            **({"source_pipeline": self.source_pipeline_evidence} if self.source_pipeline_evidence is not None else {}),
        }

    def digest(self) -> str:
        encoded = json.dumps(
            self.payload(),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def _axis_ownership(
    source_dag: SourceDAG,
    *,
    persistent_axis_ids: tuple[str, ...] = (),
    execution_region_plan: ExecutionRegionPlan | None = None,
) -> tuple[AxisMultiplicityEvidence, ...]:
    plan = execution_region_plan
    ledger = build_source_multiplicity_ledger(
        source_dag,
        externally_iterated_axis_ids=persistent_axis_ids,
        finite_region_axis_ids=() if plan is None else plan.finite_region_axis_ids,
        lift_periodic_axes=(plan is None or bool(plan.periodic_axis_ids)),
    )
    owner_map = {
        "work": ("work", "SourceWork logical operation domain"),
        "work_grid": ("work_grid", "semantic launch binding"),
        "non_work_mapping": ("non_work", "semantic thread mapping"),
        "finite_region": ("finite_region", "recursive finite RegionIR"),
        "periodic_iteration": ("periodic", "resolved periodic annotation"),
        "persistent_assignment": (
            "persistent",
            "persistent assignment/sub-work composition",
        ),
        "actor_instances": ("work", "source actor multiplicity"),
        "predicate": ("non_work", "source predicate"),
    }
    return tuple(
        AxisMultiplicityEvidence(
            item.axis_fact_id,
            item.extent,
            owner_map[item.applied_multiplier_owner][0],  # type: ignore[arg-type]
            owner_map[item.applied_multiplier_owner][1],
        )
        for item in ledger.entries
    )


def _phase_order(source_dag: SourceDAG) -> tuple[str, ...]:
    return tuple(item.id for item in source_dag.graph.phases)


def _partition_static_phases(
    source_dag: SourceDAG,
    periodic_phase_ids: tuple[str, ...],
    *,
    active_phase_ids: frozenset[str] | None = None,
    semantic_loop_ids: tuple[str, ...] = (),
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    order = tuple(
        phase_id
        for phase_id in _phase_order(source_dag)
        if active_phase_ids is None or phase_id in active_phase_ids
    )
    selected = set(periodic_phase_ids)
    positions = [index for index, phase_id in enumerate(order) if phase_id in selected]
    if len(positions) != len(selected):
        missing = sorted(selected - set(order))
        raise ValueError(
            f"periodic phases are absent from resolved phase order: {missing}"
        )
    if not positions:
        raise ValueError("static native projection needs one nonempty periodic body")
    first, last = min(positions), max(positions)
    interleaved = [
        phase_id for phase_id in order[first : last + 1] if phase_id not in selected
    ]
    pre = set(order[:first])
    post = set(order[last + 1 :])
    if interleaved:
        # Fused time axes may occupy separate source thread partitions.  A
        # partition's initialization is before its own loop, even when lexical
        # traversal places it after another partition's entire loop.
        semantic = source_dag.bundle.semantic
        index = SourceSemanticIndex(semantic)
        partitions = infer_warp_specialized_partitions(semantic)
        loops = [index.loops[loop_id].region_id for loop_id in semantic_loop_ids]
        phases = {item.id: item for item in source_dag.graph.phases}
        for phase_id in interleaved:
            sides = set()
            for origin in phases[phase_id].semantic_region_ids:
                owners = [
                    p for p in partitions if p.region_id in index.ancestor_ids[origin]
                ]
                if len(owners) != 1:
                    raise SourceStructureUnsupported(
                        f"boundary phase has no unique thread partition: {phase_id}"
                    )
                owned_loops = [
                    r for r in loops if owners[0].region_id in index.ancestor_ids[r]
                ]
                if len(owned_loops) != 1:
                    raise SourceStructureUnsupported(
                        f"boundary phase has no unique partition loop: {phase_id}"
                    )
                loop = owned_loops[0]
                if semantic_region_precedes(semantic.regions, origin, loop):
                    sides.add("pre")
                elif semantic_region_precedes(semantic.regions, loop, origin):
                    sides.add("post")
                else:
                    raise SourceStructureUnsupported(
                        f"boundary phase order is unresolved: {phase_id}"
                    )
            if sides == {"pre"}:
                pre.add(phase_id)
            elif sides == {"post"}:
                post.add(phase_id)
            else:
                raise SourceStructureUnsupported(
                    f"boundary phase spans both sides of its loop: {phase_id}"
                )
    periodic = tuple(phase_id for phase_id in order if phase_id in selected)
    if set(periodic) != selected:
        raise ValueError("resolved periodic phase order is not an exact set match")
    return (
        tuple(phase_id for phase_id in order if phase_id in pre),
        periodic,
        tuple(phase_id for phase_id in order if phase_id in post),
    )


def _phase_work(loaded: LoadedTileSight, phase: SourceWorkPhase) -> Any:
    ir_module = loaded.modules["tilesight.tilesight_new_api.ir"]
    works = tuple(item.work for item in phase.operations if item.work is not None)
    return ir_module.Work(
        "source_phase",
        flops=sum(float(item.flops) for item in works),
        bytes=sum(float(item.bytes) for item in works),
        attrs={
            "source_phase_id": phase.phase_id,
            "source_work_kinds": tuple(item.kind for item in works),
            "semantic_operation_ids": tuple(
                item.operation_id for item in phase.operations
            ),
        },
    )


def _combined_timings(
    source_dag: SourceDAG,
    loaded: LoadedTileSight,
    operation: TileSightOperationCostProjection,
    memory: TileSightMemoryCostProjection,
) -> tuple[
    dict[str, CombinedPhaseTimingEvidence],
    dict[str, Any],
]:
    evidence: dict[str, CombinedPhaseTimingEvidence] = {}
    timings: dict[str, Any] = {}
    for phase_id in _phase_order(source_dag):
        item, timing = _combine_phase_timing(phase_id, operation, memory, loaded)
        evidence[phase_id] = item
        if item.status != "complete" or timing is None:
            raise ValueError(
                f"phase {phase_id!r} has no complete official Timing: {item.reason}"
            )
        timings[phase_id] = timing
    return evidence, timings


def _static_occurrence_id(role: str, index: int, phase_id: str) -> str:
    """Return the single canonical ID used by static Region and Timing views."""

    return f"occurrence.{role}.{index}.{phase_id}"


def _static_region_projection(
    source_dag: SourceDAG,
    prologue: tuple[str, ...],
    periodic: tuple[str, ...],
    epilogue: tuple[str, ...],
    annotation: Any,
) -> SourceRegionProjection:
    regions = []
    for role, phase_ids in (
        ("prologue", prologue),
        ("periodic", periodic),
        ("epilogue", epilogue),
    ):
        for index, phase_id in enumerate(phase_ids):
            phase = next(
                item for item in source_dag.graph.phases if item.id == phase_id
            )
            regions.append(
                SourceRegionEvidence(
                    region_id=f"source.{role}.phase.{index}",
                    kind="phase",
                    child_ids=(),
                    source_region_ids=phase.semantic_region_ids,
                    source_phase_id=phase_id,
                    occurrence_id=_static_occurrence_id(role, index, phase_id),
                )
            )
    regions.append(
        SourceRegionEvidence(
            region_id="source.periodic.loop",
            kind="periodic_loop",
            child_ids=tuple(
                item.region_id
                for item in regions
                if item.occurrence_id is not None
                and item.occurrence_id.startswith("occurrence.periodic.")
            ),
            source_region_ids=(annotation.resolved_region_id,),
        )
    )
    root_children = (
        *(
            item.region_id
            for item in regions
            if item.occurrence_id and ".prologue." in item.occurrence_id
        ),
        "source.periodic.loop",
        *(
            item.region_id
            for item in regions
            if item.occurrence_id and ".epilogue." in item.occurrence_id
        ),
    )
    regions.append(
        SourceRegionEvidence(
            region_id="source.root",
            kind="sequence",
            child_ids=root_children,
            source_region_ids=(source_dag.graph.root_execution_region_id,),
        )
    )
    return SourceRegionProjection(
        root_region_id="source.root",
        regions=tuple(regions),
        phase_ids=(*prologue, *periodic, *epilogue),
        periodic_region_ids=("source.periodic.loop",),
        axis_ownership=_axis_ownership(source_dag),
    )


def _sequence(regions: Any, name: str, values: tuple[Any, ...]) -> Any | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return regions.SequenceRegion(name, values)


def _build_recursive_official_ir(
    source_dag: SourceDAG,
    execution_plan: ExecutionRegionPlan,
    work_phases: dict[str, SourceWorkPhase],
    timings: dict[str, Any],
    periodic_projection: TileSightPeriodicProjection,
    loaded: LoadedTileSight,
    *,
    launch_grid: tuple[int, int, int],
    launch_block: tuple[int, int, int],
    active_phase_ids: frozenset[str] | None = None,
) -> tuple[Any, Any, SourceRegionProjection, tuple[PhaseTimingBinding, ...]]:
    """Lower the audited execution plan into TileSight's recursive RegionIR."""

    frontend = loaded.modules["tilesight.tilesight_new_api.frontend"]
    ir_module = loaded.modules["tilesight.tilesight_new_api.ir"]
    regions = loaded.modules["tilesight.tilesight_new_api.regions"]
    kernel_name = source_dag.bundle.semantic.kernel_id.replace("/", ".")
    kernel = frontend.Kernel(kernel_name)
    launch = kernel.launch(
        work_grid=launch_grid,
        physical_grid=launch_grid,
        threads=prod(launch_block),
        cluster=(1,),
        residency=1,
        scheduler="static",
        name="main",
    )

    periodic_by_region = {
        item.resolved_region_id: item
        for item in periodic_projection.loops
        if periodic_projection.status == "complete"
        and item.status == "complete"
        and item.dag is not None
        and type(item.iterations) is int
        and type(item.stages) is int
    }
    phase_periodic_owner: dict[str, str] = {}
    for region_id, item in periodic_by_region.items():
        for phase_id in item.phase_ids:
            previous = phase_periodic_owner.setdefault(phase_id, region_id)
            if previous != region_id:
                raise ValueError(
                    f"phase {phase_id!r} belongs to multiple periodic regions"
                )

    structural_loop = launch.periodic("source_structural", iterations=1, stages=1)
    loop_by_region = {
        region_id: launch.periodic(
            f"source_periodic_{index}",
            iterations=item.iterations,
            stages=item.stages,
        )
        for index, (region_id, item) in enumerate(periodic_by_region.items())
    }
    phase_records = {item.id: item for item in source_dag.graph.phases}
    graph_actors = {item.id: item for item in source_dag.graph.actors}
    actor_cache: dict[tuple[str, str], Any] = {}

    def actor_for(phase_id: str) -> Any:
        owner = phase_periodic_owner.get(phase_id, "source_structural")
        actor_id = phase_records[phase_id].actor_id
        key = (owner, actor_id)
        if key in actor_cache:
            return actor_cache[key]
        loop = (
            structural_loop if owner == "source_structural" else loop_by_region[owner]
        )
        role = graph_actors[actor_id].role
        actor_cache[key] = loop.actor(
            f"{actor_id}.{owner}".replace(":", "."),
            execution_scope="cta",
            execution_domain=ir_module.ExecutionDomain(
                "cta", provenance=f"source_{role}"
            ),
        )
        return actor_cache[key]

    selected_phase_ids = (
        frozenset(work_phases) if active_phase_ids is None else active_phase_ids
    )
    unknown_selected = selected_phase_ids - set(work_phases)
    if unknown_selected:
        raise ValueError(
            f"scenario selects unknown phases: {sorted(unknown_selected)!r}"
        )
    official_phases = {
        phase_id: actor_for(phase_id).phase(
            phase_id,
            work=_phase_work(loaded, work_phases[phase_id]),
            timing=timings[phase_id],
        )
        for phase_id in work_phases
        if phase_id in selected_phase_ids
    }
    node_by_id = {item.node_id: item for item in execution_plan.nodes}
    occurrence_by_id = {item.occurrence_id: item for item in execution_plan.occurrences}
    evidence: list[SourceRegionEvidence] = []
    emitted_occurrences: list[str] = []
    periodic_region_ids: list[str] = []

    def build(node_id: str) -> Any | None:
        node = node_by_id[node_id]
        name = node.node_id.replace(":", ".")
        if node.kind == "phase":
            occurrence = occurrence_by_id[node_id]
            if occurrence.phase_id not in selected_phase_ids:
                return None
            emitted_occurrences.append(occurrence.occurrence_id)
            evidence.append(
                SourceRegionEvidence(
                    node.node_id,
                    "phase",
                    (),
                    node.source_region_ids,
                    occurrence.phase_id,
                    occurrence.occurrence_id,
                )
            )
            return regions.PhaseRegion(official_phases[occurrence.phase_id], label=name)
        built_children = tuple(
            (child_id, child)
            for child_id in node.child_ids
            if child_id in node_by_id
            for child in (build(child_id),)
            if child is not None
        )
        children = tuple(child for _child_id, child in built_children)
        body = _sequence(regions, f"{name}.body", children)
        if body is None:
            return None
        actual_kind: Literal[
            "sequence",
            "finite_loop",
            "conditional",
            "periodic_loop",
            "persistent_loop",
        ]
        trip_count: int | None = None
        if node.kind in {"finite_loop", "persistent_loop"}:
            if type(node.trip_count) is not int or node.trip_count < 0:
                raise ValueError(
                    f"finite region {node.node_id!r} has no concrete trip count"
                )
            actual_kind = node.kind
            trip_count = node.trip_count
            value = regions.LoopRegion(name, trip_count=trip_count, body=body)
        elif node.kind == "periodic_loop" and node.node_id in periodic_by_region:
            item = periodic_by_region[node.node_id]
            assert type(item.iterations) is int
            actual_kind = "periodic_loop"
            trip_count = item.iterations
            periodic_region_ids.append(node.node_id)
            value = regions.LoopRegion(
                name,
                trip_count=trip_count,
                body=body,
                periodic_axis=regions.PeriodicAxisIR(
                    dag=item.dag,
                    liveness_loop_name=f"source_periodic_{tuple(periodic_by_region).index(node.node_id)}",
                    boundary_anchor_phase=next(
                        (
                            annotation.boundary_anchor_phase_id
                            for annotation in source_dag.graph.periodic_annotations
                            if annotation.id == item.annotation_id
                        ),
                        None,
                    ),
                ),
            )
        else:
            actual_kind = "conditional" if node.kind == "conditional" else "sequence"
            value = body
        evidence.append(
            SourceRegionEvidence(
                node.node_id,
                actual_kind,
                tuple(child_id for child_id, _child in built_children),
                node.source_region_ids,
                trip_count=trip_count,
            )
        )
        return value

    region_ir = build(execution_plan.root_region_id)
    if region_ir is None:
        raise ValueError("recursive source region plan contains no executable phase")
    expected_occurrences = {
        item.occurrence_id
        for item in execution_plan.occurrences
        if item.phase_id in selected_phase_ids
    }
    if len(emitted_occurrences) != len(set(emitted_occurrences)):
        raise ValueError("recursive RegionIR contains duplicate phase occurrences")
    if set(emitted_occurrences) != expected_occurrences:
        raise ValueError("recursive RegionIR does not exactly cover phase occurrences")
    expected_phases = {
        item.phase_id
        for item in execution_plan.occurrences
        if item.phase_id in selected_phase_ids
    }
    if set(official_phases) != expected_phases:
        raise ValueError(
            "KernelIR phases do not exactly cover source phase occurrences"
        )

    occurrence_order = {
        item.occurrence_id: index
        for index, item in enumerate(execution_plan.occurrences)
    }
    phase_timings = tuple(
        PhaseTimingBinding(
            source_phase_id=item.phase_id,
            occurrence_id=item.occurrence_id,
            role=(
                "periodic" if item.phase_id in phase_periodic_owner else "serialized"
            ),
            latency_s=float(timings[item.phase_id].latency),
            resources=tuple(
                (
                    resource.resource,
                    float(resource.service_time),
                    float(resource.offset),
                )
                for resource in timings[item.phase_id].resources
            ),
            operation_status="complete_or_not_applicable",
            memory_status="complete_or_not_applicable",
        )
        for item in sorted(
            (
                item
                for item in execution_plan.occurrences
                if item.phase_id in selected_phase_ids
            ),
            key=lambda value: occurrence_order[value.occurrence_id],
        )
    )
    projection = SourceRegionProjection(
        root_region_id=execution_plan.root_region_id,
        regions=tuple(evidence),
        phase_ids=tuple(
            item.phase_id
            for item in execution_plan.occurrences
            if item.phase_id in selected_phase_ids
        ),
        periodic_region_ids=tuple(periodic_region_ids),
        axis_ownership=_axis_ownership(
            source_dag, execution_region_plan=execution_plan
        ),
        multiplicity_entry_ids=execution_plan.multiplicity_entry_ids,
        multiplicity_digest=execution_plan.multiplicity_digest,
        topology_disposition_ids=tuple(
            item.source_fact_id for item in execution_plan.topology
        ),
        topology_digest=execution_plan.topology_digest,
    )
    return kernel.build(), region_ir, projection, phase_timings


def _periodic_regions_with_inner_loops(
    execution_plan: ExecutionRegionPlan,
) -> tuple[str, ...]:
    """Return periodic macros TileSight cannot represent without flattening."""

    nodes = {item.node_id: item for item in execution_plan.nodes}

    def descendants(node_id: str) -> tuple[ExecutionRegionNode, ...]:
        result: list[ExecutionRegionNode] = []
        pending = list(nodes[node_id].child_ids)
        while pending:
            child_id = pending.pop()
            child = nodes.get(child_id)
            if child is None:
                continue
            result.append(child)
            pending.extend(child.child_ids)
        return tuple(result)

    return tuple(
        item.node_id
        for item in execution_plan.nodes
        if item.kind == "periodic_loop"
        and any(
            child.kind in {"finite_loop", "periodic_loop", "persistent_loop"}
            for child in descendants(item.node_id)
        )
    )


def _build_static_official_ir(
    source_dag: SourceDAG,
    work_phases: dict[str, SourceWorkPhase],
    timings: dict[str, Any],
    periodic_projection: TileSightPeriodicProjection,
    loaded: LoadedTileSight,
) -> tuple[Any, Any, SourceRegionProjection, tuple[PhaseTimingBinding, ...]]:
    if len(periodic_projection.loops) != 1:
        raise ValueError("static native v1 requires exactly one periodic loop")
    loop_evidence = periodic_projection.loops[0]
    if loop_evidence.status != "complete" or loop_evidence.dag is None:
        raise ValueError(loop_evidence.reason or "periodic loop is unsupported")
    if type(loop_evidence.iterations) is not int:
        raise ValueError("static native finite witness needs concrete iterations")
    annotation = next(
        item
        for item in source_dag.graph.periodic_annotations
        if item.id == loop_evidence.annotation_id
    )
    if annotation.boundary_anchor_phase_id is None:
        raise ValueError("finite witness needs a source boundary anchor phase")
    prologue_ids, periodic_ids, epilogue_ids = _partition_static_phases(
        source_dag,
        loop_evidence.phase_ids,
        active_phase_ids=frozenset(work_phases),
        semantic_loop_ids=annotation.semantic_loop_ids,
    )
    semantic_launch = source_dag.bundle.semantic.launch
    if semantic_launch is None:
        raise ValueError("static native projection needs one semantic launch")
    if any(type(value) is not int or value <= 0 for value in semantic_launch.grid):
        raise ValueError("static native projection needs a concrete positive work grid")
    if any(type(value) is not int or value <= 0 for value in semantic_launch.block):
        raise ValueError("static native projection needs a concrete positive block")

    frontend = loaded.modules["tilesight.tilesight_new_api.frontend"]
    ir_module = loaded.modules["tilesight.tilesight_new_api.ir"]
    regions = loaded.modules["tilesight.tilesight_new_api.regions"]
    kernel_name = source_dag.bundle.semantic.kernel_id.replace("/", ".")
    kernel = frontend.Kernel(kernel_name)
    launch = kernel.launch(
        work_grid=tuple(semantic_launch.grid),
        physical_grid=tuple(semantic_launch.grid),
        threads=prod(semantic_launch.block),
        cluster=(1,),
        residency=1,
        scheduler="static",
        name="main",
    )
    loop = launch.periodic(
        "source_periodic",
        iterations=loop_evidence.iterations,
        stages=loop_evidence.stages,
    )
    graph_actors = {item.id: item for item in source_dag.graph.actors}
    phase_records = {item.id: item for item in source_dag.graph.phases}
    actors: dict[str, Any] = {}
    periodic_phases: dict[str, Any] = {}
    for phase_id in periodic_ids:
        actor_id = phase_records[phase_id].actor_id
        if actor_id not in actors:
            role = graph_actors[actor_id].role
            actors[actor_id] = loop.actor(
                actor_id,
                execution_scope="cta",
                execution_domain=ir_module.ExecutionDomain(
                    "cta", provenance=f"source_{role}"
                ),
            )
        periodic_phases[phase_id] = actors[actor_id].phase(
            phase_id,
            work=_phase_work(loaded, work_phases[phase_id]),
            timing=timings[phase_id],
        )

    standalone: dict[str, Any] = {}
    for phase_id in (*prologue_ids, *epilogue_ids):
        standalone[phase_id] = ir_module.Phase(
            name=phase_id,
            actor="source_standalone",
            owner=f"{kernel_name}/standalone",
            work=_phase_work(loaded, work_phases[phase_id]),
            timing=timings[phase_id],
        )

    periodic_body = _sequence(
        regions,
        "source_periodic_body",
        tuple(regions.PhaseRegion(periodic_phases[item]) for item in periodic_ids),
    )
    assert periodic_body is not None
    prologue = _sequence(
        regions,
        "source_prologue",
        tuple(regions.PhaseRegion(standalone[item]) for item in prologue_ids),
    )
    epilogue = _sequence(
        regions,
        "source_epilogue",
        tuple(regions.PhaseRegion(standalone[item]) for item in epilogue_ids),
    )
    region_ir = regions.LoopRegion(
        "source_finite_periodic",
        trip_count=loop_evidence.iterations,
        body=periodic_body,
        prologue=prologue,
        epilogue=epilogue,
        periodic_axis=regions.PeriodicAxisIR(
            dag=loop_evidence.dag,
            liveness_loop_name="source_periodic",
            boundary_anchor_phase=annotation.boundary_anchor_phase_id,
        ),
    )
    projection = _static_region_projection(
        source_dag, prologue_ids, periodic_ids, epilogue_ids, annotation
    )
    phase_timings = tuple(
        PhaseTimingBinding(
            source_phase_id=phase_id,
            occurrence_id=_static_occurrence_id(role, index, phase_id),
            role=role,  # type: ignore[arg-type]
            latency_s=float(timings[phase_id].latency),
            resources=tuple(
                (item.resource, float(item.service_time), float(item.offset))
                for item in timings[phase_id].resources
            ),
            operation_status="complete",
            memory_status="complete_or_not_applicable",
        )
        for role, phase_ids in (
            ("prologue", prologue_ids),
            ("periodic", periodic_ids),
            ("epilogue", epilogue_ids),
        )
        for index, phase_id in enumerate(phase_ids)
    )
    region_occurrences = {
        item.occurrence_id for item in projection.regions if item.occurrence_id
    }
    timing_occurrences = {item.occurrence_id for item in phase_timings}
    if region_occurrences != timing_occurrences:
        raise ValueError("static Region/Timing occurrence ledgers disagree")
    return kernel.build(), region_ir, projection, phase_timings


def _build_serial_official_ir(
    source_dag: SourceDAG,
    work_phases: dict[str, SourceWorkPhase],
    timings: dict[str, Any],
    loaded: LoadedTileSight,
    launch_grid: tuple[int, int, int] | None = None,
    launch_block: tuple[int, int, int] | None = None,
) -> tuple[Any, Any, SourceRegionProjection, tuple[PhaseTimingBinding, ...]]:
    """Build an official finite model when no periodic proof exists."""

    semantic_launch = source_dag.bundle.semantic.launch
    if semantic_launch is None:
        raise ValueError("serialized official projection needs one semantic launch")
    grid = launch_grid or semantic_launch.grid
    block = launch_block or semantic_launch.block
    if any(type(value) is not int or value <= 0 for value in grid):
        raise ValueError(
            "serialized official projection needs a concrete positive work grid"
        )
    if any(type(value) is not int or value <= 0 for value in block):
        raise ValueError(
            "serialized official projection needs a concrete positive block"
        )

    frontend = loaded.modules["tilesight.tilesight_new_api.frontend"]
    ir_module = loaded.modules["tilesight.tilesight_new_api.ir"]
    regions = loaded.modules["tilesight.tilesight_new_api.regions"]
    kernel_name = source_dag.bundle.semantic.kernel_id.replace("/", ".")
    kernel = frontend.Kernel(kernel_name)
    launch = kernel.launch(
        work_grid=tuple(grid),
        physical_grid=tuple(grid),
        threads=prod(block),
        cluster=(1,),
        residency=1,
        scheduler="static",
        name="main",
    )
    # TileSight's frontend requires a loop container.  iterations=1 is only a
    # structural container; RegionIR deliberately has no PeriodicAxisIR.
    loop = launch.periodic("source_structural", iterations=1, stages=1)
    actor = loop.actor(
        "source_serial",
        execution_scope="cta",
        execution_domain=ir_module.ExecutionDomain(
            "cta", provenance="source_program_order"
        ),
    )
    phase_order = _phase_order(source_dag)
    official_phases = {
        phase_id: actor.phase(
            phase_id,
            work=_phase_work(loaded, work_phases[phase_id]),
            timing=timings[phase_id],
        )
        for phase_id in phase_order
    }
    body = _sequence(
        regions,
        "source_serial_body",
        tuple(regions.PhaseRegion(official_phases[item]) for item in phase_order),
    )
    if body is None:
        raise ValueError("serialized official projection has no phase")
    region_ir = regions.LoopRegion(
        "source_serial_finite",
        trip_count=1,
        body=body,
        periodic_axis=None,
    )
    phase_by_id = {item.id: item for item in source_dag.graph.phases}
    region_records = tuple(
        SourceRegionEvidence(
            region_id=f"source.serialized.phase.{index}",
            kind="phase",
            child_ids=(),
            source_region_ids=phase_by_id[phase_id].semantic_region_ids,
            source_phase_id=phase_id,
            occurrence_id=_static_occurrence_id("serialized", index, phase_id),
        )
        for index, phase_id in enumerate(phase_order)
    )
    root = SourceRegionEvidence(
        region_id="source.serialized.root",
        kind="sequence",
        child_ids=tuple(item.region_id for item in region_records),
        source_region_ids=(source_dag.graph.root_execution_region_id,),
    )
    projection = SourceRegionProjection(
        root_region_id=root.region_id,
        regions=(*region_records, root),
        phase_ids=phase_order,
        periodic_region_ids=(),
        axis_ownership=_axis_ownership(source_dag),
    )
    bindings = tuple(
        PhaseTimingBinding(
            source_phase_id=phase_id,
            occurrence_id=_static_occurrence_id("serialized", index, phase_id),
            role="serialized",
            latency_s=float(timings[phase_id].latency),
            resources=tuple(
                (item.resource, float(item.service_time), float(item.offset))
                for item in timings[phase_id].resources
            ),
            operation_status="complete_or_not_applicable",
            memory_status="complete_or_not_applicable",
        )
        for index, phase_id in enumerate(phase_order)
    )
    return kernel.build(), region_ir, projection, bindings


def _order_result(
    value: Any,
    mode: str,
    periodic_ii_s: float,
    *,
    boundary_anchor_phase: str,
    max_finite_iterations: int,
    search_complete: bool | None,
    resource_orders: tuple[tuple[str, tuple[str, ...]], ...],
) -> FiniteOrderResult:
    def periodic_scope(region: Any) -> str | None:
        if getattr(region, "strategy", None) == "periodic_finite_witness":
            return str(region.estimate_scope)
        for child in getattr(region, "children", ()):
            found = periodic_scope(child)
            if found is not None:
                return found
        return None

    estimate_scope = periodic_scope(value.region) or str(value.region.estimate_scope)
    return FiniteOrderResult(
        ii_mode=mode,  # type: ignore[arg-type]
        periodic_ii_s=periodic_ii_s,
        kernel_body_s=float(value.kernel_body_s),
        per_work_unit_s=float(value.per_work_unit_s),
        resident_group_s=float(value.resident_group_s),
        tail_wave_s=float(value.tail_wave_s),
        waves=int(value.grid.waves),
        full_waves=int(value.grid.full_waves),
        tail_work_units=int(value.grid.tail_work_units),
        tail_factor=float(value.grid.tail_factor),
        boundary_policy="finite_witness",
        estimate_scope=str(estimate_scope),
        official_callable="tilesight.tilesight_new_api.native_executor.model_native",
        assumptions=(
            "one resident CTA per H200 SM",
            "semantic launch grid equals physical static grid",
            "kernel launch and host dispatch are excluded",
        ),
        boundary_anchor_phase=boundary_anchor_phase,
        max_finite_iterations=max_finite_iterations,
        search_complete=search_complete,
        resource_orders=resource_orders,
        _result=value,
    )


@dataclass(frozen=True)
class _PersistentStructure:
    assignment: PersistentAssignmentProjection
    setup_phase_ids: tuple[str, ...]
    finalize_phase_ids: tuple[str, ...]
    iteration_phase_ids: tuple[tuple[tuple[int, int], tuple[str, ...]], ...]
    cta_boundary_phase_ids: tuple[str, ...]
    assignment_boundary_phase_ids: tuple[str, ...]
    guarded_excluded_phase_ids: tuple[str, ...]

    def phases_for_iteration(self, loop_range: int, n_idx: int) -> tuple[str, ...]:
        return dict(self.iteration_phase_ids)[(loop_range, n_idx)]


def _persistent_branch_proofs(
    source_dag: SourceDAG,
) -> tuple[
    tuple[GuardedAlternativeEvidence, ...],
    dict[str, str],
]:
    """Reconstruct cost-free branch proofs from the same semantic facts.

    The resolved graph intentionally preserves source branch phases.  For a
    proved two-slot parity alternative we retain one representative phase for
    cost and scheduling, while keeping the proof and excluded phase IDs in the
    public projection.  Actor partitions are not collapsed here.
    """

    from ...lowering.topology import SemanticStructuralDeriver

    phase_views = PhaseFactIndex.build(source_dag.bundle).views()
    resolved_by_operation = {
        operation.id: view.phase_id
        for view in phase_views
        for operation in view.semantic_operations
        if operation.id in view.direct_semantic_fact_ids
    }
    branch_proofs = SemanticStructuralDeriver().prove_branches(
        semantic=source_dag.bundle.semantic,
        phase_by_operation=resolved_by_operation,
    )
    if branch_proofs.unresolved:
        raise SourceStructureUnsupported(
            "persistent branch proof projection is incomplete: "
            + "; ".join(branch_proofs.unresolved)
        )
    resolution_by_control = {
        item.control_fact_id: item for item in branch_proofs.resolutions
    }
    result = []
    for operations, control_id in branch_proofs.guarded_groups:
        resolved = tuple(resolved_by_operation[item.id] for item in operations)
        control = resolution_by_control.get(control_id)
        if control is None or control.policy != "guarded_equivalent":
            raise SourceStructureUnsupported(
                "guarded-equivalent phase has no branch proof"
            )
        result.append(
            GuardedAlternativeEvidence(
                control_fact_id=control.control_fact_id,
                representative_phase_id=resolved[0],
                excluded_phase_ids=resolved[1:],
                source_operation_ids=tuple(item.id for item in operations),
                proof_evidence_ids=control.evidence_ids,
            )
        )
    return tuple(result), {
        control_id: item.policy for control_id, item in resolution_by_control.items()
    }


def _persistent_structure(source_dag: SourceDAG) -> _PersistentStructure:
    semantic = source_dag.bundle.semantic
    graph = source_dag.graph
    facts = SourceSemanticIndex(semantic)
    guarded_alternatives, branch_policies = _persistent_branch_proofs(source_dag)
    representative_phases = {
        item.representative_phase_id for item in guarded_alternatives
    }
    excluded_phases = {
        phase_id
        for item in guarded_alternatives
        for phase_id in item.excluded_phase_ids
    }
    persistent = tuple(
        sorted(
            (item for item in semantic.loops if item.persistent),
            key=lambda item: facts.preorder[item.region_id],
        )
    )
    if not persistent:
        raise SourceStructureUnsupported(
            "persistent projection requires persistent source loops"
        )
    symbolic = tuple(
        item for item in semantic.loops if item.trip_count_expr_id is not None
    )
    n_loops = tuple(
        next(
            item
            for item in symbolic
            if facts.descendant(item.region_id, outer.region_id)
        )
        for outer in persistent
    )
    sub_loops = []
    for outer, n_loop in zip(persistent, n_loops, strict=True):
        candidates = tuple(
            item
            for item in semantic.loops
            if item.loop_kind == "finite"
            and item.trip_count is not None
            and facts.descendant(n_loop.region_id, item.region_id)
            and facts.descendant(item.region_id, outer.region_id)
        )
        if not candidates:
            raise SourceStructureUnsupported(
                "persistent actor has no finite sub-work loop"
            )
        sub_loops.append(
            max(candidates, key=lambda item: len(facts.ancestors(item.region_id)))
        )
    sub_counts = {item.trip_count for item in sub_loops}
    if len(sub_counts) != 1 or None in sub_counts:
        raise SourceStructureUnsupported(
            "persistent actors disagree on sub-work multiplicity"
        )
    sub_count = next(iter(sub_counts))
    assert type(sub_count) is int
    if semantic.launch is None or type(semantic.launch.grid[0]) is not int:
        raise SourceStructureUnsupported(
            "persistent projection needs a concrete physical CTA grid"
        )
    physical_ctas = semantic.launch.grid[0]
    block_axes = tuple(
        item for item in semantic.axes if item.binding_tag == "blockIdx.x"
    )
    if len(block_axes) != 1:
        raise SourceStructureUnsupported(
            "persistent projection needs one blockIdx.x axis"
        )
    block_variable = block_axes[0].name

    valid_by_actor = []
    for outer in persistent:
        if type(outer.trip_count) is not int:
            raise SourceStructureUnsupported(
                "persistent assignment wave count is unresolved"
            )
        controls = tuple(
            facts.controls[item]
            for item in outer.exit_control_ids
            if item in facts.controls
        )
        if len(controls) != 1 or controls[0].condition_expr_id is None:
            raise SourceStructureUnsupported(
                "persistent loop has no unique exit expression"
            )
        if outer.axis_id is None:
            raise SourceStructureUnsupported("persistent loop has no assignment axis")
        outer_variable = facts.axes[outer.axis_id].name
        valid = []
        for wave in range(outer.trip_count):
            for block in range(physical_ctas):
                should_exit = facts.evaluate_expression(
                    controls[0].condition_expr_id,
                    {outer_variable: wave, block_variable: block},
                )
                if not should_exit:
                    valid.append((wave, block))
        valid_by_actor.append(tuple(valid))
    if len(set(valid_by_actor)) != 1:
        raise SourceStructureUnsupported(
            "persistent actors disagree on assignment order"
        )
    valid_assignments = valid_by_actor[0]
    if tuple(
        wave * physical_ctas + block for wave, block in valid_assignments
    ) != tuple(range(len(valid_assignments))):
        raise SourceStructureUnsupported(
            "persistent assignments are not a gap-free prefix"
        )

    reference_outer = persistent[0]
    reference_sub = sub_loops[0]
    reference_n = n_loops[0]
    if (
        reference_outer.axis_id is None
        or reference_sub.axis_id is None
        or reference_n.trip_count_expr_id is None
    ):
        raise SourceStructureUnsupported(
            "persistent reference loops lack source expressions"
        )
    outer_variable = facts.axes[reference_outer.axis_id].name
    sub_variable = facts.axes[reference_sub.axis_id].name
    class_counts: Counter[int] = Counter()
    cta_sequences: list[list[PersistentAssignmentEvidence]] = [
        [] for _ in range(physical_ctas)
    ]
    for assignment_id, (wave, block) in enumerate(valid_assignments):
        loop_ranges = []
        for sub_index in range(sub_count):
            loop_range = facts.evaluate_expression(
                reference_n.trip_count_expr_id,
                {
                    outer_variable: wave,
                    block_variable: block,
                    sub_variable: sub_index,
                },
            )
            if loop_range <= 0:
                raise SourceStructureUnsupported(
                    "persistent inner loop range must be positive"
                )
            loop_ranges.append(loop_range)
            class_counts[loop_range] += 1
        cta_sequences[block].append(
            PersistentAssignmentEvidence(
                assignment_id,
                block,
                wave,
                tuple(loop_ranges),
            )
        )

    phase_views = {
        item.phase_id: item for item in PhaseFactIndex.build(source_dag.bundle).views()
    }
    ordered_phase_ids = tuple(item.id for item in graph.phases)

    phase_by_id = {item.id: item for item in graph.phases}
    phase_region_map: dict[str, tuple[str, ...]] = {}
    phase_operation_map: dict[str, tuple[Any, ...]] = {}
    for phase_id, view in phase_views.items():
        phase = phase_by_id[phase_id]
        operations = tuple(
            item
            for item in view.semantic_operations
            if item.id in view.direct_semantic_fact_ids
        )
        direct = tuple(item.region_id for item in operations)
        phase_region_map[phase_id] = tuple(
            dict.fromkeys((*direct, *phase.semantic_region_ids))
        )
        phase_operation_map[phase_id] = operations

    def phase_regions(phase_id: str) -> tuple[str, ...]:
        return phase_region_map[phase_id]

    def enabled(phase_id: str, bindings: dict[str, int]) -> bool:
        if phase_id in excluded_phases:
            return False
        operations = phase_operation_map[phase_id]
        regions = (
            tuple(item.region_id for item in operations)
            if operations
            else phase_regions(phase_id)
        )
        for region_id in regions:
            region_is_enabled = True
            for (
                control_id,
                expression_id,
                expected,
            ) in facts.branch_controls_by_region.get(region_id, ()):
                variables = facts.expression_variables(expression_id)
                if variables and all(name in bindings for name in variables):
                    if (
                        bool(facts.evaluate_expression(expression_id, bindings))
                        != expected
                    ):
                        region_is_enabled = False
                        break
                    continue
                policy = branch_policies.get(control_id, "unresolved")
                if policy == "guarded_equivalent":
                    if phase_id not in representative_phases:
                        region_is_enabled = False
                        break
                elif policy in {
                    "actor_partition",
                    "persistent_scheduler",
                    "data_predicate",
                }:
                    continue
                else:
                    raise SourceStructureUnsupported(
                        "persistent phase has an unresolved executable branch: "
                        f"phase={phase_id} control={control_id} policy={policy}"
                    )
            if region_is_enabled:
                return True
        return False

    iteration_cache = []
    n_variables = tuple(
        facts.axes[item.axis_id].name for item in n_loops if item.axis_id is not None
    )
    for loop_range in sorted(class_counts):
        for n_idx in range(loop_range):
            bindings = {name: n_idx for name in n_variables}
            bindings["loop_range"] = loop_range
            selected = []
            for phase_id in ordered_phase_ids:
                regions = phase_regions(phase_id)
                if any(
                    facts.descendant(region_id, n_loop.region_id)
                    for region_id in regions
                    for n_loop in n_loops
                ) and enabled(phase_id, bindings):
                    selected.append(phase_id)
            iteration_cache.append(((loop_range, n_idx), tuple(selected)))

    setup: set[str] = set()
    finalize: set[str] = set()
    for sub_loop, n_loop in zip(sub_loops, n_loops, strict=True):
        n_position = facts.preorder[n_loop.region_id]
        for phase_id in ordered_phase_ids:
            regions = phase_regions(phase_id)
            inside_sub = tuple(
                item for item in regions if facts.descendant(item, sub_loop.region_id)
            )
            if not inside_sub or any(
                facts.descendant(item, n_loop.region_id) for item in inside_sub
            ):
                continue
            if min(facts.preorder[item] for item in inside_sub) < n_position:
                setup.add(phase_id)
            else:
                finalize.add(phase_id)
    if any(
        item.loop_kind != "finite"
        or item.trip_count != sub_count
        or item.axis_id is None
        or facts.axes[item.axis_id].binding_tag is not None
        for item in sub_loops
    ):
        raise SourceStructureUnsupported(
            "persistent sub-work loop is not a sequential finite loop"
        )
    drain_control_ids = tuple(
        dict.fromkeys(
            control.id
            for phase_id in ordered_phase_ids
            if phase_id in finalize
            for control in phase_views[phase_id].semantic_controls
            if control.id in phase_views[phase_id].direct_semantic_fact_ids
            and control.kind in {"wait", "fence", "sync", "barrier"}
        )
    )
    consumer_sub_loops = tuple(
        sub_loop
        for sub_loop in sub_loops
        if any(
            operation.kind == "contraction"
            and facts.descendant(operation.region_id, sub_loop.region_id)
            for operation in semantic.operations
        )
    )
    drained_consumer_sub_loops = {
        sub_loop.id
        for sub_loop in consumer_sub_loops
        if any(
            control.id in drain_control_ids
            and control.control_identity == "tl.wait_wgmma"
            and len(control.token_expr_ids) == 1
            and facts.evaluate_expression(control.token_expr_ids[0], {}) == 0
            and facts.descendant(control.region_id, sub_loop.region_id)
            for control in semantic.controls
        )
    }
    if not consumer_sub_loops or drained_consumer_sub_loops != {
        item.id for item in consumer_sub_loops
    }:
        raise SourceStructureUnsupported(
            "persistent sub-work has no drain witness for every consumer"
        )
    class_values = tuple(sorted(class_counts))
    external_axes = tuple(
        dict.fromkeys(
            item.axis_id
            for item in (*persistent, *sub_loops, *n_loops)
            if item.axis_id is not None
        )
    )
    assignment = PersistentAssignmentProjection(
        physical_cta_count=physical_ctas,
        logical_assignment_count=len(valid_assignments),
        subworks_per_assignment=sub_count,
        work_class_values=class_values,
        class_multiplicities=tuple(class_counts[item] for item in class_values),
        cta_assignment_sequences=tuple(tuple(item) for item in cta_sequences),
        persistent_loop_ids=tuple(item.id for item in persistent),
        subwork_loop_ids=tuple(item.id for item in sub_loops),
        iteration_loop_ids=tuple(item.id for item in n_loops),
        externally_iterated_axis_ids=external_axes,
        guarded_alternatives=guarded_alternatives,
        composition_evidence=(
            PersistentCompositionEvidence(
                scope="subwork",
                policy="drained_serial",
                semantic_loop_ids=tuple(item.id for item in sub_loops),
                completion_source=(
                    "adapter conservative serial composition after each consumer "
                    "locally executes tl.wait_wgmma(0); this does not prove a "
                    "whole-CTA producer/consumer/store drain"
                ),
                proof_fact_ids=tuple(
                    dict.fromkeys(
                        (*tuple(item.id for item in sub_loops), *drain_control_ids)
                    )
                ),
                evidence_scope="local_tensor_queue",
                source_proves_full_drain=False,
            ),
            PersistentCompositionEvidence(
                scope="assignment",
                policy="drained_serial",
                semantic_loop_ids=tuple(item.id for item in persistent),
                completion_source=(
                    "adapter conservative serial composition in persistent source order; "
                    "the source does not prove cross-actor assignment drain"
                ),
                proof_fact_ids=tuple(
                    dict.fromkeys(
                        (*tuple(item.id for item in persistent), *drain_control_ids)
                    )
                ),
                evidence_scope="source_control_order",
                source_proves_full_drain=False,
            ),
        ),
    )
    cta_boundary = tuple(
        phase_id
        for phase_id in ordered_phase_ids
        if phase_id not in excluded_phases
        and not any(
            facts.descendant(region_id, outer.region_id)
            for region_id in phase_regions(phase_id)
            for outer in persistent
        )
    )
    assignment_boundary = tuple(
        phase_id
        for phase_id in ordered_phase_ids
        if phase_id not in excluded_phases
        and any(
            facts.descendant(region_id, outer.region_id)
            for region_id in phase_regions(phase_id)
            for outer in persistent
        )
        and not any(
            facts.descendant(region_id, sub_loop.region_id)
            for region_id in phase_regions(phase_id)
            for sub_loop in sub_loops
        )
    )
    return _PersistentStructure(
        assignment,
        tuple(
            item
            for item in ordered_phase_ids
            if item in setup and item not in excluded_phases
        ),
        tuple(
            item
            for item in ordered_phase_ids
            if item in finalize and item not in excluded_phases
        ),
        tuple(iteration_cache),
        cta_boundary,
        assignment_boundary,
        tuple(sorted(excluded_phases)),
    )


def _digest_items(values: tuple[str, ...]) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def _digest_payload(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode(
            "utf-8"
        )
    ).hexdigest()


def _persistent_cost_context(
    source_dag: SourceDAG,
    loaded: LoadedTileSight,
    bindings: dict[str, object],
    external_axes: tuple[str, ...],
    source_work: SourceWorkProjection | None = None,
    buffer_shape_overrides: dict[str, tuple[int, ...]] | None = None,
    scalar_buffer_values: dict[str, int] | None = None,
) -> tuple[
    dict[str, SourceWorkPhase],
    dict[str, CombinedPhaseTimingEvidence],
    dict[str, Any],
    str,
    str,
]:
    work = source_work or project_source_work(
        source_dag,
        parameter_bindings=bindings,
        externally_iterated_axis_ids=external_axes,
        buffer_shape_overrides=buffer_shape_overrides,
        scalar_buffer_values=scalar_buffer_values,
    )
    operation = bind_source_operation_costs(
        source_dag,
        source_root=str(loaded.source_root),
        parameter_bindings=bindings,
        externally_iterated_axis_ids=external_axes,
        source_work=work,
    )
    memory = bind_source_memory_costs(
        source_dag,
        source_root=str(loaded.source_root),
        parameter_bindings=bindings,
        externally_iterated_axis_ids=external_axes,
        cache_policy="no_reuse_streaming",
        source_work=work,
    )
    evidence, timings = _combined_timings(source_dag, loaded, operation, memory)
    return (
        {item.phase_id: item for item in work.phases},
        evidence,
        timings,
        operation.digest(),
        memory.digest(),
    )


def _work_cost_signature(work: SourceWorkProjection) -> str:
    """Digest every cost-relevant projected Work fact, not branch outcomes."""

    def normalized(value: object) -> object:
        if isinstance(value, dict):
            return {
                key: normalized(item)
                for key, item in value.items()
                if key != "parameter_bindings"
            }
        if isinstance(value, (list, tuple)):
            return [normalized(item) for item in value]
        return value

    return _digest_payload(normalized(asdict(work)))


def _persistent_dag(
    source_dag: SourceDAG,
    phase_ids: tuple[str, ...],
    names: dict[str, str],
    timings: dict[str, Any],
    loaded: LoadedTileSight,
) -> tuple[Any, tuple[str, ...]]:
    periodic = loaded.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    selected = set(phase_ids)
    semantic_index = SourceSemanticIndex(source_dag.bundle.semantic)
    persistent_loops = tuple(
        item for item in source_dag.bundle.semantic.loops if item.persistent
    )
    phase_partitions: dict[str, str | None] = {}
    for view in PhaseFactIndex.build(source_dag.bundle).views():
        regions = tuple(
            dict.fromkeys(
                (
                    *(item.region_id for item in view.semantic_operations),
                    *(item.region_id for item in view.semantic_controls),
                    *view.phase.semantic_region_ids,
                )
            )
        )
        owners = {
            loop.id
            for loop in persistent_loops
            for region_id in regions
            if semantic_index.descendant(region_id, loop.region_id)
        }
        phase_partitions[view.phase_id] = (
            next(iter(owners)) if len(owners) == 1 else None
        )
    dependencies = []
    seen_dependencies = set()
    for item in (*source_dag.graph.dependencies, *source_dag.graph.carries):
        if item.source_phase_id not in selected or item.target_phase_id not in selected:
            continue
        if (
            getattr(item, "kind", None) == "program_order"
            and phase_partitions[item.source_phase_id]
            != phase_partitions[item.target_phase_id]
        ):
            # Lexical order between mutually exclusive thread partitions is
            # presentation order, not CTA execution order.
            continue
        key = (
            names[item.source_phase_id],
            names[item.target_phase_id],
            item.iteration_distance,
        )
        if key in seen_dependencies:
            continue
        seen_dependencies.add(key)
        dependencies.append(
            periodic.Dependency(
                key[0],
                key[1],
                iteration_distance=key[2],
                name=item.id,
            )
        )
    tokens = []
    skipped_tokens = []
    for item in source_dag.graph.pipeline_buffers:
        producers = tuple(
            value for value in item.producer_phase_ids if value in selected
        )
        consumers = tuple(
            value for value in item.consumer_phase_ids if value in selected
        )
        if not producers or not consumers:
            continue
        capacity = item.capacity
        if capacity is None and len(item.semantic_buffer_ids) > 1:
            capacity = len(item.semantic_buffer_ids)
        if capacity is None and len(item.producer_phase_ids) > 1:
            capacity = len(item.producer_phase_ids)
        if len(producers) != 1 or type(capacity) is not int:
            skipped_tokens.append(item.id)
            continue
        # TileSight TokenBuffer has one release endpoint.  Replicating the
        # same producer credit for every consumer is the exact all-consumers
        # release condition: the producer can reuse a slot only after every
        # consumer stream has returned one credit.
        for index, consumer in enumerate(consumers):
            tokens.append(
                periodic.TokenBuffer(
                    f"{item.id}.consumer{index}",
                    names[producers[0]],
                    names[consumer],
                    capacity,
                )
            )
    resource_map = {
        "tensor_core": "tensor",
        "cuda_core": "cuda",
        "sfu": "sfu",
        "tma": "tma",
        "shared_memory": "smem",
        "tensor_memory": "tmem",
        "l2": "l2",
        "dram": "ddr",
        "barrier": "barrier",
    }
    fixed_orders = []
    for item in source_dag.graph.resource_orders:
        phases = tuple(names[value] for value in item.phase_ids if value in selected)
        if item.policy == "fixed" and phases:
            fixed_orders.append(
                periodic.FixedResourceOrder(resource_map[item.resource], phases)
            )
    dag = periodic.PeriodicDAG(
        phases=tuple(
            periodic.Phase(
                names[phase_id],
                timings[phase_id].latency,
                tuple(
                    periodic.ResourceUse(item.resource, item.service_time, item.offset)
                    for item in timings[phase_id].resources
                ),
            )
            for phase_id in phase_ids
        ),
        dependencies=tuple(dependencies),
        token_buffers=tuple(tokens),
        fixed_resource_orders=tuple(fixed_orders),
    )
    return dag, tuple(skipped_tokens)


def _model_persistent_class(
    source_dag: SourceDAG,
    structure: _PersistentStructure,
    loop_range: int,
    loaded: LoadedTileSight,
    base_bindings: dict[str, object],
    schedule_cache: dict[
        tuple[object, ...],
        tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]], bool],
    ],
    cost_context_cache: dict[str, tuple[Any, ...]],
    buffer_shape_overrides: dict[str, tuple[int, ...]] | None,
    scalar_buffer_values: dict[str, int] | None,
) -> tuple[PersistentClassTiming, tuple[PhaseTimingBinding, ...], tuple[str, ...]]:
    first_ids = tuple(
        dict.fromkeys(
            (
                *structure.setup_phase_ids,
                *structure.phases_for_iteration(loop_range, 0),
            )
        )
    )
    if loop_range >= 3:
        variants = {
            structure.phases_for_iteration(loop_range, n_idx)
            for n_idx in range(1, loop_range - 1)
        }
        if len(variants) != 1:
            raise ValueError("persistent steady-middle iterations are not homogeneous")
        middle_ids = next(iter(variants))
    else:
        middle_ids = ()
    last_ids = (
        structure.phases_for_iteration(loop_range, loop_range - 1)
        if loop_range >= 2
        else ()
    )
    finalize_ids = structure.finalize_phase_ids
    external_axes = structure.assignment.externally_iterated_axis_ids
    context_cache = {}

    def context(n_idx: int):
        key = (loop_range, n_idx)
        if key not in context_cache:
            bindings = {
                **base_bindings,
                "loop_range": loop_range,
                "n_idx": n_idx,
            }
            projected_work = project_source_work(
                source_dag,
                parameter_bindings=bindings,
                externally_iterated_axis_ids=external_axes,
                buffer_shape_overrides=buffer_shape_overrides,
                scalar_buffer_values=scalar_buffer_values,
            )
            work_key = _work_cost_signature(projected_work)
            if work_key not in cost_context_cache:
                cost_context_cache[work_key] = _persistent_cost_context(
                    source_dag,
                    loaded,
                    bindings,
                    external_axes,
                    projected_work,
                    buffer_shape_overrides,
                    scalar_buffer_values,
                )
            context_cache[key] = cost_context_cache[work_key]
        return context_cache[key]

    first = context(0)
    middle = context(1) if middle_ids else first
    last = context(loop_range - 1) if last_ids else first
    finalize = last
    frontend = loaded.modules["tilesight.tilesight_new_api.frontend"]
    ir_module = loaded.modules["tilesight.tilesight_new_api.ir"]
    regions = loaded.modules["tilesight.tilesight_new_api.regions"]
    kernel = frontend.Kernel(f"persistent_source_class_{loop_range}")
    periodic = loaded.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    semantic_launch = source_dag.bundle.semantic.launch
    if semantic_launch is None:
        raise ValueError("persistent class needs a semantic launch")
    launch = kernel.launch(
        work_grid=(1, 1, 1),
        physical_grid=(1, 1, 1),
        threads=prod(semantic_launch.block),
        cluster=(1,),
        residency=1,
        scheduler="source_persistent_class",
        name="main",
    )

    occurrence_bindings: list[PhaseTimingBinding] = []

    def standalone(
        role: str,
        phase_ids: tuple[str, ...],
        cost_context: tuple[Any, ...],
    ) -> tuple[Any, ...]:
        work, evidence, timings = cost_context[:3]
        result = []
        for index, phase_id in enumerate(phase_ids):
            occurrence = (
                f"class{loop_range}.{role}.{index}.{phase_id.replace(':', '.')}"
            )
            result.append(
                ir_module.Phase(
                    occurrence,
                    f"source_{role}",
                    f"persistent_source_class_{loop_range}/{role}",
                    _phase_work(loaded, work[phase_id]),
                    timings[phase_id],
                )
            )
            item = evidence[phase_id]
            occurrence_bindings.append(
                PhaseTimingBinding(
                    phase_id,
                    occurrence,
                    role,  # type: ignore[arg-type]
                    float(timings[phase_id].latency),
                    tuple(
                        (
                            resource.resource,
                            float(resource.service_time),
                            float(resource.offset),
                        )
                        for resource in timings[phase_id].resources
                    ),
                    item.operation_status,
                    item.memory_status,
                )
            )
        return tuple(result)

    first_phases = standalone("first", first_ids, first)
    last_phases = standalone("last", last_ids, last)
    finalize_phases = standalone("finalize", finalize_ids, finalize)
    search_config = periodic.SearchConfig(
        strategy="beam",
        beam_width=2,
        max_orders_per_resource=4,
        binary_search_steps=24,
    )

    def scheduled_segment_regions(
        label: str,
        phase_ids: tuple[str, ...],
        phase_objects: tuple[Any, ...],
        cost_context: tuple[Any, ...],
    ) -> tuple[
        dict[str, Any],
        bool,
        tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]],
    ]:
        """Build a one-iteration fused actor DAG for a finite boundary."""

        if not phase_ids:
            return {}, True, ({}, {})
        segment_loop = launch.periodic(label, iterations=1, stages=1)
        segment_actor = segment_loop.actor(
            f"{label}_fused_actors",
            execution_scope="cta",
            execution_domain=ir_module.ExecutionDomain(
                "cta", provenance="source_persistent_boundary_fusion"
            ),
        )
        phase_objects = tuple(
            segment_actor.phase(
                phase.name,
                work=_phase_work(loaded, cost_context[0][phase_id]),
                timing=cost_context[2][phase_id],
            )
            for phase_id, phase in zip(phase_ids, phase_objects, strict=True)
        )
        names = {
            phase_id: phase.name
            for phase_id, phase in zip(phase_ids, phase_objects, strict=True)
        }
        dag, skipped = _persistent_dag(
            source_dag, phase_ids, names, cost_context[2], loaded
        )
        # A finite boundary is evaluated exactly once.  TokenBuffer encodes a
        # cross-iteration slot-reuse recurrence, so it has no constraint to
        # contribute here; ordinary producer/consumer dependencies remain.
        # The same applies to a source buffer whose steady-state capacity is
        # unresolved: no second boundary occurrence can acquire that slot.
        if dag.token_buffers or skipped:
            dag = periodic.PeriodicDAG(
                phases=dag.phases,
                dependencies=dag.dependencies,
                fixed_resource_orders=dag.fixed_resource_orders,
            )
        # Boundary phases do not repeat, so choose one deterministic
        # dependency-respecting order for every contended resource instead of
        # searching cyclic steady-state orders that have no boundary meaning.
        presentation = {item.name: index for index, item in enumerate(dag.phases)}
        successors = {item.name: [] for item in dag.phases}
        indegree = {item.name: 0 for item in dag.phases}
        for dependency in dag.dependencies:
            if dependency.iteration_distance != 0:
                continue
            successors[dependency.source].append(dependency.target)
            indegree[dependency.target] += 1
        ready = sorted(
            (name for name, value in indegree.items() if value == 0),
            key=presentation.__getitem__,
        )
        topological = []
        while ready:
            name = ready.pop(0)
            topological.append(name)
            for target in successors[name]:
                indegree[target] -= 1
                if indegree[target] == 0:
                    ready.append(target)
                    ready.sort(key=presentation.__getitem__)
        if len(topological) != len(dag.phases):
            raise ValueError(f"persistent {label} boundary dependencies are cyclic")
        order_rank = {name: index for index, name in enumerate(topological)}
        resource_users: dict[str, list[str]] = {}
        for phase in dag.phases:
            for resource in phase.resources:
                resource_users.setdefault(resource.resource, []).append(phase.name)
        dag = periodic.PeriodicDAG(
            phases=dag.phases,
            dependencies=dag.dependencies,
            fixed_resource_orders=tuple(
                periodic.FixedResourceOrder(
                    resource,
                    tuple(sorted(users, key=order_rank.__getitem__)),
                )
                for resource, users in sorted(resource_users.items())
            ),
        )
        name_to_source = {value: key for key, value in names.items()}
        schedule_key = (
            "finite_segment",
            phase_ids,
            tuple(
                (
                    phase_id,
                    float(cost_context[2][phase_id].latency),
                    tuple(
                        (
                            item.resource,
                            float(item.service_time),
                            float(item.offset),
                        )
                        for item in cost_context[2][phase_id].resources
                    ),
                )
                for phase_id in phase_ids
            ),
            tuple(
                (item.source, item.target, item.iteration_distance)
                for item in dag.dependencies
            ),
            tuple(
                (item.name, item.acquire, item.release, item.capacity)
                for item in dag.token_buffers
            ),
        )
        cached_orders = schedule_cache.get(schedule_key)
        if cached_orders is None:
            try:
                envelope = periodic.schedule_periodic_dag(dag, search_config)
            except Exception as error:
                raise ValueError(
                    f"persistent {label} scheduling failed: {error}"
                ) from error

            def source_orders(witness: Any) -> dict[str, tuple[str, ...]]:
                return {
                    resource: tuple(name_to_source[name] for name in order)
                    for resource, order in witness.resource_orders.items()
                }

            cached_orders = (
                source_orders(envelope.best),
                source_orders(envelope.worst),
                bool(envelope.search_complete),
            )
            schedule_cache[schedule_key] = cached_orders
        body = _sequence(
            regions,
            f"{label}_body",
            tuple(regions.PhaseRegion(item) for item in phase_objects),
        )
        assert body is not None
        result = {}
        for mode, orders in zip(
            ("periodic_best", "periodic_worst"), cached_orders[:2], strict=True
        ):
            endpoint = periodic.PeriodicDAG(
                phases=dag.phases,
                dependencies=dag.dependencies,
                token_buffers=dag.token_buffers,
                fixed_resource_orders=tuple(
                    periodic.FixedResourceOrder(
                        resource,
                        tuple(names[phase_id] for phase_id in order),
                    )
                    for resource, order in sorted(orders.items())
                ),
            )
            result[mode] = regions.LoopRegion(
                f"{label}_{mode}",
                trip_count=1,
                body=body,
                periodic_axis=regions.PeriodicAxisIR(
                    dag=endpoint,
                    liveness_loop_name=label,
                    boundary_anchor_phase=names[phase_ids[0]],
                ),
            )
        return result, cached_orders[2], (cached_orders[0], cached_orders[1])

    tail_pairs = tuple(
        dict(
            (
                *zip(last_ids, last_phases, strict=True),
                *zip(finalize_ids, finalize_phases, strict=True),
            )
        ).items()
    )
    tail_ids = tuple(item[0] for item in tail_pairs)
    tail_phases = tuple(item[1] for item in tail_pairs)
    first_regions, first_search_complete, first_orders = scheduled_segment_regions(
        f"class{loop_range}_first",
        first_ids,
        first_phases,
        first,
    )
    tail_regions, tail_search_complete, tail_orders = scheduled_segment_regions(
        f"class{loop_range}_tail",
        tail_ids,
        tail_phases,
        last,
    )
    middle_dag = None
    skipped_tokens: tuple[str, ...] = ()
    middle_ii: tuple[float, float] | None = None
    endpoint_dags: dict[str, Any] = {}
    search_complete: bool | None = None
    middle_cached_orders: (
        tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]], bool] | None
    ) = None
    if middle_ids:
        periodic_loop = launch.periodic(
            "steady_middle",
            iterations=loop_range - 2,
            stages=2,
        )
        actor = periodic_loop.actor(
            "source_fused_actors",
            execution_scope="cta",
            execution_domain=ir_module.ExecutionDomain(
                "cta", provenance="source_persistent_actor_fusion"
            ),
        )
        middle_names = {
            phase_id: (f"class{loop_range}.middle.{index}.{phase_id.replace(':', '.')}")
            for index, phase_id in enumerate(middle_ids)
        }
        middle_phases = {}
        for phase_id in middle_ids:
            middle_phases[phase_id] = actor.phase(
                middle_names[phase_id],
                work=_phase_work(loaded, middle[0][phase_id]),
                timing=middle[2][phase_id],
            )
            item = middle[1][phase_id]
            occurrence_bindings.append(
                PhaseTimingBinding(
                    phase_id,
                    middle_names[phase_id],
                    "middle",
                    float(middle[2][phase_id].latency),
                    tuple(
                        (
                            resource.resource,
                            float(resource.service_time),
                            float(resource.offset),
                        )
                        for resource in middle[2][phase_id].resources
                    ),
                    item.operation_status,
                    item.memory_status,
                )
            )
        middle_dag, skipped_tokens = _persistent_dag(
            source_dag, middle_ids, middle_names, middle[2], loaded
        )
        middle_body = _sequence(
            regions,
            f"class{loop_range}_middle_body",
            tuple(regions.PhaseRegion(middle_phases[item]) for item in middle_ids),
        )
        assert middle_body is not None
        name_to_source = {value: key for key, value in middle_names.items()}
        schedule_key = (
            middle_ids,
            tuple(
                (
                    phase_id,
                    float(middle[2][phase_id].latency),
                    tuple(
                        (
                            item.resource,
                            float(item.service_time),
                            float(item.offset),
                        )
                        for item in middle[2][phase_id].resources
                    ),
                )
                for phase_id in middle_ids
            ),
            tuple(
                (
                    item.source_phase_id,
                    item.target_phase_id,
                    item.iteration_distance,
                )
                for item in (*source_dag.graph.dependencies, *source_dag.graph.carries)
                if item.source_phase_id in middle_ids
                and item.target_phase_id in middle_ids
            ),
        )
        cached_orders = schedule_cache.get(schedule_key)
        if cached_orders is None:
            envelope = periodic.schedule_periodic_dag(middle_dag, search_config)

            def source_orders(witness: Any) -> dict[str, tuple[str, ...]]:
                return {
                    resource: tuple(name_to_source[name] for name in order)
                    for resource, order in witness.resource_orders.items()
                }

            cached_orders = (
                source_orders(envelope.best),
                source_orders(envelope.worst),
                bool(envelope.search_complete),
            )
            schedule_cache[schedule_key] = cached_orders
        search_complete = cached_orders[2]
        middle_cached_orders = cached_orders
        for mode, orders in zip(
            ("periodic_best", "periodic_worst"),
            cached_orders[:2],
            strict=True,
        ):
            endpoint_dags[mode] = periodic.PeriodicDAG(
                phases=middle_dag.phases,
                dependencies=middle_dag.dependencies,
                token_buffers=middle_dag.token_buffers,
                fixed_resource_orders=tuple(
                    periodic.FixedResourceOrder(
                        resource,
                        tuple(middle_names[phase_id] for phase_id in order),
                    )
                    for resource, order in sorted(orders.items())
                ),
            )

        def region_for(mode: str) -> Any:
            return regions.LoopRegion(
                f"class{loop_range}_finite",
                trip_count=loop_range - 2,
                body=middle_body,
                prologue=first_regions.get(mode),
                epilogue=tail_regions.get(mode),
                periodic_axis=regions.PeriodicAxisIR(
                    dag=endpoint_dags[mode],
                    liveness_loop_name="steady_middle",
                    boundary_anchor_phase=middle_names[middle_ids[0]],
                ),
            )
    else:
        short_loop = launch.periodic(
            "short_boundary",
            iterations=1,
            stages=1,
        )
        short_actor = short_loop.actor(
            "source_boundary_witness",
            execution_scope="cta",
            execution_domain=ir_module.ExecutionDomain(
                "cta", provenance="source_short_class_boundary_witness"
            ),
        )
        noop_name = f"class{loop_range}.short.boundary_witness"
        noop = short_actor.phase(
            noop_name,
            work=ir_module.Work.opaque("boundary_witness"),
            timing=ir_module.Timing(0.0, ()),
        )
        short_dag = periodic.PeriodicDAG(
            phases=(periodic.Phase(noop_name, 0.0, ()),),
        )
        if not first_regions:
            raise ValueError("persistent class has no executable phases")

        def short_boundary(mode: str) -> Any:
            boundary = _sequence(
                regions,
                f"class{loop_range}_short_{mode}_boundary",
                tuple(
                    item
                    for item in (first_regions.get(mode), tail_regions.get(mode))
                    if item is not None
                ),
            )
            if boundary is None:
                raise ValueError("persistent short class has no finite boundary")
            return boundary

        short_region_ir = regions.LoopRegion(
            f"class{loop_range}_short_finite",
            trip_count=1,
            body=regions.PhaseRegion(noop),
            prologue=short_boundary("periodic_best"),
            periodic_axis=regions.PeriodicAxisIR(
                dag=short_dag,
                liveness_loop_name="short_boundary",
                boundary_anchor_phase=noop_name,
            ),
        )
    native = loaded.modules["tilesight.tilesight_new_api.native_executor"]
    arch = loaded.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    common = {
        "boundary_policy": "finite_witness",
        "max_finite_iterations": 4096,
        "launch_name": "main",
        "resident_ctas_per_sm": 1,
        "multi_cta_policy": "reject",
        "liveness_policy": "report_static",
        "kernel_launch_s": 0.0,
        "host_dispatch_s": 0.0,
    }
    best_region_ir = (
        region_for("periodic_best")
        if middle_ids
        else replace(short_region_ir, prologue=short_boundary("periodic_best"))
    )
    worst_region_ir = (
        region_for("periodic_worst")
        if middle_ids
        else replace(short_region_ir, prologue=short_boundary("periodic_worst"))
    )
    best = native.model_native(
        kernel.build(),
        best_region_ir,
        arch,
        native.NativeModelOptions(ii_mode="periodic_best", **common),
    )
    worst = native.model_native(
        kernel.build(),
        worst_region_ir,
        arch,
        native.NativeModelOptions(ii_mode="periodic_worst", **common),
    )
    if middle_ids:

        def selected_ii(region: Any) -> float | None:
            if region.selected_ii_s is not None:
                return float(region.selected_ii_s)
            return next(
                (
                    value
                    for child in region.children
                    if (value := selected_ii(child)) is not None
                ),
                None,
            )

        middle_ii = (selected_ii(best.region), selected_ii(worst.region))
        if None in middle_ii:
            raise ValueError("persistent middle region did not report selected II")
    assumptions = (
        "one sub-work class is evaluated as one finite TileSight work unit",
        "first and tail boundaries are one-iteration fused actor DAGs",
        "global memory uses explicit no-reuse streaming through official H200 bandwidths",
        *(
            (
                (
                    "steady resource orders were searched once per structurally "
                    "identical DAG and replayed as fixed official TileSight orders; "
                    f"search_complete={search_complete}"
                ),
            )
            if middle_ids
            else ()
        ),
        (
            "boundary resource-order searches are explicit and finite; "
            f"first_complete={first_search_complete}; "
            f"tail_complete={tail_search_complete}"
        ),
        *(
            ("multi-endpoint pipeline credits are omitted from the middle DAG",)
            if skipped_tokens
            else ()
        ),
    )
    cost_digests = tuple(
        item for value in context_cache.values() for item in (value[3], value[4])
    )
    timing = PersistentClassTiming(
        loop_range=loop_range,
        first_phase_ids=first_ids,
        middle_phase_ids=middle_ids,
        last_phase_ids=last_ids,
        finalize_phase_ids=finalize_ids,
        middle_iterations=max(loop_range - 2, 0),
        best_subwork_s=float(best.kernel_body_s),
        worst_subwork_s=float(worst.kernel_body_s),
        best_middle_ii_s=None if middle_ii is None else float(middle_ii[0]),
        worst_middle_ii_s=None if middle_ii is None else float(middle_ii[1]),
        official_callable="tilesight.tilesight_new_api.native_executor.model_native",
        assumptions=assumptions,
        boundary_anchor_phase_ids=tuple(
            item
            for item in (
                first_phases[0].name if first_phases else None,
                middle_names[middle_ids[0]] if middle_ids else noop_name,
                tail_phases[0].name if tail_phases else None,
            )
            if item is not None
        ),
        search_config=(
            ("strategy", "beam"),
            ("beam_width", 2),
            ("max_orders_per_resource", 4),
            ("binary_search_steps", 24),
            ("max_finite_iterations", 4096),
        ),
        search_complete=bool(
            first_search_complete
            and tail_search_complete
            and (middle_cached_orders[2] if middle_cached_orders is not None else True)
        ),
        best_resource_orders=tuple(
            sorted(
                (
                    middle_cached_orders[0]
                    if middle_cached_orders is not None
                    else {
                        resource: tuple(
                            phase_id
                            for orders in (first_orders[0], tail_orders[0])
                            for phase_id in orders.get(resource, ())
                        )
                        for resource in set(first_orders[0]) | set(tail_orders[0])
                    }
                ).items()
            )
        ),
        worst_resource_orders=tuple(
            sorted(
                (
                    middle_cached_orders[1]
                    if middle_cached_orders is not None
                    else {
                        resource: tuple(
                            phase_id
                            for orders in (first_orders[1], tail_orders[1])
                            for phase_id in orders.get(resource, ())
                        )
                        for resource in set(first_orders[1]) | set(tail_orders[1])
                    }
                ).items()
            )
        ),
        best_segment_resource_orders=(
            (
                (
                    "first",
                    tuple(sorted(first_orders[0].items())),
                ),
                (
                    "middle",
                    tuple(sorted(middle_cached_orders[0].items())),
                ),
                (
                    "tail",
                    tuple(sorted(tail_orders[0].items())),
                ),
            )
            if middle_cached_orders is not None
            else (
                ("first", tuple(sorted(first_orders[0].items()))),
                ("tail", tuple(sorted(tail_orders[0].items()))),
            )
        ),
        worst_segment_resource_orders=(
            (
                (
                    "first",
                    tuple(sorted(first_orders[1].items())),
                ),
                (
                    "middle",
                    tuple(sorted(middle_cached_orders[1].items())),
                ),
                (
                    "tail",
                    tuple(sorted(tail_orders[1].items())),
                ),
            )
            if middle_cached_orders is not None
            else (
                ("first", tuple(sorted(first_orders[1].items()))),
                ("tail", tuple(sorted(tail_orders[1].items()))),
            )
        ),
    )
    return timing, tuple(occurrence_bindings), cost_digests


def _compose_persistent_assignment_times(
    assignment: PersistentAssignmentProjection,
    classes: tuple[PersistentClassTiming, ...],
    assignment_boundary_s: float = 0.0,
) -> tuple[tuple[float, ...], tuple[float, ...], float, float]:
    """Compose ordered sub-works and assignments without creating new costs."""

    class_by_range = {item.loop_range: item for item in classes}
    expected = set(assignment.work_class_values)
    if set(class_by_range) != expected:
        raise ValueError("persistent timing classes do not match assignment classes")
    composition = {item.scope: item for item in assignment.composition_evidence}
    if set(composition) != {"subwork", "assignment"} or any(
        item.policy != "drained_serial"
        or not item.semantic_loop_ids
        or not item.proof_fact_ids
        or not item.completion_source
        for item in composition.values()
    ):
        raise ValueError(
            "persistent serial composition requires typed subwork and assignment evidence"
        )
    if (
        composition["subwork"].evidence_scope != "local_tensor_queue"
        or composition["assignment"].evidence_scope != "source_control_order"
    ):
        raise ValueError("persistent serial composition evidence has the wrong scope")
    best_cta = []
    worst_cta = []
    best_assignment = []
    worst_assignment = []
    for assignments in assignment.cta_assignment_sequences:
        cta_best = 0.0
        cta_worst = 0.0
        for item in assignments:
            item_best = assignment_boundary_s + sum(
                class_by_range[value].best_subwork_s
                for value in item.subwork_loop_ranges
            )
            item_worst = assignment_boundary_s + sum(
                class_by_range[value].worst_subwork_s
                for value in item.subwork_loop_ranges
            )
            cta_best += item_best
            cta_worst += item_worst
            best_assignment.append(item_best)
            worst_assignment.append(item_worst)
        best_cta.append(cta_best)
        worst_cta.append(cta_worst)
    return (
        tuple(best_cta),
        tuple(worst_cta),
        max(best_assignment, default=0.0),
        max(worst_assignment, default=0.0),
    )


def _model_persistent_source_latency(
    source_dag: SourceDAG,
    loaded: LoadedTileSight,
    parameter_bindings: dict[str, object],
    buffer_shape_overrides: dict[str, tuple[int, ...]] | None = None,
    scalar_buffer_values: dict[str, int] | None = None,
) -> SourceNativeLatencyProjection:
    structure = _persistent_structure(source_dag)
    execution_plan = build_execution_region_plan(
        source_dag,
        externally_iterated_axis_ids=(
            structure.assignment.externally_iterated_axis_ids
        ),
        parameter_bindings=parameter_bindings,
        scalar_buffer_values=scalar_buffer_values,
        lift_periodic_axes=False,
    )
    arch = loaded.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    if structure.assignment.physical_cta_count > int(arch.sm_count):
        raise ValueError("persistent physical CTA count exceeds H200 SM count")
    schedule_cache: dict[
        tuple[object, ...],
        tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]], bool],
    ] = {}
    cost_context_cache: dict[str, tuple[Any, ...]] = {}
    modeled = tuple(
        _model_persistent_class(
            source_dag,
            structure,
            loop_range,
            loaded,
            parameter_bindings,
            schedule_cache,
            cost_context_cache,
            buffer_shape_overrides,
            scalar_buffer_values,
        )
        for loop_range in structure.assignment.work_class_values
    )
    classes = tuple(item[0] for item in modeled)
    if not cost_context_cache:
        raise ValueError("persistent model produced no official cost context")
    boundary_context = next(iter(cost_context_cache.values()))
    _boundary_work, boundary_evidence, boundary_timings = boundary_context[:3]

    def bind_boundary(
        role: str, phase_ids: tuple[str, ...]
    ) -> tuple[PhaseTimingBinding, ...]:
        return tuple(
            PhaseTimingBinding(
                source_phase_id=phase_id,
                occurrence_id=f"{role}.{index}.{phase_id.replace(':', '.')}",
                role=role,  # type: ignore[arg-type]
                latency_s=float(boundary_timings[phase_id].latency),
                resources=tuple(
                    (
                        resource.resource,
                        float(resource.service_time),
                        float(resource.offset),
                    )
                    for resource in boundary_timings[phase_id].resources
                ),
                operation_status=boundary_evidence[phase_id].operation_status,
                memory_status=boundary_evidence[phase_id].memory_status,
            )
            for index, phase_id in enumerate(phase_ids)
        )

    cta_boundary_bindings = bind_boundary(
        "cta_boundary", structure.cta_boundary_phase_ids
    )
    assignment_boundary_bindings = bind_boundary(
        "assignment_boundary", structure.assignment_boundary_phase_ids
    )
    cta_boundary_s = sum(item.latency_s for item in cta_boundary_bindings)
    assignment_boundary_s = sum(item.latency_s for item in assignment_boundary_bindings)
    best_cta, worst_cta, best_assignment, worst_assignment = (
        _compose_persistent_assignment_times(
            structure.assignment, classes, assignment_boundary_s
        )
    )
    best_cta = tuple(value + cta_boundary_s for value in best_cta)
    worst_cta = tuple(value + cta_boundary_s for value in worst_cta)
    best_body = max(best_cta, default=0.0)
    worst_body = max(worst_cta, default=0.0)
    assumptions = (
        "drained_serial_subwork is a conservative adapter composition policy; source wait_wgmma(0) proves only each consumer tensor queue is locally drained",
        "drained_serial_assignment is a conservative adapter composition policy; source control order does not prove a whole-CTA cross-actor drain",
        "all physical CTAs are concurrently resident because CTA count does not exceed H200 SM count",
        "CTA-level source phases outside persistent assignments are costed once as a conservative serial boundary",
        "assignment-level source phases outside the two sub-works are costed once per assignment",
        "cross-CTA shared memory-resource contention is already priced by official whole-device capabilities",
    )

    def result(mode: str, body: float, per_assignment: float) -> FiniteOrderResult:
        ii_values = tuple(
            value
            for item in classes
            for value in (
                item.best_middle_ii_s
                if mode == "periodic_best"
                else item.worst_middle_ii_s,
            )
            if value is not None
        )
        return FiniteOrderResult(
            ii_mode=mode,  # type: ignore[arg-type]
            periodic_ii_s=max(ii_values, default=0.0),
            kernel_body_s=body,
            per_work_unit_s=per_assignment,
            resident_group_s=body,
            tail_wave_s=0.0,
            waves=1,
            full_waves=1,
            tail_work_units=0,
            tail_factor=0.0,
            boundary_policy="finite_witness_per_subwork_class",
            estimate_scope="drained_serial_persistent_assignment",
            official_callable="adapter.drained_serial_persistent_assignment_composer",
            assumptions=assumptions,
            boundary_anchor_phase=(
                classes[0].boundary_anchor_phase_ids[0]
                if classes and classes[0].boundary_anchor_phase_ids
                else None
            ),
            max_finite_iterations=4096,
            search_complete=all(item.search_complete is True for item in classes),
            resource_orders=tuple(
                sorted(
                    {
                        pair
                        for item in classes
                        for pair in (
                            item.best_resource_orders
                            if mode == "periodic_best"
                            else item.worst_resource_orders
                        )
                    }
                )
            ),
        )

    best = result("periodic_best", best_body, best_assignment)
    worst = result("periodic_worst", worst_body, worst_assignment)
    cost_digests = tuple(value for item in modeled for value in item[2])
    phase_by_id = {item.id: item for item in source_dag.graph.phases}
    all_bindings = (
        *cta_boundary_bindings,
        *assignment_boundary_bindings,
        *(binding for item in modeled for binding in item[1]),
    )
    region_nodes: list[SourceRegionEvidence] = []
    class_region_ids = []
    periodic_region_ids = []
    for class_timing in classes:
        class_id = f"source.persistent.class.{class_timing.loop_range}"
        role_region_ids = []
        class_prefix = f"class{class_timing.loop_range}."
        class_bindings = tuple(
            item for item in all_bindings if item.occurrence_id.startswith(class_prefix)
        )
        for role in ("first", "middle", "last", "finalize"):
            role_bindings = tuple(item for item in class_bindings if item.role == role)
            if not role_bindings:
                continue
            phase_region_ids = []
            for binding in role_bindings:
                region_id = f"source.occurrence.{binding.occurrence_id}"
                source_phase = phase_by_id[binding.source_phase_id]
                region_nodes.append(
                    SourceRegionEvidence(
                        region_id=region_id,
                        kind="phase",
                        child_ids=(),
                        source_region_ids=source_phase.semantic_region_ids,
                        source_phase_id=binding.source_phase_id,
                        occurrence_id=binding.occurrence_id,
                    )
                )
                phase_region_ids.append(region_id)
            role_id = f"{class_id}.{role}"
            region_nodes.append(
                SourceRegionEvidence(
                    region_id=role_id,
                    kind="periodic_loop" if role == "middle" else "sequence",
                    child_ids=tuple(phase_region_ids),
                    source_region_ids=tuple(
                        dict.fromkeys(
                            source_region_id
                            for binding in role_bindings
                            for source_region_id in phase_by_id[
                                binding.source_phase_id
                            ].semantic_region_ids
                        )
                    ),
                )
            )
            role_region_ids.append(role_id)
            if role == "middle":
                periodic_region_ids.append(role_id)
        region_nodes.append(
            SourceRegionEvidence(
                region_id=class_id,
                kind="sequence",
                child_ids=tuple(role_region_ids),
                source_region_ids=(),
            )
        )
        class_region_ids.append(class_id)
    root_region_id = "source.persistent.assignment_sequences"
    boundary_region_ids: dict[str, list[str]] = {
        "cta_boundary": [],
        "assignment_boundary": [],
    }
    for binding in (*cta_boundary_bindings, *assignment_boundary_bindings):
        region_id = f"source.occurrence.{binding.occurrence_id}"
        source_phase = phase_by_id[binding.source_phase_id]
        region_nodes.append(
            SourceRegionEvidence(
                region_id=region_id,
                kind="phase",
                child_ids=(),
                source_region_ids=source_phase.semantic_region_ids,
                source_phase_id=binding.source_phase_id,
                occurrence_id=binding.occurrence_id,
            )
        )
        boundary_region_ids[binding.role].append(region_id)
    boundary_container_ids = []
    for role, child_ids in boundary_region_ids.items():
        if not child_ids:
            continue
        container_id = f"source.persistent.{role}"
        region_nodes.append(
            SourceRegionEvidence(
                region_id=container_id,
                kind="sequence",
                child_ids=tuple(child_ids),
                source_region_ids=(source_dag.graph.root_execution_region_id,),
            )
        )
        boundary_container_ids.append(container_id)
    region_nodes.append(
        SourceRegionEvidence(
            region_id=root_region_id,
            kind="sequence",
            child_ids=(*boundary_container_ids, *class_region_ids),
            source_region_ids=(source_dag.graph.root_execution_region_id,),
        )
    )
    region = SourceRegionProjection(
        root_region_id=root_region_id,
        regions=tuple(region_nodes),
        phase_ids=tuple(
            item.id
            for item in source_dag.graph.phases
            if item.id not in structure.guarded_excluded_phase_ids
        ),
        periodic_region_ids=tuple(periodic_region_ids),
        axis_ownership=_axis_ownership(
            source_dag,
            persistent_axis_ids=structure.assignment.externally_iterated_axis_ids,
            execution_region_plan=execution_plan,
        ),
        multiplicity_entry_ids=execution_plan.multiplicity_entry_ids,
        multiplicity_digest=execution_plan.multiplicity_digest,
        topology_disposition_ids=tuple(
            item.source_fact_id for item in execution_plan.topology
        ),
        topology_digest=execution_plan.topology_digest,
    )
    bound_phase_ids = {item.source_phase_id for item in all_bindings}
    if bound_phase_ids != set(region.phase_ids):
        missing = sorted(set(region.phase_ids) - bound_phase_ids)
        extra = sorted(bound_phase_ids - set(region.phase_ids))
        raise ValueError(
            "persistent executable phase coverage is incomplete: "
            f"missing={missing!r} extra={extra!r}"
        )
    return SourceNativeLatencyProjection(
        upstream_revision=loaded.revision,
        architecture="H200_SXM.microbench",
        status="complete",
        execution_kind="persistent_grid",
        region=region,
        phase_timings=all_bindings,
        periodic_best_order=best,
        periodic_worst_order=worst,
        ordered_range_s=(min(best_body, worst_body), max(best_body, worst_body)),
        operation_cost_digest=_digest_items(cost_digests[::2]),
        memory_cost_digest=_digest_items(cost_digests[1::2]),
        periodic_digest=_digest_payload(
            {
                "assignment": asdict(structure.assignment),
                "classes": [asdict(item) for item in classes],
            }
        ),
        execution_plan_digest=execution_plan.digest(),
        persistent_assignment=structure.assignment,
        persistent_class_timings=classes,
        assumptions=assumptions,
        _execution_region_plan=execution_plan,
    )


def _whole_kernel_scenario_sets(
    execution_plan: ExecutionRegionPlan,
    source_phase_ids: tuple[str, ...],
) -> tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...]:
    """Expand proved launch-invariant branch pairs into whole-kernel scenarios."""

    scenario_control_ids = {
        item.source_fact_id
        for item in execution_plan.topology
        if item.source_kind == "control" and item.disposition == "scenario_predicate"
    }
    if not scenario_control_ids:
        return ()
    scenario_topology = {
        item.source_fact_id: item
        for item in execution_plan.topology
        if item.source_fact_id in scenario_control_ids
    }
    grouped = {
        control_id: tuple(
            item
            for item in execution_plan.scenarios
            if item.predicate_control_ids == (control_id,)
        )
        for control_id in sorted(scenario_control_ids)
    }
    for control_id, alternatives in grouped.items():
        topology = scenario_topology[control_id]
        forbidden_dependencies = {"axis", "memory_state", "effect", "unresolved"}
        if (
            not topology.condition_expr_id
            or not topology.launch_invariance_proof_ids
            or forbidden_dependencies.intersection(topology.condition_dependency_kinds)
        ):
            raise SourceStructureUnsupported(
                f"control {control_id} lacks a positive launch-invariance proof"
            )
        if len(alternatives) != 2:
            raise SourceStructureUnsupported(
                f"control {control_id} does not have one true/false scenario pair"
            )
        if any(
            control_id not in item.mutual_exclusion_proof_ids
            or control_id not in item.exhaustive_proof_ids
            or not set(topology.launch_invariance_proof_ids).issubset(
                item.binding_evidence_ids
            )
            for item in alternatives
        ):
            raise SourceStructureUnsupported(
                f"control {control_id} lacks mutual-exclusion/exhaustiveness evidence"
            )
    combination_count = 1
    for alternatives in grouped.values():
        combination_count *= len(alternatives)
    if combination_count > 4096:
        raise SourceStructureUnsupported(
            f"whole-kernel scenario count {combination_count} exceeds 4096"
        )
    phase_order = tuple(dict.fromkeys(source_phase_ids))
    branch_unions = {
        control_id: set().union(*(set(item.active_phase_ids) for item in alternatives))
        for control_id, alternatives in grouped.items()
    }
    result = []
    option_groups = tuple(grouped.values())
    for selected in product(*option_groups):
        selected_by_control = {
            item.predicate_control_ids[0]: set(item.active_phase_ids)
            for item in selected
        }
        active = tuple(
            phase_id
            for phase_id in phase_order
            if all(
                phase_id not in branch_unions[control_id]
                or phase_id in selected_by_control[control_id]
                for control_id in grouped
            )
        )
        if not active:
            raise SourceStructureUnsupported(
                "whole-kernel scenario contains no executable phase"
            )
        selected_ids = tuple(item.scenario_id for item in selected)
        scenario_id = "source.scenario.set." + _digest_payload(selected_ids)[:20]
        result.append((scenario_id, selected_ids, active))
    if set().union(*(set(item[2]) for item in result)) != set(phase_order):
        raise SourceStructureUnsupported(
            "whole-kernel scenario set does not exhaustively cover source phases"
        )
    return tuple(result)


def _model_serial_official_bound(
    source_dag: SourceDAG,
    loaded: LoadedTileSight,
    *,
    parameter_bindings: dict[str, object] | None,
    buffer_shape_overrides: dict[str, tuple[int, ...]] | None,
    scalar_buffer_values: dict[str, int] | None,
    selection_reason: str,
    periodic_projection: TileSightPeriodicProjection,
    execution_region_plan: ExecutionRegionPlan,
) -> SourceNativeLatencyProjection:
    """Run an explicitly selected aggregate-serial policy through RegionIR."""

    from ...source_synchronization import asynchronous_source_requirements

    if asynchronous_source_requirements(source_dag):
        return SourceNativeLatencyProjection(
            loaded.revision, "H200_SXM.microbench", "unsupported", "unsupported",
            reason="async_projection_pending: source-serial composition cannot consume "
                   "explicit asynchronous operations or synchronization",
        )

    try:
        persistent_axis_ids = tuple(
            item.axis_id
            for item in source_dag.bundle.semantic.loops
            if item.persistent and item.axis_id is not None
        )
        work = project_source_work(
            source_dag,
            parameter_bindings=parameter_bindings,
            externally_iterated_axis_ids=persistent_axis_ids,
            finite_region_axis_ids=execution_region_plan.finite_region_axis_ids,
            buffer_shape_overrides=buffer_shape_overrides,
            scalar_buffer_values=scalar_buffer_values,
            lift_periodic_axes=False,
        )
        operation = bind_source_operation_costs(
            source_dag,
            source_root=str(loaded.source_root),
            parameter_bindings=parameter_bindings,
            source_work=work,
        )
        memory = bind_source_memory_costs(
            source_dag,
            source_root=str(loaded.source_root),
            parameter_bindings=parameter_bindings,
            source_work=work,
        )
        _evidence, timings = _combined_timings(source_dag, loaded, operation, memory)
        semantic_launch = source_dag.bundle.semantic.launch
        if semantic_launch is None:
            raise ValueError("serialized official projection needs one semantic launch")
        resolved = resolve_source_integer_bindings(
            source_dag.bundle.semantic,
            dict(parameter_bindings or {}),
            scalar_buffer_values,
        )
        launch_grid = tuple(
            resolve_source_dimension(value, resolved) for value in semantic_launch.grid
        )
        launch_block = tuple(
            resolve_source_dimension(value, resolved) for value in semantic_launch.block
        )
        if any(value is None for value in (*launch_grid, *launch_block)):
            raise ValueError("serialized source launch remains symbolic")
        work_by_phase = {item.phase_id: item for item in work.phases}
        kernel_ir, region_ir, region, phase_timings = _build_recursive_official_ir(
            source_dag,
            execution_region_plan,
            work_by_phase,
            timings,
            periodic_projection,
            loaded,
            launch_grid=launch_grid,  # type: ignore[arg-type]
            launch_block=launch_block,  # type: ignore[arg-type]
        )
        native = loaded.modules["tilesight.tilesight_new_api.native_executor"]
        arch = loaded.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
        options = native.NativeModelOptions(
            ii_mode="periodic_best",
            boundary_policy="finite_witness",
            max_finite_iterations=4096,
            launch_name="main",
            resident_ctas_per_sm=1,
            multi_cta_policy="reject",
            liveness_policy="report_static",
            kernel_launch_s=0.0,
            host_dispatch_s=0.0,
        )
        scenario_sets = _whole_kernel_scenario_sets(
            execution_region_plan, tuple(work_by_phase)
        )
        if scenario_sets:
            scenario_results = []
            live_results = []
            scenario_kernel_irs = []
            scenario_region_irs = []
            for scenario_id, selected_ids, active_ids in scenario_sets:
                (
                    scenario_kernel,
                    scenario_region_ir,
                    scenario_region,
                    scenario_timings,
                ) = _build_recursive_official_ir(
                    source_dag,
                    execution_region_plan,
                    work_by_phase,
                    timings,
                    periodic_projection,
                    loaded,
                    launch_grid=launch_grid,  # type: ignore[arg-type]
                    launch_block=launch_block,  # type: ignore[arg-type]
                    active_phase_ids=frozenset(active_ids),
                )
                live = native.model_native(
                    scenario_kernel, scenario_region_ir, arch, options
                )
                live_results.append((scenario_id, live))
                scenario_kernel_irs.append(scenario_kernel)
                scenario_region_irs.append(scenario_region_ir)
                scenario_results.append(
                    ScenarioLatencyResult(
                        scenario_id=scenario_id,
                        selected_scenario_ids=selected_ids,
                        active_phase_ids=active_ids,
                        kernel_body_s=float(live.kernel_body_s),
                        region_digest=_digest_payload(asdict(scenario_region)),
                        submitted_timing_digest=_digest_payload(
                            tuple(asdict(item) for item in scenario_timings)
                        ),
                        official_callable=(
                            "tilesight.tilesight_new_api.native_executor.model_native"
                        ),
                    )
                )
            lower_id, lower_live = min(
                live_results, key=lambda item: float(item[1].kernel_body_s)
            )
            upper_id, upper_live = max(
                live_results, key=lambda item: float(item[1].kernel_body_s)
            )

            def scenario_order(scenario_id: str, live: Any) -> FiniteOrderResult:
                return FiniteOrderResult(
                    ii_mode="not_applicable",
                    periodic_ii_s=None,
                    kernel_body_s=float(live.kernel_body_s),
                    per_work_unit_s=float(live.per_work_unit_s),
                    resident_group_s=float(live.resident_group_s),
                    tail_wave_s=float(live.tail_wave_s),
                    waves=int(live.grid.waves),
                    full_waves=int(live.grid.full_waves),
                    tail_work_units=int(live.grid.tail_work_units),
                    tail_factor=float(live.grid.tail_factor),
                    boundary_policy="whole_kernel_scenario",
                    estimate_scope="scenario_range",
                    official_callable=(
                        "tilesight.tilesight_new_api.native_executor.model_native"
                    ),
                    assumptions=(
                        "one mutually exclusive and exhaustive whole-kernel scenario",
                        f"selected scenario: {scenario_id}",
                        "one resident CTA per H200 SM",
                        "kernel launch and host dispatch are excluded",
                    ),
                    _result=live,
                )

            lower = scenario_order(lower_id, lower_live)
            upper = scenario_order(upper_id, upper_live)
            return SourceNativeLatencyProjection(
                upstream_revision=loaded.revision,
                architecture="H200_SXM.microbench",
                status="complete",
                execution_kind="static_grid",
                region=region,
                phase_timings=phase_timings,
                periodic_best_order=lower,
                periodic_worst_order=upper,
                ordered_range_s=(lower.kernel_body_s, upper.kernel_body_s),
                operation_cost_digest=operation.digest(),
                memory_cost_digest=memory.digest(),
                periodic_digest=_digest_payload(
                    {
                        "mode": "scenario_set",
                        "scenario_ids": [item.scenario_id for item in scenario_results],
                    }
                ),
                execution_plan_digest=execution_region_plan.digest(),
                scenario_results=tuple(scenario_results),
                assumptions=(
                    f"serial policy selected because: {selection_reason}",
                    "each launch-invariant unbound branch combination is modeled separately",
                    "scenario lower/upper are the minimum/maximum official TileSight results",
                    "periodic optimization is not claimed for the scenario set",
                ),
                _kernel_ir=tuple(scenario_kernel_irs),
                _region_ir=tuple(scenario_region_irs),
                _execution_region_plan=execution_region_plan,
            )
        result = native.model_native(
            kernel_ir,
            region_ir,
            arch,
            options,
        )
        order = FiniteOrderResult(
            ii_mode="not_applicable",
            periodic_ii_s=None,
            kernel_body_s=float(result.kernel_body_s),
            per_work_unit_s=float(result.per_work_unit_s),
            resident_group_s=float(result.resident_group_s),
            tail_wave_s=float(result.tail_wave_s),
            waves=int(result.grid.waves),
            full_waves=int(result.grid.full_waves),
            tail_work_units=int(result.grid.tail_work_units),
            tail_factor=float(result.grid.tail_factor),
            boundary_policy="source_program_order_serial",
            estimate_scope=str(result.region.estimate_scope),
            official_callable=(
                "tilesight.tilesight_new_api.native_executor.model_native"
            ),
            assumptions=(
                "recursive source regions preserve source order and finite repetition",
                "runtime alternatives use the declared aggregate-serial ideal-bound policy",
                "persistent loop repetition is represented by RegionIR",
                "no periodic II is claimed",
                "one resident CTA per H200 SM",
                "kernel launch and host dispatch are excluded",
                f"serial policy selected because: {selection_reason}",
            ),
            _result=result,
        )
        return SourceNativeLatencyProjection(
            upstream_revision=loaded.revision,
            architecture="H200_SXM.microbench",
            status="complete",
            execution_kind="static_grid",
            region=region,
            phase_timings=phase_timings,
            periodic_best_order=order,
            periodic_worst_order=order,
            ordered_range_s=(order.kernel_body_s, order.kernel_body_s),
            operation_cost_digest=operation.digest(),
            memory_cost_digest=memory.digest(),
            periodic_digest=_digest_payload(
                {
                    "mode": "serialized_official_bound",
                    "selection_reason": selection_reason,
                }
            ),
            execution_plan_digest=execution_region_plan.digest(),
            assumptions=(
                "aggregate-serial policy uses official TileSight phase Timing and recursive RegionIR",
                "periodic optimization was not used",
                "runtime alternatives are conservatively composed in source order",
                f"serial policy selected because: {selection_reason}",
            ),
            _kernel_ir=kernel_ir,
            _region_ir=region_ir,
            _execution_region_plan=execution_region_plan,
        )
    except Exception as error:  # noqa: BLE001 - stable third-party boundary
        return SourceNativeLatencyProjection(
            loaded.revision,
            "H200_SXM.microbench",
            "unsupported",
            "static_grid",
            periodic_digest=_digest_payload(
                {
                    "mode": "serialized_official_bound",
                    "selection_reason": selection_reason,
                }
            ),
            assumptions=(f"serial policy selected because: {selection_reason}",),
            reason=str(error),
            _execution_region_plan=execution_region_plan,
        )


def model_source_native_latency(
    source_dag: SourceDAG,
    *,
    source_root: str | None = None,
    parameter_bindings: dict[str, object] | None = None,
    buffer_shape_overrides: dict[str, tuple[int, ...]] | None = None,
    scalar_buffer_values: dict[str, int] | None = None,
    periodic_projection: TileSightPeriodicProjection | None = None,
    execution_region_plan: ExecutionRegionPlan | None = None,
) -> SourceNativeLatencyProjection:
    """Return generic finite/static-grid latency using only official costs."""

    from ...source_synchronization import (
        asynchronous_source_requirements, existing_periodic_async_coverage,
        periodic_source_context_digest,
    )

    loaded = load_official_tilesight(source_root)
    async_requirements = asynchronous_source_requirements(source_dag)
    if async_requirements and existing_periodic_async_coverage(source_dag):
        pipeline_projection = periodic_projection or schedule_source_dag(source_dag,
            source_root=str(loaded.source_root), parameter_bindings=parameter_bindings,
            buffer_shape_overrides=buffer_shape_overrides, scalar_buffer_values=scalar_buffer_values)
        expected_context = periodic_source_context_digest(source_dag, parameter_bindings,
            buffer_shape_overrides, scalar_buffer_values)
        if (pipeline_projection.status == "complete" and pipeline_projection._source_pipeline is not None
                and pipeline_projection._source_context_digest == expected_context):
            from .source_pipeline_grid import model_source_pipeline_grid

            try:
                return model_source_pipeline_grid(source_dag, loaded, pipeline_projection._source_pipeline,
                                                  parameter_bindings, scalar_buffer_values)
            except ValueError as error:
                return SourceNativeLatencyProjection(loaded.revision, "H200_SXM.microbench", "unsupported",
                    "unsupported", reason="source_pipeline_grid_unsupported: " + str(error))
        return SourceNativeLatencyProjection(
            loaded.revision, "H200_SXM.microbench", "unsupported", "unsupported",
            reason="async_projection_pending: explicit source operations or synchronization "
                   "are not covered by an approved periodic projection; "
                   + (pipeline_projection._source_pipeline_error or "source/context identity mismatch"),
        )
    if source_dag.assessment.status != "complete":
        return SourceNativeLatencyProjection(
            loaded.revision,
            "H200_SXM.microbench",
            "unsupported",
            "unsupported",
            reason="source DAG is incomplete: "
            + ", ".join(source_dag.assessment.blocking_reasons),
        )
    periodic = periodic_projection or schedule_source_dag(
        source_dag,
        source_root=str(loaded.source_root),
        parameter_bindings=parameter_bindings,
        buffer_shape_overrides=buffer_shape_overrides,
        scalar_buffer_values=scalar_buffer_values,
    )
    if async_requirements:
        expected = periodic_source_context_digest(
            source_dag, parameter_bindings, buffer_shape_overrides, scalar_buffer_values)
        covered_phases = {p for loop in periodic.loops if loop.status == "complete" for p in loop.phase_ids}
        phases_by_region = {r: p.id for p in source_dag.graph.phases for r in p.semantic_region_ids}
        if (periodic.status != "complete" or periodic._source_context_digest != expected
                or any(phases_by_region.get(r) not in covered_phases for _, r in async_requirements)):
            return SourceNativeLatencyProjection(
                loaded.revision, "H200_SXM.microbench", "unsupported", "unsupported",
                reason="async_projection_pending: periodic result lacks current source/context "
                       "identity or full asynchronous phase coverage",
            )
    execution_plan = execution_region_plan or build_execution_region_plan(
        source_dag,
        parameter_bindings=parameter_bindings,
        scalar_buffer_values=scalar_buffer_values,
        lift_periodic_axes=periodic.status == "complete",
    )
    nested_periodic_regions = _periodic_regions_with_inner_loops(execution_plan)
    if periodic.status == "complete" and nested_periodic_regions:
        # TileSight's PeriodicAxisIR deliberately rejects an inner LoopRegion.
        # Preserve the complete recursive tree and source order, but keep the
        # parent periodic multiplier in Work and do not claim an II.  This is
        # a structural, kernel-independent policy selected before invoking
        # the official executor, not an exception-driven fallback.
        serial_periodic = replace(periodic, status="unsupported")
        serial_plan = build_execution_region_plan(
            source_dag,
            parameter_bindings=parameter_bindings,
            scalar_buffer_values=scalar_buffer_values,
            lift_periodic_axes=False,
        )
        return _model_serial_official_bound(
            source_dag,
            loaded,
            parameter_bindings=parameter_bindings,
            buffer_shape_overrides=buffer_shape_overrides,
            scalar_buffer_values=scalar_buffer_values,
            selection_reason=(
                "official PeriodicAxisIR cannot contain nested finite loops; "
                "the full recursive tree is retained with source-serial order: "
                + ", ".join(nested_periodic_regions)
            ),
            periodic_projection=serial_periodic,
            execution_region_plan=serial_plan,
        )
    if any(item.persistent for item in source_dag.bundle.semantic.loops):
        if execution_plan.persistent_policy == "serial_source":
            return _model_serial_official_bound(
                source_dag,
                loaded,
                parameter_bindings=parameter_bindings,
                buffer_shape_overrides=buffer_shape_overrides,
                scalar_buffer_values=scalar_buffer_values,
                selection_reason=(
                    execution_plan.persistent_policy_reason
                    or "the typed execution-region plan selected source-serial composition"
                ),
                periodic_projection=periodic,
                execution_region_plan=execution_plan,
            )
        if execution_plan.persistent_policy != "native_assignment":
            return SourceNativeLatencyProjection(
                loaded.revision,
                "H200_SXM.microbench",
                "unsupported",
                "persistent_grid",
                reason=(
                    "persistent source has no approved typed composition policy: "
                    f"{execution_plan.persistent_policy}"
                ),
                _execution_region_plan=execution_plan,
            )
        persistent_scenarios = tuple(
            item.source_fact_id
            for item in execution_plan.topology
            if item.disposition == "scenario_predicate"
        )
        if persistent_scenarios:
            return SourceNativeLatencyProjection(
                loaded.revision,
                "H200_SXM.microbench",
                "unsupported",
                "persistent_grid",
                reason=(
                    "persistent source projection does not support unbound "
                    "whole-kernel scenarios: " + ", ".join(persistent_scenarios)
                ),
                _execution_region_plan=execution_plan,
            )
        try:
            return _model_persistent_source_latency(
                source_dag,
                loaded,
                dict(parameter_bindings or {}),
                buffer_shape_overrides,
                scalar_buffer_values,
            )
        except SourceStructureUnsupported as error:
            return SourceNativeLatencyProjection(
                loaded.revision,
                "H200_SXM.microbench",
                "unsupported",
                "persistent_grid",
                reason=f"persistent source structure is unsupported: {error}",
                _execution_region_plan=execution_plan,
            )
        except Exception as error:  # noqa: BLE001 - stable third-party boundary
            return SourceNativeLatencyProjection(
                loaded.revision,
                "H200_SXM.microbench",
                "unsupported",
                "persistent_grid",
                reason=(
                    "persistent native projection failed without an approved fallback: "
                    f"{type(error).__name__}: {error}"
                ),
            )

    try:
        work = project_source_work(
            source_dag,
            parameter_bindings=parameter_bindings,
            finite_region_axis_ids=execution_plan.finite_region_axis_ids,
            buffer_shape_overrides=buffer_shape_overrides,
            scalar_buffer_values=scalar_buffer_values,
            lift_periodic_axes=periodic.status == "complete",
        )
        operation = bind_source_operation_costs(
            source_dag,
            source_root=str(loaded.source_root),
            parameter_bindings=parameter_bindings,
            buffer_shape_overrides=buffer_shape_overrides,
            scalar_buffer_values=scalar_buffer_values,
            source_work=work,
            lift_periodic_axes=periodic.status == "complete",
        )
        memory = bind_source_memory_costs(
            source_dag,
            source_root=str(loaded.source_root),
            parameter_bindings=parameter_bindings,
            buffer_shape_overrides=buffer_shape_overrides,
            scalar_buffer_values=scalar_buffer_values,
            source_work=work,
            lift_periodic_axes=periodic.status == "complete",
        )
        _evidence, timings = _combined_timings(source_dag, loaded, operation, memory)
        semantic_launch = source_dag.bundle.semantic.launch
        if semantic_launch is None:
            raise ValueError("recursive source projection needs one semantic launch")
        resolved = resolve_source_integer_bindings(
            source_dag.bundle.semantic,
            dict(parameter_bindings or {}),
            scalar_buffer_values,
        )
        launch_grid = tuple(
            resolve_source_dimension(value, resolved) for value in semantic_launch.grid
        )
        launch_block = tuple(
            resolve_source_dimension(value, resolved) for value in semantic_launch.block
        )
        if any(value is None or value <= 0 for value in (*launch_grid, *launch_block)):
            raise ValueError("recursive source launch remains symbolic or non-positive")
        enabled = SourceSemanticIndex(source_dag.bundle.semantic).enabled_phase_ids(
            source_dag.graph.phases,
            {
                key: value
                for key, value in resolved.items()
                if type(value) in {int, bool}
            },
        )
        work_by_phase = {
            item.phase_id: item for item in work.phases if item.phase_id in enabled
        }
        annotation_by_id = {
            item.id: item for item in source_dag.graph.periodic_annotations
        }
        composite_periodic = (
            periodic.status == "complete"
            and len(periodic.loops) == 1
            and len(annotation_by_id[periodic.loops[0].annotation_id].semantic_loop_ids)
            > 1
        )
        if composite_periodic:
            kernel_ir, region_ir, region, phase_timings = _build_static_official_ir(
                source_dag,
                work_by_phase,
                timings,
                periodic,
                loaded,
            )
        else:
            kernel_ir, region_ir, region, phase_timings = _build_recursive_official_ir(
                source_dag,
                execution_plan,
                work_by_phase,
                timings,
                periodic,
                loaded,
                launch_grid=launch_grid,  # type: ignore[arg-type]
                launch_block=launch_block,  # type: ignore[arg-type]
            )
        native = loaded.modules["tilesight.tilesight_new_api.native_executor"]
        arch = loaded.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
        iterations = max(
            (
                item.iterations
                for item in periodic.loops
                if item.status == "complete" and type(item.iterations) is int
            ),
            default=1,
        )
        common = {
            "boundary_policy": "finite_witness",
            "max_finite_iterations": max(4096, iterations),
            "launch_name": "main",
            "resident_ctas_per_sm": 1,
            "multi_cta_policy": "reject",
            "liveness_policy": "report_static",
            "kernel_launch_s": 0.0,
            "host_dispatch_s": 0.0,
        }
        best_live = native.model_native(
            kernel_ir,
            region_ir,
            arch,
            native.NativeModelOptions(ii_mode="periodic_best", **common),
        )
        if periodic.status != "complete":
            best = FiniteOrderResult(
                ii_mode="not_applicable",
                periodic_ii_s=None,
                kernel_body_s=float(best_live.kernel_body_s),
                per_work_unit_s=float(best_live.per_work_unit_s),
                resident_group_s=float(best_live.resident_group_s),
                tail_wave_s=float(best_live.tail_wave_s),
                waves=int(best_live.grid.waves),
                full_waves=int(best_live.grid.full_waves),
                tail_work_units=int(best_live.grid.tail_work_units),
                tail_factor=float(best_live.grid.tail_factor),
                boundary_policy="source_program_order_serial",
                estimate_scope=str(best_live.region.estimate_scope),
                official_callable=(
                    "tilesight.tilesight_new_api.native_executor.model_native"
                ),
                assumptions=(
                    "recursive source regions preserve finite-loop and source program order",
                    "no periodic II is claimed",
                    "one resident CTA per H200 SM",
                    "kernel launch and host dispatch are excluded",
                ),
                _result=best_live,
            )
            return SourceNativeLatencyProjection(
                upstream_revision=loaded.revision,
                architecture="H200_SXM.microbench",
                status="complete",
                execution_kind="static_grid",
                region=region,
                phase_timings=phase_timings,
                periodic_best_order=best,
                periodic_worst_order=best,
                ordered_range_s=(best.kernel_body_s, best.kernel_body_s),
                operation_cost_digest=operation.digest(),
                memory_cost_digest=memory.digest(),
                periodic_digest=periodic.digest(),
                execution_plan_digest=execution_plan.digest(),
                assumptions=(
                    "recursive finite RegionIR uses official TileSight phase Timing",
                    "absence of a periodic proof is not a tree-completeness failure",
                    "each loop multiplier is owned by either Work or RegionIR, never both",
                ),
                _kernel_ir=kernel_ir,
                _region_ir=region_ir,
                _execution_region_plan=execution_plan,
            )
        worst_live = native.model_native(
            kernel_ir,
            region_ir,
            arch,
            native.NativeModelOptions(ii_mode="periodic_worst", **common),
        )
        complete_loops = tuple(
            item for item in periodic.loops if item.status == "complete"
        )
        if not complete_loops:
            raise ValueError("complete periodic projection contains no complete loop")
        best_orders = tuple(
            (
                f"{item.annotation_id}:{resource}",
                order,
            )
            for item in complete_loops
            for resource, order in item.best_resource_orders
        )
        worst_orders = tuple(
            (
                f"{item.annotation_id}:{resource}",
                order,
            )
            for item in complete_loops
            for resource, order in item.worst_resource_orders
        )
        anchors = tuple(
            annotation_by_id[item.annotation_id].boundary_anchor_phase_id
            for item in complete_loops
            if annotation_by_id[item.annotation_id].boundary_anchor_phase_id is not None
        )
        best = _order_result(
            best_live,
            "periodic_best",
            max(float(item.best_ii_s) for item in complete_loops),
            boundary_anchor_phase=anchors[0] if len(anchors) == 1 else None,
            max_finite_iterations=common["max_finite_iterations"],
            search_complete=all(item.search_complete for item in complete_loops),
            resource_orders=best_orders,
        )
        worst = _order_result(
            worst_live,
            "periodic_worst",
            max(float(item.worst_ii_s) for item in complete_loops),
            boundary_anchor_phase=anchors[0] if len(anchors) == 1 else None,
            max_finite_iterations=common["max_finite_iterations"],
            search_complete=all(item.search_complete for item in complete_loops),
            resource_orders=worst_orders,
        )
        values = (best.kernel_body_s, worst.kernel_body_s)
        return SourceNativeLatencyProjection(
            upstream_revision=loaded.revision,
            architecture="H200_SXM.microbench",
            status="complete",
            execution_kind="static_grid",
            region=region,
            phase_timings=phase_timings,
            periodic_best_order=best,
            periodic_worst_order=worst,
            ordered_range_s=(min(values), max(values)),
            operation_cost_digest=operation.digest(),
            memory_cost_digest=memory.digest(),
            periodic_digest=periodic.digest(),
            execution_plan_digest=execution_plan.digest(),
            assumptions=(
                "axis multiplicity has one owner among Work, grid, periodic, persistent, or non-work",
                "all resolved periodic and finite axes are represented by recursive RegionIR",
                "parallel and vector loops already consumed by Work are not repeated",
            ),
            _kernel_ir=kernel_ir,
            _region_ir=region_ir,
            _execution_region_plan=execution_plan,
        )
    except Exception as error:  # noqa: BLE001 - stable third-party boundary
        return SourceNativeLatencyProjection(
            loaded.revision,
            "H200_SXM.microbench",
            "unsupported",
            "unsupported",
            reason=(
                "recursive source native projection failed without an approved "
                f"fallback: {type(error).__name__}: {error}"
            ),
        )


__all__ = [
    "NATIVE_PROJECTION_SCHEMA_VERSION",
    "AxisMultiplicityEvidence",
    "FiniteOrderResult",
    "GuardedAlternativeEvidence",
    "PersistentAssignmentEvidence",
    "PersistentAssignmentProjection",
    "PersistentClassTiming",
    "PersistentCompositionEvidence",
    "PhaseTimingBinding",
    "ScenarioLatencyResult",
    "SourceNativeLatencyProjection",
    "SourceRegionEvidence",
    "SourceRegionProjection",
    "model_source_native_latency",
]
