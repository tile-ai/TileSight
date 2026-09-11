"""Canonical topology contracts for semantic work and model input."""
from __future__ import annotations

from collections.abc import Iterable, Mapping

from dataclasses import dataclass, replace

from hashlib import sha256

from math import isfinite

from types import MappingProxyType

from typing import Any, Literal

from .policies import ERROR_CODES, PROBE_BY_SCOPE, RESULT_AXES

from ..core import Diagnostic

from .common import LoweringScope, NumericScope, ReadinessState, SemanticStatus, WorkStatus, TopologyStatus, LaunchStatus, CostStatus, ExecutionStatus, WorkFamily, JsonFields, _require_id, _require_official_id, _require_choice, _require_unique, _freeze_json, _freeze_fields, _field_keys, _STATIC_READINESS_FLAGS
from .facts import DimensionProvenance, FieldProvenance, WorkEvidence, LogicalWorkSpec, AccessProjectionSet, SynchronizationWork, WorkFacet, InterpretedWork, PhaseWorkProjection, WorkAxisOwnership, WorkDomainOwnership, PhaseTopologyCostContext, LoweringEvidenceRecord, LoweringEvidence

@dataclass(frozen=True)
class TopologySummary:
    phase_ids: tuple[str, ...]
    region_ids: tuple[str, ...]
    dependency_count: int
    carry_count: int
    pipeline_buffer_count: int
    actor_count: int
    multiplicity_entry_count: int

    def __post_init__(self) -> None:
        _require_unique("topology phase_ids", self.phase_ids)
        _require_unique("topology region_ids", self.region_ids)
        for label, value in (
            ("dependency_count", self.dependency_count),
            ("carry_count", self.carry_count),
            ("pipeline_buffer_count", self.pipeline_buffer_count),
            ("actor_count", self.actor_count),
            ("multiplicity_entry_count", self.multiplicity_entry_count),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"{label} must be a non-negative integer")


@dataclass(frozen=True)
class SemanticAnalysisReport:
    semantic_status: SemanticStatus
    work_status: WorkStatus
    topology_status: TopologyStatus
    interpreted_work: tuple[InterpretedWork, ...]
    topology_summary: TopologySummary
    evidence: LoweringEvidence
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        _require_choice(
            "semantic status", self.semantic_status, RESULT_AXES["semantic"]
        )
        _require_choice("work status", self.work_status, RESULT_AXES["work"])
        _require_choice(
            "topology status", self.topology_status, RESULT_AXES["topology"]
        )
        _require_unique(
            "interpreted operation IDs",
            tuple(item.operation_id for item in self.interpreted_work),
        )
        if self.work_status == "complete" and any(
            item.status != "complete" for item in self.interpreted_work
        ):
            raise ValueError("complete work report contains incomplete interpretation")


@dataclass(frozen=True)
class ActorAssignment:
    actor_id: str
    role: Literal["transfer", "tensor", "scalar", "reduce", "mixed"]
    phase_ids: tuple[str, ...]
    sequence: tuple[str, ...]
    execution_scope: str
    hint_fact_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_official_id("actor_id", self.actor_id)
        _require_choice(
            "actor role", self.role, ("transfer", "tensor", "scalar", "reduce", "mixed")
        )
        _require_unique("actor phase_ids", self.phase_ids, nonempty=True)
        _require_unique("actor sequence", self.sequence, nonempty=True)
        if set(self.sequence) != set(self.phase_ids):
            raise ValueError("actor sequence must cover exactly its phase_ids")
        _require_choice(
            "actor execution_scope",
            self.execution_scope,
            ("unspecified", "thread", "warp", "warpgroup", "cta", "cta_group"),
        )
        for phase_id in self.phase_ids:
            _require_official_id("actor phase_id", phase_id)
        _require_unique("actor hint_fact_ids", self.hint_fact_ids)


@dataclass(frozen=True)
class CostBindingDescriptor:
    phase_id: str
    component_id: str
    accepted_work_schema: str
    logical_resources: tuple[str, ...]
    calibration_key_fields: JsonFields
    context_fields: tuple[str, ...]
    conflict_policy: Literal["exclusive_component"] = "exclusive_component"
    composition_policy: Literal["calibrated_workload_timing"] = (
        "calibrated_workload_timing"
    )

    def __post_init__(self) -> None:
        for label, value in (
            ("cost binding phase_id", self.phase_id),
            ("cost binding component_id", self.component_id),
            ("accepted_work_schema", self.accepted_work_schema),
        ):
            (
                _require_official_id(label, value)
                if label == "cost binding phase_id"
                else _require_id(label, value)
            )
        _require_unique("logical_resources", self.logical_resources, nonempty=True)
        for resource in self.logical_resources:
            _require_official_id("logical resource", resource)
        object.__setattr__(
            self,
            "calibration_key_fields",
            _freeze_fields("calibration_key_fields", self.calibration_key_fields),
        )
        _require_unique("context_fields", self.context_fields)
        _require_choice(
            "cost conflict_policy", self.conflict_policy, ("exclusive_component",)
        )
        _require_choice(
            "cost composition_policy",
            self.composition_policy,
            ("calibrated_workload_timing",),
        )


@dataclass(frozen=True)
class ResourceOrderBinding:
    resource: str
    phase_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_official_id("resource", self.resource)
        _require_unique("resource order phase_ids", self.phase_ids, nonempty=True)
        for phase_id in self.phase_ids:
            _require_official_id("resource order phase_id", phase_id)
        _require_unique("resource order evidence_ids", self.evidence_ids, nonempty=True)


@dataclass(frozen=True)
class PipelineReleaseRequirement:
    """Deferred proof obligation for a multi-consumer pipeline release.

    Structural lowering may prove the complete consumer frontier before work
    components have declared logical resources. It must not invent the single
    ``PipelineBuffer.release`` event required by TileSight. This contract carries
    that frontier across the Stage 3/4 boundary so resource ordering can select
    the unique last consumer, or reject the graph.
    """

    pipeline_id: str
    candidate_phase_ids: tuple[str, ...]
    required_work_family: WorkFamily
    resolution_policy: Literal["last_on_common_resource"]
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_id("pipeline release requirement ID", self.pipeline_id)
        _require_unique(
            "pipeline release candidates", self.candidate_phase_ids, nonempty=True
        )
        if len(self.candidate_phase_ids) < 2:
            raise ValueError("deferred pipeline release requires multiple candidates")
        for phase_id in self.candidate_phase_ids:
            _require_official_id("pipeline release candidate", phase_id)
        _require_choice(
            "pipeline release work family",
            self.required_work_family,
            ("transfer", "contraction", "pointwise", "reduction"),
        )
        if self.resolution_policy != "last_on_common_resource":
            raise ValueError("unknown pipeline release resolution policy")
        _require_unique(
            "pipeline release requirement evidence_ids",
            self.evidence_ids,
            nonempty=True,
        )


@dataclass(frozen=True)
class PipelineReleaseBinding:
    """Unique official release event proved from a resource total order."""

    pipeline_id: str
    release_phase_id: str
    ordering_resources: tuple[str, ...]
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_id("pipeline release binding ID", self.pipeline_id)
        _require_official_id("pipeline release phase", self.release_phase_id)
        _require_unique(
            "pipeline release ordering resources",
            self.ordering_resources,
            nonempty=True,
        )
        for resource in self.ordering_resources:
            _require_official_id("pipeline release ordering resource", resource)
        _require_unique(
            "pipeline release binding evidence_ids", self.evidence_ids, nonempty=True
        )


@dataclass(frozen=True)
class MultiplicityMirror:
    """Typed equality witness for one representational multiplicity target."""

    target_path: str
    value: int | str
    source_fact_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_id("multiplicity mirror target_path", self.target_path)
        if type(self.value) is int and self.value <= 0:
            raise ValueError("multiplicity mirror value must be positive")
        if type(self.value) not in {int, str} or not self.value:
            raise TypeError(
                "multiplicity mirror value must be a positive int or symbol"
            )
        _require_unique(
            "multiplicity mirror source_fact_ids", self.source_fact_ids, nonempty=True
        )


@dataclass(frozen=True)
class MultiplicityLedgerEntry:
    entry_id: str
    axis_fact_id: str
    slice_spec: JsonFields
    extent: int | str
    applied_multiplier_owner: Literal[
        "work",
        "actor_instances",
        "finite_region",
        "periodic_iteration",
        "persistent_assignment",
        "work_grid",
        "predicate",
        "non_work_mapping",
    ]
    representational_mirrors: tuple[MultiplicityMirror, ...]
    proof_evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_id("multiplicity entry_id", self.entry_id)
        _require_id("multiplicity axis_fact_id", self.axis_fact_id)
        if type(self.extent) is int and self.extent <= 0:
            raise ValueError("multiplicity extent must be positive")
        if type(self.extent) not in {int, str} or not self.extent:
            raise TypeError("multiplicity extent must be a positive int or symbol")
        object.__setattr__(
            self,
            "slice_spec",
            _freeze_fields("multiplicity slice_spec", self.slice_spec),
        )
        mirror_paths = tuple(item.target_path for item in self.representational_mirrors)
        _require_unique("representational mirror paths", mirror_paths)
        if any(item.value != self.extent for item in self.representational_mirrors):
            raise ValueError("representational mirror value differs from ledger extent")
        _require_unique(
            "multiplicity proof_evidence_ids", self.proof_evidence_ids, nonempty=True
        )


@dataclass(frozen=True)
class MultiplicityLedger:
    entries: tuple[MultiplicityLedgerEntry, ...]

    def __post_init__(self) -> None:
        _require_unique(
            "multiplicity entry IDs",
            tuple(item.entry_id for item in self.entries),
            nonempty=True,
        )
        owners: dict[tuple[str, JsonFields], list[str]] = {}
        mirrors: dict[str, str] = {}
        for item in self.entries:
            owners.setdefault((item.axis_fact_id, item.slice_spec), []).append(
                item.applied_multiplier_owner
            )
            for mirror in item.representational_mirrors:
                previous = mirrors.setdefault(mirror.target_path, item.entry_id)
                if previous != item.entry_id:
                    raise ValueError(
                        f"representational mirror {mirror.target_path!r} belongs to multiple entries"
                    )
        duplicates = {key: value for key, value in owners.items() if len(value) != 1}
        if duplicates:
            raise ValueError(
                f"multiplicity slices require exactly one owner: {duplicates}"
            )


@dataclass(frozen=True)
class LaunchModelBinding:
    name: str | None
    work_grid: tuple[int | str, ...] | None
    physical_grid: tuple[int | str, ...] | None
    threads: int | None
    cluster: tuple[int, ...] | None
    residency: int | Literal["auto"] | None
    scheduler: str | None
    swizzle: JsonFields | None
    provenance: tuple[FieldProvenance, ...]

    def __post_init__(self) -> None:
        if self.name is not None:
            _require_official_id("launch name", self.name)
        if self.scheduler is not None:
            _require_official_id("launch scheduler", self.scheduler)
        for label, grid in (
            ("work_grid", self.work_grid),
            ("physical_grid", self.physical_grid),
        ):
            if grid is not None and (
                not grid
                or any(
                    type(item) not in {int, str}
                    or (type(item) is int and item <= 0)
                    or (type(item) is str and not item)
                    for item in grid
                )
            ):
                raise ValueError(f"{label} must contain positive ints or symbols")
        if self.threads is not None and (
            type(self.threads) is not int or self.threads <= 0
        ):
            raise ValueError("launch threads must be a positive integer")
        if self.cluster is not None and (
            not self.cluster
            or any(type(item) is not int or item <= 0 for item in self.cluster)
        ):
            raise ValueError("launch cluster must contain positive ints")
        if self.residency is not None and not (
            self.residency == "auto"
            or (type(self.residency) is int and self.residency > 0)
        ):
            raise ValueError("launch residency must be positive or 'auto'")
        if self.swizzle is not None:
            object.__setattr__(
                self, "swizzle", _freeze_fields("launch swizzle", self.swizzle)
            )
        _require_unique(
            "launch provenance fields", tuple(item.field for item in self.provenance)
        )

    def missing_required_fields(self) -> tuple[str, ...]:
        required = {
            "name": self.name,
            "work_grid": self.work_grid,
            "physical_grid": self.physical_grid,
            "threads": self.threads,
            "cluster": self.cluster,
            "residency": self.residency,
            "scheduler": self.scheduler,
            "swizzle": self.swizzle,
        }
        missing = [name for name, value in required.items() if value is None]
        provenance_fields = {
            item.field.removeprefix("launch.") for item in self.provenance
        }
        missing.extend(
            f"provenance:{name}"
            for name, value in required.items()
            if value is not None and name not in provenance_fields
        )
        return tuple(sorted(missing))

    def provenance_issues(self, scope: LoweringScope) -> tuple[str, ...]:
        by_field = {
            item.field.removeprefix("launch."): item for item in self.provenance
        }
        issues: list[str] = []
        for field, extents in (
            ("work_grid", self.work_grid),
            ("physical_grid", self.physical_grid),
            ("cluster", self.cluster),
        ):
            if extents is None or field not in by_field:
                continue
            dimensions = by_field[field].dimensions
            if tuple(item.axis for item in dimensions) != tuple(range(len(extents))):
                issues.append(f"launch.{field} lacks ordered per-dimension provenance")
            if any(item.source_kind == "unknown_default" for item in dimensions):
                issues.append(f"launch.{field} contains an unknown default dimension")
        if scope == "periodic_dag":
            wrong = sorted(
                field
                for field, item in by_field.items()
                if item.source_kind != "periodic_container_projection"
            )
            if wrong:
                issues.append(
                    f"periodic container fields lack projection provenance: {wrong}"
                )
        else:
            projected = sorted(
                field
                for field, item in by_field.items()
                if item.source_kind == "periodic_container_projection"
            )
            if projected:
                issues.append(
                    f"native launch uses projected container facts: {projected}"
                )
        return tuple(issues)


@dataclass(frozen=True)
class LaunchTopologyBinding:
    """Data-only mirror of the pinned TileSight ``LaunchTopology`` contract."""

    kind: Literal["single", "resident", "ordinary_cluster", "cooperative_cluster"]
    cluster_size: int = 1
    tma_multicast: bool = False
    operand_plan: tuple[tuple[str, str], ...] = ()
    peer_smem_resources: tuple[str, ...] = ()
    cluster_barrier_s: float = 0.0
    cluster_issue_s: float = 0.0

    def __post_init__(self) -> None:
        _require_choice(
            "launch topology kind",
            self.kind,
            ("single", "resident", "ordinary_cluster", "cooperative_cluster"),
        )
        if type(self.cluster_size) is not int or self.cluster_size <= 0:
            raise ValueError("topology cluster_size must be a positive integer")
        if self.kind in {"single", "resident"} and self.cluster_size != 1:
            raise ValueError(f"{self.kind} topology requires cluster_size=1")
        if self.kind in {"ordinary_cluster", "cooperative_cluster"} and (
            self.cluster_size <= 1
        ):
            raise ValueError(f"{self.kind} topology requires cluster_size>1")
        if type(self.tma_multicast) is not bool:
            raise TypeError("tma_multicast must be bool")
        if any(
            type(item) is not tuple
            or len(item) != 2
            or type(item[0]) is not str
            or type(item[1]) is not str
            for item in self.operand_plan
        ):
            raise TypeError("operand_plan entries must be (operand, mode) pairs")
        operands = tuple(item[0] for item in self.operand_plan)
        _require_unique("cluster operands", operands)
        for operand, mode in self.operand_plan:
            _require_official_id("cluster operand", operand)
            _require_choice(
                "cluster operand mode",
                mode,
                ("partition", "duplicate", "multicast", "peer_smem"),
            )
        _require_unique("peer-SMEM resources", self.peer_smem_resources)
        for resource in self.peer_smem_resources:
            _require_official_id("peer-SMEM resource", resource)
        for name in ("cluster_barrier_s", "cluster_issue_s"):
            value = getattr(self, name)
            if type(value) not in {int, float} or not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.kind == "cooperative_cluster" and not self.operand_plan:
            raise ValueError("cooperative_cluster requires an operand_plan")
        if self.kind != "cooperative_cluster" and self.operand_plan:
            raise ValueError("operand_plan is only valid for cooperative_cluster")


@dataclass(frozen=True)
class SmallTileLatencyBinding:
    """Data-only mirror of pinned ``SmallTileLatencyConfig``."""

    load_phases: tuple[str, ...] = ()
    fixed_load_latency_s: float = 0.0
    outstanding_credits: int = 0
    underfilled_admission_s: float = 0.0
    underfilled_efficiency: float = 1.0

    def __post_init__(self) -> None:
        _require_unique("small-tile load phases", self.load_phases)
        for phase in self.load_phases:
            _require_official_id("small-tile load phase", phase)
        for name in ("fixed_load_latency_s", "underfilled_admission_s"):
            value = getattr(self, name)
            if type(value) not in {int, float} or not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if type(self.outstanding_credits) is not int or self.outstanding_credits < 0:
            raise ValueError("outstanding_credits must be a non-negative integer")
        if (
            type(self.underfilled_efficiency) not in {int, float}
            or not isfinite(self.underfilled_efficiency)
            or not 0 < self.underfilled_efficiency <= 1
        ):
            raise ValueError("underfilled_efficiency must be in (0, 1]")
        if (
            self.fixed_load_latency_s > 0 or self.outstanding_credits > 0
        ) and not self.load_phases:
            raise ValueError("load_phases are required for latency or credit limits")


@dataclass(frozen=True)
class SearchConfigBinding:
    """Data-only mirror of the pinned periodic scheduler search controls."""

    strategy: Literal["auto", "exact", "beam"] = "auto"
    max_exact_orderings: int = 50_000
    beam_width: int = 64
    max_orders_per_resource: int = 120
    binary_search_steps: int = 70
    fixed_order_solver: Literal["auto", "difference", "highs"] = "auto"

    def __post_init__(self) -> None:
        _require_choice("search strategy", self.strategy, ("auto", "exact", "beam"))
        _require_choice(
            "fixed order solver",
            self.fixed_order_solver,
            ("auto", "difference", "highs"),
        )
        for name in (
            "max_exact_orderings",
            "beam_width",
            "max_orders_per_resource",
            "binary_search_steps",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class ResidentFixedOrderBinding:
    resource: str
    phase_order: tuple[tuple[int, str], ...]

    def __post_init__(self) -> None:
        _require_official_id("resident fixed-order resource", self.resource)
        if not self.phase_order:
            raise ValueError("resident fixed order cannot be empty")
        if len(self.phase_order) != len(set(self.phase_order)):
            raise ValueError("resident fixed order cannot contain duplicates")
        for cta, phase in self.phase_order:
            if type(cta) is not int or cta < 0:
                raise ValueError("resident fixed-order CTA must be non-negative")
            _require_official_id("resident fixed-order phase", phase)


@dataclass(frozen=True)
class ResidentScheduleBinding:
    """Data-only mirror of pinned ``ResidentScheduleConfig``."""

    resident_ctas: int
    resource_scopes: tuple[tuple[str, str], ...] = ()
    default_resource_scope: Literal["cta_local", "sm_shared", "external_priced"] = (
        "sm_shared"
    )
    order_policies: tuple[str, ...] = ("fixed", "round_robin", "cta_major")
    fixed_orders: tuple[ResidentFixedOrderBinding, ...] = ()
    search_config: SearchConfigBinding = SearchConfigBinding()
    cta_relationship: Literal["independent_resident"] = "independent_resident"

    def __post_init__(self) -> None:
        if type(self.resident_ctas) is not int or not 1 <= self.resident_ctas <= 4:
            raise ValueError("resident_ctas must be an integer in [1, 4]")
        _require_choice(
            "default resource scope",
            self.default_resource_scope,
            ("cta_local", "sm_shared", "external_priced"),
        )
        if any(
            type(item) is not tuple
            or len(item) != 2
            or type(item[0]) is not str
            or type(item[1]) is not str
            for item in self.resource_scopes
        ):
            raise TypeError("resource_scopes entries must be (resource, scope) pairs")
        resources = tuple(item[0] for item in self.resource_scopes)
        _require_unique("resident resource scopes", resources)
        for resource, scope in self.resource_scopes:
            _require_official_id("resident resource", resource)
            _require_choice(
                "resident resource scope",
                scope,
                ("cta_local", "sm_shared", "external_priced"),
            )
        _require_unique("resident order policies", self.order_policies, nonempty=True)
        for policy in self.order_policies:
            _require_choice(
                "resident order policy", policy, ("fixed", "round_robin", "cta_major")
            )
        if any(
            type(item) is not ResidentFixedOrderBinding for item in self.fixed_orders
        ):
            raise TypeError("fixed_orders must contain ResidentFixedOrderBinding")
        _require_unique(
            "resident fixed-order resources",
            tuple(item.resource for item in self.fixed_orders),
        )
        for fixed in self.fixed_orders:
            if any(cta >= self.resident_ctas for cta, _phase in fixed.phase_order):
                raise ValueError("fixed-order CTA is outside the resident group")
        if type(self.search_config) is not SearchConfigBinding:
            raise TypeError("search_config must be SearchConfigBinding")
        if self.cta_relationship != "independent_resident":
            raise ValueError("only independent_resident CTA relationship is supported")


@dataclass(frozen=True)
class NativeExecutionBinding:
    ii_mode: str | None
    unroll_threshold: int | None
    max_inline_iterations: int | None
    max_finite_iterations: int | None
    cost_source: str | None
    launch_name: str | None
    launch_topology: LaunchTopologyBinding | None
    multi_cta_policy: str | None
    resident_schedule: ResidentScheduleBinding | None
    resident_ctas_per_sm: int | None
    boundary_policy: str | None
    wave_policy: str | None
    liveness_policy: str | None
    small_tile: SmallTileLatencyBinding | None
    kernel_launch_s: float | None
    host_dispatch_s: float | None
    reject_proven_infeasible: bool | None
    provenance: tuple[FieldProvenance, ...]

    def __post_init__(self) -> None:
        for label in ("unroll_threshold", "max_inline_iterations"):
            value = getattr(self, label)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{label} must be a non-negative integer")
        if self.max_finite_iterations is not None and (
            type(self.max_finite_iterations) is not int
            or self.max_finite_iterations <= 0
        ):
            raise ValueError("max_finite_iterations must be a positive integer")
        if self.resident_ctas_per_sm is not None and (
            type(self.resident_ctas_per_sm) is not int or self.resident_ctas_per_sm <= 0
        ):
            raise ValueError("resident_ctas_per_sm must be a positive integer")
        if (
            self.unroll_threshold is not None
            and self.max_inline_iterations is not None
            and self.max_inline_iterations < self.unroll_threshold
        ):
            raise ValueError("max_inline_iterations must be >= unroll_threshold")
        if self.ii_mode is not None:
            _require_choice(
                "native ii_mode",
                self.ii_mode,
                ("resource_ii", "periodic_best", "periodic_worst"),
            )
        if self.cost_source is not None:
            _require_choice(
                "native cost_source",
                self.cost_source,
                (
                    "phase_timing",
                    "explicit_fused_static_timing",
                    "fusion_aware_oracle",
                ),
            )
        if self.launch_name is not None:
            _require_official_id("native launch_name", self.launch_name)
        if self.multi_cta_policy is not None:
            _require_choice(
                "native multi_cta_policy",
                self.multi_cta_policy,
                ("reject", "resource_bound", "constructive_best", "constructive_worst"),
            )
        if self.boundary_policy is not None:
            _require_choice(
                "native boundary_policy",
                self.boundary_policy,
                ("periodic_witness", "finite_witness", "legacy_stage"),
            )
        if self.wave_policy is not None:
            _require_choice(
                "native wave_policy", self.wave_policy, ("native", "legacy_calibrated")
            )
        if self.liveness_policy is not None:
            _require_choice(
                "native liveness_policy",
                self.liveness_policy,
                ("require_witness", "report_static"),
            )
        if self.reject_proven_infeasible is not None and (
            type(self.reject_proven_infeasible) is not bool
        ):
            raise TypeError("reject_proven_infeasible must be bool")
        for label in ("kernel_launch_s", "host_dispatch_s"):
            value = getattr(self, label)
            if value is not None and (
                type(value) not in {int, float} or not isfinite(value) or value < 0
            ):
                raise ValueError(f"{label} must be finite and non-negative")
        if self.launch_topology is not None and (
            type(self.launch_topology) is not LaunchTopologyBinding
        ):
            raise TypeError("launch_topology must be LaunchTopologyBinding")
        if self.resident_schedule is not None and (
            type(self.resident_schedule) is not ResidentScheduleBinding
        ):
            raise TypeError("resident_schedule must be ResidentScheduleBinding")
        if self.small_tile is not None and (
            type(self.small_tile) is not SmallTileLatencyBinding
        ):
            raise TypeError("small_tile must be SmallTileLatencyBinding")
        if (
            self.multi_cta_policy is not None
            and self.multi_cta_policy.startswith("constructive_")
            and self.resident_schedule is None
        ):
            raise ValueError("constructive resident policy requires resident_schedule")
        if (
            self.resident_schedule is not None
            and self.resident_ctas_per_sm is not None
            and self.resident_schedule.resident_ctas != self.resident_ctas_per_sm
        ):
            raise ValueError("resident schedule and configured residency must match")
        _require_unique(
            "native provenance fields", tuple(item.field for item in self.provenance)
        )

    def missing_required_fields(
        self, calibration_targets: Iterable[str] = ()
    ) -> tuple[str, ...]:
        required_names = (
            "ii_mode",
            "unroll_threshold",
            "max_inline_iterations",
            "max_finite_iterations",
            "cost_source",
            "launch_name",
            "launch_topology",
            "multi_cta_policy",
            "boundary_policy",
            "wave_policy",
            "liveness_policy",
            "kernel_launch_s",
            "host_dispatch_s",
            "reject_proven_infeasible",
        )
        calibrated = {
            target.removeprefix("native_execution.") for target in calibration_targets
        }
        missing = [
            name
            for name in required_names
            if getattr(self, name) is None and name not in calibrated
        ]
        provenance_fields = {
            item.field.removeprefix("native_execution.") for item in self.provenance
        }
        option_names = tuple(
            item
            for item in self.__dataclass_fields__
            if item != "provenance" and getattr(self, item) is not None
        )
        option_names = tuple(sorted(set(option_names) | calibrated))
        missing.extend(
            f"provenance:{name}"
            for name in option_names
            if name not in provenance_fields
        )
        return tuple(sorted(missing))

    def compatibility_issues(self, launch: LaunchModelBinding) -> tuple[str, ...]:
        """Return cross-contract failures that would make ``model_native`` reject."""

        issues: list[str] = []
        topology = self.launch_topology
        if (
            self.launch_name is not None
            and launch.name is not None
            and (self.launch_name != launch.name)
        ):
            issues.append("launch_name does not select LaunchModelBinding.name")
        concrete_grids = (
            launch.work_grid is not None
            and launch.physical_grid is not None
            and all(type(item) is int for item in launch.work_grid)
            and all(type(item) is int for item in launch.physical_grid)
        )
        if not concrete_grids:
            issues.append("native work_grid and physical_grid must be concrete")
        if topology is None or launch.cluster is None:
            return tuple(issues)
        cluster_size = 1
        for extent in launch.cluster:
            cluster_size *= extent
        if topology.cluster_size != cluster_size:
            issues.append("launch topology cluster_size disagrees with launch.cluster")
        cluster_kind = topology.kind in {"ordinary_cluster", "cooperative_cluster"}
        if (cluster_size > 1) != cluster_kind:
            issues.append("launch topology kind disagrees with clustered launch")
        if concrete_grids:
            rank = max(
                len(launch.work_grid), len(launch.physical_grid), len(launch.cluster)
            )

            def pad(values: tuple[int, ...]) -> tuple[int, ...]:
                return values + (1,) * (rank - len(values))

            work_grid = pad(launch.work_grid)
            physical_grid = pad(launch.physical_grid)
            cluster = pad(launch.cluster)
            expected = (
                tuple(work * group for work, group in zip(work_grid, cluster))
                if topology.kind == "cooperative_cluster"
                else work_grid
            )
            if physical_grid != expected:
                issues.append("physical_grid is inconsistent with topology semantics")
        residency = (
            self.resident_ctas_per_sm
            if self.resident_ctas_per_sm is not None
            else launch.residency
            if type(launch.residency) is int
            else 1
        )
        if topology.kind == "single" and residency > 1:
            issues.append("single topology conflicts with residency greater than one")
        if topology.kind == "cooperative_cluster" and residency != 1:
            issues.append("cooperative cluster requires residency one")
        if self.multi_cta_policy is not None and self.multi_cta_policy.startswith(
            "constructive_"
        ):
            if topology.kind != "resident":
                issues.append("constructive resident policy requires resident topology")
            if (
                self.resident_schedule is not None
                and self.resident_schedule.resident_ctas != residency
            ):
                issues.append("resident schedule does not match effective residency")
        return tuple(issues)

