"""Stable adapter contracts for TileSight passive-cache modeling.

The official TileSight ``CacheProblem`` is deliberately an opaque execution
object here.  Everything needed to audit or rebuild it is adapter-owned and
canonical-JSON serializable; the foreign object itself never enters a public
report or digest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Literal

from ..contracts import content_digest
from ..models import Diagnostic
from ..phase_facts import PhaseFactIndex
from ..vnext_schema import AnalysisPlanBundle
from .contracts import MultiplicityLedger


def _text(label: str, value: str) -> None:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{label} must be normalized non-empty text")


def _positive_int(label: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")


def _nonnegative_float(label: str, value: float) -> None:
    if type(value) not in {int, float} or not isfinite(float(value)) or value < 0:
        raise ValueError(f"{label} must be finite and non-negative")


def _positive_float(label: str, value: float) -> None:
    _nonnegative_float(label, value)
    if value <= 0:
        raise ValueError(f"{label} must be positive")


def _digest(label: str, value: str) -> None:
    if type(value) is not str or len(value) != 64:
        raise ValueError(f"{label} must be a SHA-256 digest")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{label} must be lowercase hexadecimal") from error
    if value != value.lower():
        raise ValueError(f"{label} must be lowercase hexadecimal")


def _unique(label: str, values: tuple[str, ...], *, nonempty: bool = False) -> None:
    if nonempty and not values:
        raise ValueError(f"{label} must not be empty")
    if any(type(item) is not str or not item for item in values):
        raise ValueError(f"{label} must contain non-empty strings")
    if len(values) != len(set(values)):
        raise ValueError(f"{label} must be unique")


@dataclass(frozen=True)
class CacheArchitectureSnapshot:
    architecture_id: str
    source_revision: str
    sm_count: int
    l2_capacity_bytes: int
    l1_5_group_size: int | None
    l1_5_capacity_per_group_bytes: int | None
    l1_5_associativity: int | None
    l1_5_cacheline_bytes: int | None
    smem_capacity_per_sm_bytes: int

    def __post_init__(self) -> None:
        _text("cache architecture_id", self.architecture_id)
        _text("cache source_revision", self.source_revision)
        _positive_int("cache sm_count", self.sm_count)
        _positive_int("cache l2_capacity_bytes", self.l2_capacity_bytes)
        _positive_int(
            "cache smem_capacity_per_sm_bytes", self.smem_capacity_per_sm_bytes
        )
        optional = (
            self.l1_5_group_size,
            self.l1_5_capacity_per_group_bytes,
            self.l1_5_associativity,
            self.l1_5_cacheline_bytes,
        )
        if any(item is None for item in optional) != all(
            item is None for item in optional
        ):
            raise ValueError(
                "L1.5 architecture fields must be all present or all absent"
            )
        for label, value in zip(
            (
                "l1_5_group_size",
                "l1_5_capacity_per_group_bytes",
                "l1_5_associativity",
                "l1_5_cacheline_bytes",
            ),
            optional,
        ):
            if value is not None:
                _positive_int(label, value)


@dataclass(frozen=True)
class MemoryServiceCapacitySnapshot:
    tilesight_revision: str
    architecture_profile: Literal["H200_SXM.set_to_microbench"]
    architecture_payload_digest: str
    clock_policy: str
    ddr_effective_bytes_per_s: float
    l2_effective_bytes_per_s: float
    l1_5_effective_bytes_per_s: float | None
    smem_effective_bytes_per_s: float
    resource_sources: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _text("capacity tilesight_revision", self.tilesight_revision)
        if self.architecture_profile != "H200_SXM.set_to_microbench":
            raise ValueError("unsupported memory-service architecture profile")
        _digest("architecture_payload_digest", self.architecture_payload_digest)
        _text("capacity clock_policy", self.clock_policy)
        for label, value in (
            ("DDR capacity", self.ddr_effective_bytes_per_s),
            ("L2 capacity", self.l2_effective_bytes_per_s),
            ("SMEM capacity", self.smem_effective_bytes_per_s),
        ):
            _positive_float(label, value)
        if self.l1_5_effective_bytes_per_s is not None:
            _positive_float("L1.5 capacity", self.l1_5_effective_bytes_per_s)
        names = tuple(item[0] for item in self.resource_sources)
        _unique("capacity resource source names", names, nonempty=True)
        if any(len(item) != 2 or not item[1] for item in self.resource_sources):
            raise ValueError(
                "capacity resource sources must contain (resource, derivation)"
            )


@dataclass(frozen=True)
class CacheModelConfigSnapshot:
    model_revision: str
    backend: Literal["tile_reuse_distance"]
    distance_unit: Literal["tile_allocation"]
    reuse_unit_policy: Literal["minimum_enabled_allocation"]
    l2_associativity: int
    l2_cacheline_bytes: int
    field_sources: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _text("cache model_revision", self.model_revision)
        if self.backend != "tile_reuse_distance":
            raise ValueError("cache backend must be tile_reuse_distance")
        if self.distance_unit != "tile_allocation":
            raise ValueError("cache distance unit must be tile_allocation")
        if self.reuse_unit_policy != "minimum_enabled_allocation":
            raise ValueError("unsupported cache reuse-unit policy")
        _positive_int("L2 associativity", self.l2_associativity)
        _positive_int("L2 cache-line bytes", self.l2_cacheline_bytes)
        _unique(
            "cache-model field names",
            tuple(item[0] for item in self.field_sources),
            nonempty=True,
        )
        if any(len(item) != 2 or not item[1] for item in self.field_sources):
            raise ValueError("cache-model field sources must contain (field, source)")


@dataclass(frozen=True)
class CacheModelAssumptionSnapshot:
    model_revision: str
    backend: Literal["tile_reuse_distance"]
    distance_unit: Literal["tile_allocation"]
    reuse_unit_bytes: float
    reuse_unit_policy: Literal["minimum_enabled_allocation"]
    l2_associativity: int
    l2_cacheline_bytes: int
    field_sources: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        CacheModelConfigSnapshot(
            self.model_revision,
            self.backend,
            self.distance_unit,
            self.reuse_unit_policy,
            self.l2_associativity,
            self.l2_cacheline_bytes,
            self.field_sources,
        )
        _positive_float("cache reuse_unit_bytes", self.reuse_unit_bytes)


@dataclass(frozen=True)
class CacheProjectionPolicy:
    sample_budget: int | None = 512
    seed: int = 0
    reduction_mode: Literal["auto", "stable_shadow_cohort", "anonymous_inner"] = "auto"
    unknown_traversal: Literal["reject", "row_major_if_proved"] = "reject"
    transaction_policy: Literal["ideal_aligned", "payload_only"] = "ideal_aligned"

    def __post_init__(self) -> None:
        if self.sample_budget is not None:
            _positive_int("cache sample_budget", self.sample_budget)
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("cache seed must be a non-negative integer")
        if self.reduction_mode not in {
            "auto",
            "stable_shadow_cohort",
            "anonymous_inner",
        }:
            raise ValueError("unknown cache reduction mode")
        if self.unknown_traversal not in {"reject", "row_major_if_proved"}:
            raise ValueError("unknown cache traversal policy")
        if self.transaction_policy not in {"ideal_aligned", "payload_only"}:
            raise ValueError("unknown cache transaction policy")


@dataclass(frozen=True)
class CacheTraversalSnapshot:
    kind: Literal["panel_row", "row_major"]
    source: Literal[
        "semantic_threadblock_swizzle",
        "semantic_default_launch_order",
        "policy_row_major_if_proved",
    ]
    sm_count: int
    row_panel: int | None = None
    wave_size: int | None = None
    # Cache-coordinate order, not runtime CTA execution order. RowMajorTraversal
    # varies the last coordinate fastest; retain the source binding explicitly.
    coordinate_bindings: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _positive_int("cache traversal sm_count", self.sm_count)
        if self.kind == "panel_row":
            if self.row_panel is None or self.wave_size is not None:
                raise ValueError("panel traversal requires only row_panel")
            _positive_int("cache traversal row_panel", self.row_panel)
        elif self.kind == "row_major":
            if self.wave_size is None or self.row_panel is not None:
                raise ValueError("row-major traversal requires only wave_size")
            _positive_int("cache traversal wave_size", self.wave_size)
        else:
            raise ValueError("unknown cache traversal kind")


@dataclass(frozen=True)
class CachePhaseAccessWork:
    """Logical bytes for one phase occurrence, supplied by semantic Work."""

    access_id: str
    operation_id: str
    phase_id: str
    bytes_per_phase_occurrence: int | None

    def __post_init__(self) -> None:
        for name in ("access_id", "operation_id", "phase_id"):
            _text(name, getattr(self, name))
        value = self.bytes_per_phase_occurrence
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError("phase access bytes must be nonnegative integers or unknown")


@dataclass(frozen=True)
class CacheProjectionRequest:
    schema_version: str
    bundle: AnalysisPlanBundle = field(repr=False, compare=False)
    modeling_region_id: str
    architecture: CacheArchitectureSnapshot
    model_config: CacheModelConfigSnapshot
    policy: CacheProjectionPolicy = CacheProjectionPolicy()
    multiplicity: MultiplicityLedger | None = None
    phase_access_work: tuple[CachePhaseAccessWork, ...] | None = None
    request_digest: str = field(init=False)

    def __post_init__(self) -> None:
        _text("cache request schema_version", self.schema_version)
        if type(self.bundle) is not AnalysisPlanBundle:
            raise TypeError("cache request requires an exact AnalysisPlanBundle")
        if (
            self.multiplicity is not None
            and type(self.multiplicity) is not MultiplicityLedger
        ):
            raise TypeError("cache request multiplicity must be a MultiplicityLedger")
        PhaseFactIndex.build(self.bundle)
        if self.phase_access_work is not None:
            if self.multiplicity is None:
                raise ValueError("phase access Work requires its multiplicity ledger")
            if type(self.phase_access_work) is not tuple or any(
                type(item) is not CachePhaseAccessWork for item in self.phase_access_work
            ):
                raise TypeError("phase access Work must contain CachePhaseAccessWork records")
            _unique("phase access Work IDs", tuple(item.access_id for item in self.phase_access_work))
            operations = {item.id: item for item in self.bundle.semantic.operations}
            index = PhaseFactIndex.build(self.bundle)
            for item in self.phase_access_work:
                operation = operations.get(item.operation_id)
                if operation is None or item.access_id not in operation.access_ids:
                    raise ValueError("phase access Work has an invalid semantic owner")
                if index.direct_phase_ids_for_semantic_fact(item.access_id) != (item.phase_id,):
                    raise ValueError("phase access Work disagrees with direct phase ownership")
        _text("cache modeling_region_id", self.modeling_region_id)
        graph = self.bundle.resolved_schedule
        assert graph is not None
        regions = {item.id: item for item in graph.execution_regions}
        if self.modeling_region_id not in regions:
            raise ValueError(
                "cache modeling region does not exist in resolved schedule"
            )
        owned_phases: list[str] = []

        def visit(region_id: str) -> None:
            region = regions[region_id]
            owned_phases.extend(region.phase_ids)
            for child_id in region.child_ids:
                visit(child_id)

        visit(self.modeling_region_id)
        if not owned_phases:
            raise ValueError("cache modeling region does not own any phase")
        object.__setattr__(
            self,
            "request_digest",
            content_digest(
                {
                    "schema_version": self.schema_version,
                    "facts_digest": self.bundle.facts_digest,
                    "modeling_region_id": self.modeling_region_id,
                    "architecture": self.architecture,
                    "model_config": self.model_config,
                    "policy": self.policy,
                    "multiplicity": self.multiplicity,
                    **({"phase_access_work": self.phase_access_work}
                       if self.phase_access_work is not None else {}),
                }
            ),
        )

    def phase_fact_index(self) -> PhaseFactIndex:
        """Build the sole non-owning index internally from the request bundle."""

        return PhaseFactIndex.build(self.bundle)


@dataclass(frozen=True)
class CacheAccessBinding:
    cache_access_name: str
    semantic_access_ids: tuple[str, ...]
    phase_id: str
    buffer_id: str
    allocation_id: str
    mode: Literal["read", "write", "atomic"]
    transport: str
    payload_bytes_per_request: float
    semantic_placement: Literal["inner", "pre_loop", "post_loop"]
    tilesight_placement: Literal["tile", "legacy_wave_boundary"]
    modeled_occurrence_scope: Literal["once_per_inner_iteration", "once_per_outer_tile"]
    cache_events_per_phase_occurrence: int
    inner_expansion_factor_for_kernel_report: int
    repetitions: int
    frequency_weight: float

    def __post_init__(self) -> None:
        for label, value in (
            ("cache access name", self.cache_access_name),
            ("cache phase ID", self.phase_id),
            ("cache buffer ID", self.buffer_id),
            ("cache allocation ID", self.allocation_id),
            ("cache transport", self.transport),
        ):
            _text(label, value)
        _unique("semantic access IDs", self.semantic_access_ids, nonempty=True)
        if self.mode not in {"read", "write", "atomic"}:
            raise ValueError("unknown cache access mode")
        _positive_float("payload bytes per request", self.payload_bytes_per_request)
        if self.semantic_placement not in {"inner", "pre_loop", "post_loop"}:
            raise ValueError("unknown semantic cache placement")
        if self.tilesight_placement not in {"tile", "legacy_wave_boundary"}:
            raise ValueError("unknown TileSight cache placement")
        if self.modeled_occurrence_scope not in {
            "once_per_inner_iteration",
            "once_per_outer_tile",
        }:
            raise ValueError("unknown cache occurrence scope")
        for label, value in (
            (
                "cache events per phase occurrence",
                self.cache_events_per_phase_occurrence,
            ),
            ("inner expansion factor", self.inner_expansion_factor_for_kernel_report),
            ("cache repetitions", self.repetitions),
        ):
            _positive_int(label, value)
        if self.cache_events_per_phase_occurrence != self.repetitions:
            raise ValueError("cache event multiplicity must equal repetitions")
        if (
            self.modeled_occurrence_scope == "once_per_outer_tile"
            and self.inner_expansion_factor_for_kernel_report != 1
        ):
            raise ValueError(
                "outer-tile cache event cannot expand across inner iterations"
            )
        if self.frequency_weight != 1.0:
            raise ValueError(
                "generic cache projection requires frequency_weight == 1.0"
            )


@dataclass(frozen=True)
class AccessCostOwnership:
    semantic_access_id: str
    phase_id: str
    owner: Literal["cache_hierarchy", "legacy_direct_stream", "unresolved"]
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _text("owned semantic access ID", self.semantic_access_id)
        _text("owned phase ID", self.phase_id)
        if self.owner not in {"cache_hierarchy", "legacy_direct_stream", "unresolved"}:
            raise ValueError("unknown access cost owner")
        _unique("access cost evidence IDs", self.evidence_ids, nonempty=True)


@dataclass(frozen=True)
class MemoryResourceCostOwnership:
    phase_id: str
    semantic_access_id: str
    resource: Literal["memory.ddr", "memory.l2", "memory.l1_5", "memory.smem"]
    owner: Literal["cache_hierarchy", "shared_memory_binder", "legacy_direct_stream"]
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _text("memory owner phase ID", self.phase_id)
        _text("memory owner access ID", self.semantic_access_id)
        if self.resource not in {
            "memory.ddr",
            "memory.l2",
            "memory.l1_5",
            "memory.smem",
        }:
            raise ValueError("unknown memory resource")
        if self.owner not in {
            "cache_hierarchy",
            "shared_memory_binder",
            "legacy_direct_stream",
        }:
            raise ValueError("unknown memory resource owner")
        if self.owner == "cache_hierarchy" and self.resource == "memory.smem":
            raise ValueError("cache hierarchy cannot own shared-memory numeric service")
        if self.owner == "shared_memory_binder" and self.resource != "memory.smem":
            raise ValueError("shared-memory binder can only own memory.smem")
        _unique("memory owner evidence IDs", self.evidence_ids, nonempty=True)


@dataclass(frozen=True)
class CacheProjectionReport:
    status: Literal["complete", "approximate", "insufficient_evidence"]
    cache_problem_digest: str | None
    covered_access_ids: tuple[str, ...]
    uncovered_access_ids: tuple[str, ...]
    assumptions: tuple[str, ...]
    diagnostics: tuple[Diagnostic, ...]
    traversal_provenance: CacheTraversalSnapshot | None = None

    def __post_init__(self) -> None:
        if self.status not in {"complete", "approximate", "insufficient_evidence"}:
            raise ValueError("unknown cache projection status")
        _unique("covered cache access IDs", self.covered_access_ids)
        _unique("uncovered cache access IDs", self.uncovered_access_ids)
        if set(self.covered_access_ids) & set(self.uncovered_access_ids):
            raise ValueError("covered and uncovered cache accesses must be disjoint")
        if self.status == "insufficient_evidence":
            if (
                self.cache_problem_digest is not None
                or not self.uncovered_access_ids
                or self.traversal_provenance is not None
            ):
                raise ValueError(
                    "insufficient cache projection requires uncovered accesses and no problem"
                )
        else:
            if (
                self.cache_problem_digest is None
                or self.uncovered_access_ids
                or type(self.traversal_provenance) is not CacheTraversalSnapshot
            ):
                raise ValueError(
                    "usable cache projection requires a digest and full access coverage"
                )
            _digest("cache_problem_digest", self.cache_problem_digest)
        if self.status == "approximate" and not self.assumptions:
            raise ValueError(
                "approximate cache projection requires declared assumptions"
            )


@dataclass(frozen=True)
class CacheProjectionResult:
    request_digest: str
    problem: Any = field(repr=False, compare=False)
    model_assumptions: CacheModelAssumptionSnapshot | None
    bindings: tuple[CacheAccessBinding, ...]
    cost_ownership: tuple[AccessCostOwnership, ...]
    resource_cost_ownership: tuple[MemoryResourceCostOwnership, ...]
    report: CacheProjectionReport

    def __post_init__(self) -> None:
        _digest("cache request digest", self.request_digest)
        usable = self.report.status in {"complete", "approximate"}
        if usable != (self.problem is not None) or usable != (
            self.model_assumptions is not None
        ):
            raise ValueError(
                "cache problem/assumptions disagree with projection status"
            )
        names = tuple(item.cache_access_name for item in self.bindings)
        _unique("cache binding names", names)
        binding_pairs = tuple(
            (access_id, item.phase_id)
            for item in self.bindings
            for access_id in item.semantic_access_ids
        )
        if len(binding_pairs) != len(set(binding_pairs)):
            raise ValueError("one semantic cache event has multiple phase bindings")
        owner_pairs = tuple(
            (item.semantic_access_id, item.phase_id) for item in self.cost_ownership
        )
        if len(owner_pairs) != len(set(owner_pairs)):
            raise ValueError(
                "semantic access/phase pair must have exactly one cost owner"
            )
        resource_keys = tuple(
            (item.phase_id, item.semantic_access_id, item.resource)
            for item in self.resource_cost_ownership
        )
        if len(resource_keys) != len(set(resource_keys)):
            raise ValueError("memory resource key must have exactly one numeric owner")
        covered = set(self.report.covered_access_ids)
        uncovered = set(self.report.uncovered_access_ids)
        if covered != {access_id for access_id, _phase_id in binding_pairs}:
            raise ValueError("covered access IDs must equal cache bindings")
        if covered | uncovered != {
            item.semantic_access_id for item in self.cost_ownership
        }:
            raise ValueError("covered/uncovered access conservation failed")
        cache_owned = {
            (item.semantic_access_id, item.phase_id)
            for item in self.cost_ownership
            if item.owner == "cache_hierarchy"
        }
        if cache_owned != set(binding_pairs):
            raise ValueError("cache bindings must equal cache-hierarchy cost ownership")
        if any(
            item.owner == "cache_hierarchy"
            and (item.semantic_access_id, item.phase_id) not in cache_owned
            for item in self.resource_cost_ownership
        ):
            raise ValueError("cache resource ownership lacks access-level ownership")

    def public_payload(self) -> dict[str, Any]:
        """Return canonical adapter data without the foreign TileSight object."""

        return {
            "request_digest": self.request_digest,
            "model_assumptions": self.model_assumptions,
            "bindings": self.bindings,
            "cost_ownership": self.cost_ownership,
            "resource_cost_ownership": self.resource_cost_ownership,
            "report": self.report,
        }


@dataclass(frozen=True)
class MemoryTrafficEvidence:
    payload_read_bytes: float = 0.0
    payload_write_bytes: float = 0.0
    l1_5_request_bytes: float = 0.0
    l2_request_bytes: float = 0.0
    ddr_read_bytes: float = 0.0
    ddr_write_bytes: float = 0.0
    rfo_bytes: float = 0.0
    dirty_created_bytes: float = 0.0
    dirty_eviction_writeback_bytes: float = 0.0
    dirty_terminal_flush_bytes: float = 0.0
    dirty_resident_bytes: float = 0.0
    transaction_amplification_bytes: float = 0.0

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            _nonnegative_float(name, getattr(self, name))
        error = abs(
            self.dirty_created_bytes
            - self.dirty_eviction_writeback_bytes
            - self.dirty_terminal_flush_bytes
            - self.dirty_resident_bytes
        )
        if error > 1e-9 * max(self.dirty_created_bytes, 1.0):
            raise ValueError("dirty traffic violates conservation")


@dataclass(frozen=True)
class AccessCacheEvidence:
    cache_access_name: str
    semantic_access_ids: tuple[str, ...]
    phase_id: str
    semantic_placement: Literal["inner", "pre_loop", "post_loop"]
    tilesight_placement: str
    modeled_occurrence_scope: str
    request_count: float
    l1_5_hit_rate: float
    l2_served_rate: float
    l2_hit_rate_of_l1_5_misses: float
    ddr_miss_rate: float
    payload_read_bytes: float
    payload_write_bytes: float
    l1_5_request_bytes: float
    l2_request_bytes: float
    ddr_read_bytes: float
    ddr_write_bytes: float
    rfo_bytes: float
    transaction_amplification_bytes: float

    def __post_init__(self) -> None:
        _text("cache evidence access name", self.cache_access_name)
        _unique(
            "cache evidence semantic access IDs",
            self.semantic_access_ids,
            nonempty=True,
        )
        _text("cache evidence phase ID", self.phase_id)
        for label in (
            "request_count",
            "payload_read_bytes",
            "payload_write_bytes",
            "l1_5_request_bytes",
            "l2_request_bytes",
            "ddr_read_bytes",
            "ddr_write_bytes",
            "rfo_bytes",
            "transaction_amplification_bytes",
        ):
            _nonnegative_float(label, getattr(self, label))
        for label in (
            "l1_5_hit_rate",
            "l2_served_rate",
            "l2_hit_rate_of_l1_5_misses",
            "ddr_miss_rate",
        ):
            value = getattr(self, label)
            _nonnegative_float(label, value)
            if value > 1.0 + 1e-12:
                raise ValueError(f"{label} cannot exceed one")
        if (
            self.request_count
            and abs(self.l1_5_hit_rate + self.l2_served_rate + self.ddr_miss_rate - 1.0)
            > 1e-9
        ):
            raise ValueError("cache service rates must sum to one")


@dataclass(frozen=True)
class MemoryHierarchyEvidence:
    schema_version: str
    request_digest: str
    cache_problem_digest: str
    tilesight_revision: str
    status: Literal["complete", "approximate"]
    per_access: tuple[AccessCacheEvidence, ...]
    aggregate_l1_5_hit_rate: float
    aggregate_l2_hit_rate_of_l1_5_misses: float
    aggregate_ddr_miss_rate: float
    total_traffic: MemoryTrafficEvidence
    model_assumptions: CacheModelAssumptionSnapshot
    assumptions: tuple[str, ...]
    diagnostics: tuple[Diagnostic, ...]
    traversal_provenance: CacheTraversalSnapshot

    def __post_init__(self) -> None:
        _text("memory hierarchy schema_version", self.schema_version)
        _digest("memory hierarchy request_digest", self.request_digest)
        _digest("memory hierarchy cache_problem_digest", self.cache_problem_digest)
        _text("memory hierarchy tilesight_revision", self.tilesight_revision)
        if self.status not in {"complete", "approximate"}:
            raise ValueError("memory hierarchy evidence must be usable")
        _unique(
            "memory hierarchy access names",
            tuple(item.cache_access_name for item in self.per_access),
            nonempty=True,
        )
        for label in (
            "aggregate_l1_5_hit_rate",
            "aggregate_l2_hit_rate_of_l1_5_misses",
            "aggregate_ddr_miss_rate",
        ):
            value = getattr(self, label)
            _nonnegative_float(label, value)
            if value > 1.0 + 1e-12:
                raise ValueError(f"{label} cannot exceed one")
        if self.status == "approximate" and not self.assumptions:
            raise ValueError("approximate memory hierarchy evidence needs assumptions")
        if type(self.traversal_provenance) is not CacheTraversalSnapshot:
            raise TypeError("memory hierarchy evidence requires traversal provenance")


__all__ = [
    "AccessCacheEvidence",
    "AccessCostOwnership",
    "CacheAccessBinding",
    "CacheArchitectureSnapshot",
    "CacheModelAssumptionSnapshot",
    "CacheModelConfigSnapshot",
    "CacheProjectionPolicy",
    "CacheProjectionReport",
    "CacheProjectionRequest",
    "CacheProjectionResult",
    "CacheTraversalSnapshot",
    "MemoryHierarchyEvidence",
    "MemoryResourceCostOwnership",
    "MemoryServiceCapacitySnapshot",
    "MemoryTrafficEvidence",
]
