"""Auditable results produced by the official TileSight scheduling calls.

Unlike :mod:`lowering.contracts`, this module deliberately owns live TileSight
artifacts.  The data-only report codec must never traverse these objects.  A
periodic result exposes the lowered ``PeriodicDAG`` but not the projected
``KernelIR`` container; a full-native result exposes the exact official input
IR and ``NativeModelResult`` that produced its duration.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Any, Literal

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.core import Diagnostic
from tilesight_for_tilelang.model.lowering.cache_cost import CacheIntegrationOutcome
from tilesight_for_tilelang.contracts.work import (
    ActorAssignment,
    CostStatus,
    ExecutionStatus,
    LaunchStatus,
    LogicalWorkSpec,
    LoweringEvidence,
    LoweringScope,
    NativeExecutionBinding,
    NonExecutableIRSummary,
    ResourceOrderBinding,
    ResultDecision,
    SemanticStatus,
    TopologyStatus,
    WorkStatus,
)
from tilesight_for_tilelang.model.lowering.costs import PhaseCostResolution, WorkCostContext


def _positive(label: str, value: float, *, zero: bool = False) -> float:
    result = float(value)
    if not isfinite(result) or result < 0.0 or (not zero and result == 0.0):
        qualifier = "non-negative" if zero else "positive"
        raise ValueError(f"{label} must be finite and {qualifier}")
    return result


def _mapping(label: str, value: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping")
    copied = dict(value)
    if any(type(key) is not str or not key for key in copied):
        raise TypeError(f"{label} keys must be non-empty strings")
    return MappingProxyType(dict(sorted(copied.items())))


@dataclass(frozen=True)
class PeriodicScheduleSummary:
    """Serializable numeric statement for one official ``PeriodicDAG``."""

    region_id: str
    selected_ii_s: float
    best_ii_s: float
    worst_ii_s: float
    resource_ii_s: float
    recurrence_ii_s: float
    credit_ii_s: float
    search_complete: bool
    endpoint_scope: Literal["model_exhaustive", "searched"]
    phase_starts: tuple[tuple[str, float], ...]
    resource_orders: tuple[tuple[str, tuple[str, ...]], ...]
    orderings_explored: int | None = None

    def __post_init__(self) -> None:
        if type(self.region_id) is not str or not self.region_id:
            raise ValueError("periodic region_id must be non-empty")
        for name in (
            "selected_ii_s",
            "best_ii_s",
            "worst_ii_s",
            "resource_ii_s",
            "recurrence_ii_s",
            "credit_ii_s",
        ):
            object.__setattr__(
                self, name, _positive(name, getattr(self, name), zero=True)
            )
        if not self.best_ii_s <= self.selected_ii_s <= self.worst_ii_s:
            raise ValueError("selected periodic II must lie inside its envelope")
        if type(self.search_complete) is not bool:
            raise TypeError("search_complete must be bool")
        expected_scope = "model_exhaustive" if self.search_complete else "searched"
        if self.endpoint_scope != expected_scope:
            raise ValueError("periodic endpoint scope differs from search completeness")
        starts = tuple(
            (str(name), _positive("phase start", value, zero=True))
            for name, value in self.phase_starts
        )
        if len({name for name, _ in starts}) != len(starts):
            raise ValueError("periodic phase starts contain duplicates")
        object.__setattr__(self, "phase_starts", starts)
        orders = tuple(
            (str(resource), tuple(str(phase) for phase in phases))
            for resource, phases in self.resource_orders
        )
        if len({resource for resource, _ in orders}) != len(orders):
            raise ValueError("periodic resource orders contain duplicates")
        object.__setattr__(self, "resource_orders", orders)
        if self.orderings_explored is not None and (
            type(self.orderings_explored) is not int or self.orderings_explored < 0
        ):
            raise ValueError("orderings_explored must be non-negative or unknown")


@dataclass(frozen=True)
class OfficialRequestGraphArtifact:
    """Data-only record of the exact adapter graph sent to TileSight.

    This snapshot is created at the assembly boundary.  It intentionally owns
    no TileSight object, so it remains reportable when the later numeric call
    fails.
    """

    request_id: str
    selected_phase_ids: tuple[str, ...]
    phases: tuple[Any, ...]
    phase_work: tuple[tuple[str, LogicalWorkSpec], ...]
    operation_kinds: tuple[tuple[str, str], ...]
    actors: tuple[ActorAssignment, ...]
    regions: tuple[Any, ...]
    dependencies: tuple[Any, ...]
    carries: tuple[Any, ...]
    pipeline_buffers: tuple[Any, ...]
    resource_orders: tuple[ResourceOrderBinding, ...]
    periodic_descriptors: tuple[Any, ...]
    static_structure_digest: str
    producer_request_digest: str
    result_artifact_digest: str | None = None

    def __post_init__(self) -> None:
        if not self.request_id or not self.selected_phase_ids:
            raise ValueError("official request graph requires identity and phases")
        if len(self.selected_phase_ids) != len(set(self.selected_phase_ids)):
            raise ValueError("official request graph repeats a phase")
        for label in ("static_structure_digest", "producer_request_digest"):
            value = getattr(self, label)
            if len(value) != 64:
                raise ValueError(f"{label} must be SHA-256")
        if self.result_artifact_digest is not None and len(
            self.result_artifact_digest
        ) != 64:
            raise ValueError("result_artifact_digest must be SHA-256")
        phase_ids = tuple(item.phase_id for item in self.phases)
        work_ids = tuple(item[0] for item in self.phase_work)
        if set(phase_ids) != set(self.selected_phase_ids) or set(work_ids) != set(
            self.selected_phase_ids
        ):
            raise ValueError("official request graph phase payload is incomplete")


@dataclass(frozen=True)
class PeriodicArtifact:
    """Official periodic DAGs and their constructive best-II schedules.

    Projected ``KernelIR``/``RegionIR`` containers are intentionally absent.
    """

    periodic_dags: Mapping[str, Any]
    schedules: Mapping[str, PeriodicScheduleSummary]
    summaries: Mapping[str, NonExecutableIRSummary]
    producer_request_digest: str
    producer_artifact_context_digest: str
    producer_live_payload_digest: str

    def __post_init__(self) -> None:
        dags = _mapping("periodic_dags", self.periodic_dags)
        schedules = _mapping("periodic schedules", self.schedules)
        summaries = _mapping("periodic summaries", self.summaries)
        if not dags or set(dags) != set(schedules) or set(dags) != set(summaries):
            raise ValueError(
                "periodic artifact mappings must have the same non-empty keys"
            )
        for region_id, schedule in schedules.items():
            if (
                not isinstance(schedule, PeriodicScheduleSummary)
                or schedule.region_id != region_id
            ):
                raise TypeError("periodic schedule differs from its mapping key")
        for region_id, summary in summaries.items():
            if (
                not isinstance(summary, NonExecutableIRSummary)
                or region_id not in summary.selected_region_ids
            ):
                raise TypeError("periodic summary does not cover its mapping key")
        for label in (
            "producer_request_digest",
            "producer_artifact_context_digest",
            "producer_live_payload_digest",
        ):
            value = getattr(self, label)
            if (
                type(value) is not str
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ValueError(f"{label} must be SHA-256")
        object.__setattr__(self, "periodic_dags", dags)
        object.__setattr__(self, "schedules", schedules)
        object.__setattr__(self, "summaries", summaries)


@dataclass(frozen=True)
class FullNativeArtifact:
    """Exact official full-native input and result retained for API consumers."""

    kernel_ir: Any
    region_ir: Any
    execution_binding: NativeExecutionBinding
    native_result: Any
    static_structure_digest: str
    kernel_body_s: float
    total_s: float
    per_work_unit_s: float
    resident_ctas_per_sm: int
    effective_resident_ctas_per_sm: int
    waves: int
    producer_request_digest: str
    producer_artifact_context_digest: str
    producer_live_payload_digest: str
    launch_s: float = 0.0
    host_dispatch_s: float = 0.0
    resident_group_s: float = 0.0
    tail_wave_s: float = 0.0
    sm_count: int = 1
    work_units: int = 1
    physical_programs: int = 1
    active_work_units: int = 1
    active_physical_ctas: int = 1
    wave_capacity: int = 1
    full_waves: int = 1
    tail_work_units: int = 0
    tail_factor: float = 0.0

    def __post_init__(self) -> None:
        if (
            self.kernel_ir is None
            or self.region_ir is None
            or self.native_result is None
        ):
            raise ValueError("full-native artifact requires official IR and result")
        if not isinstance(self.execution_binding, NativeExecutionBinding):
            raise TypeError("full-native execution binding has the wrong type")
        if (
            type(self.static_structure_digest) is not str
            or len(self.static_structure_digest) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.static_structure_digest
            )
        ):
            raise ValueError("full-native static structure digest must be SHA-256")
        for label in (
            "producer_request_digest",
            "producer_artifact_context_digest",
            "producer_live_payload_digest",
        ):
            value = getattr(self, label)
            if (
                type(value) is not str
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ValueError(f"{label} must be SHA-256")
        for name in (
            "kernel_body_s",
            "launch_s",
            "host_dispatch_s",
            "total_s",
            "per_work_unit_s",
            "resident_group_s",
            "tail_wave_s",
            "tail_factor",
        ):
            object.__setattr__(
                self, name, _positive(name, getattr(self, name), zero=True)
            )
        if self.total_s < self.kernel_body_s:
            raise ValueError("full-native total cannot be smaller than kernel body")
        for name in (
            "resident_ctas_per_sm",
            "effective_resident_ctas_per_sm",
            "sm_count",
            "work_units",
            "physical_programs",
            "active_work_units",
            "active_physical_ctas",
            "wave_capacity",
            "waves",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("full_waves", "tail_work_units"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True)
class TileSightLoweringResult:
    request_id: str
    request_scope: LoweringScope
    executable_scope: Literal["none", "periodic", "full_native"]
    artifact: PeriodicArtifact | FullNativeArtifact | None
    official_graph: OfficialRequestGraphArtifact | None
    semantic_status: SemanticStatus
    work_status: WorkStatus
    topology_status: TopologyStatus
    launch_status: LaunchStatus
    cost_status: CostStatus
    execution_status: ExecutionStatus
    execution_reason: str | None
    overall_status: str
    error_code: str | None
    numeric_scope: str | None
    cost_resolutions: tuple[PhaseCostResolution, ...]
    cost_contexts: tuple[WorkCostContext, ...]
    cache_integration: CacheIntegrationOutcome
    evidence: LoweringEvidence
    diagnostics: tuple[Diagnostic, ...]
    decision: ResultDecision

    def __post_init__(self) -> None:
        if type(self.request_id) is not str or not self.request_id:
            raise ValueError("lowering request_id must be non-empty")
        expected = self.decision
        observed = (
            self.request_scope,
            self.semantic_status,
            self.work_status,
            self.topology_status,
            self.launch_status,
            self.cost_status,
            self.execution_status,
            self.overall_status,
            self.executable_scope,
            self.error_code,
        )
        decision_values = (
            expected.request_scope,
            expected.semantic_status,
            expected.work_status,
            expected.topology_status,
            expected.launch_status,
            expected.cost_status,
            expected.execution_status,
            expected.overall_status,
            expected.executable_scope,
            expected.error_code,
        )
        if observed != decision_values:
            raise ValueError("lowering result axes differ from the central decision")
        if self.executable_scope == "none" and (
            self.artifact is not None or self.numeric_scope is not None
        ):
            raise ValueError(
                "non-executable result cannot carry an artifact or numeric scope"
            )
        if self.official_graph is not None and self.official_graph.request_id != (
            self.request_id
        ):
            raise ValueError("official graph differs from lowering request")
        elif self.executable_scope == "periodic":
            if not isinstance(self.artifact, PeriodicArtifact):
                raise TypeError("periodic result requires PeriodicArtifact")
            if self.numeric_scope is None:
                raise ValueError("periodic result requires a numeric scope")
        elif self.executable_scope == "full_native":
            if not isinstance(self.artifact, FullNativeArtifact):
                raise TypeError("full-native result requires FullNativeArtifact")
            if self.numeric_scope is None:
                raise ValueError("full-native result requires a numeric scope")
        if (
            self.overall_status == "complete"
            and self.cost_status == "complete"
            and not self.cost_resolutions
        ):
            raise ValueError("complete numeric result requires phase cost evidence")
        context_digests = {content_digest(item) for item in self.cost_contexts}
        evidence_digests = {
            item.evidence.context_digest
            for item in self.cost_resolutions
            if item.evidence is not None
        }
        if evidence_digests != context_digests:
            raise ValueError(
                "phase cost evidence and concrete wave contexts have different digests"
            )
        if self.overall_status == "complete" and any(
            item.severity == "error" for item in self.diagnostics
        ):
            raise ValueError("complete lowering result cannot contain errors")


@dataclass(frozen=True)
class TileSightLoweringSuite:
    case_id: str
    results: Mapping[str, TileSightLoweringResult]

    def __post_init__(self) -> None:
        if type(self.case_id) is not str or not self.case_id:
            raise ValueError("lowering suite case_id must be non-empty")
        results = _mapping("lowering results", self.results)
        for request_id, result in results.items():
            if (
                not isinstance(result, TileSightLoweringResult)
                or result.request_id != request_id
            ):
                raise TypeError("lowering result differs from its mapping key")
        object.__setattr__(self, "results", results)


__all__ = [
    "FullNativeArtifact",
    "OfficialRequestGraphArtifact",
    "PeriodicArtifact",
    "PeriodicScheduleSummary",
    "TileSightLoweringResult",
    "TileSightLoweringSuite",
]
