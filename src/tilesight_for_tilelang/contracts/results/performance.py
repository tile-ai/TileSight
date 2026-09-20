"""Canonical performance result contracts."""
from __future__ import annotations

from collections.abc import Mapping

from dataclasses import dataclass, field, fields, is_dataclass

from math import isfinite

from typing import Any, Literal

from .. import content_digest
from .timing import PeriodicEstimate

from ..core import (
    AnalysisProvenance,
    CensusReport,
    CompilationArtifact,
    DeviceInfo,
    Diagnostic,
    EntryArtifact,
    StageResult,
    _freeze_json_mapping,
)

from .common import REPORT_SCHEMA_VERSION, MODEL_REPORT_SCHEMA_VERSION, _identifier, _digest, _unique, _rate, _nonnegative
from .memory import MemoryTrafficReport, CacheAccessReport, CacheModelAssumptions, CacheTraversalProvenance, CacheHierarchyReport, CacheUtilizationFinding, CacheProjectionBlockerReport, SharedMemoryPhaseReport, RequestMemoryAnalysis

@dataclass(frozen=True)
class WorkCalibrationSelection:
    requested: str | None
    profile_id: str | None
    profile_digest: str | None
    target_arch: str | None = None
    gpu_name: str | None = None
    sm_clock_mhz: int | None = None
    clock_lock_state: str | None = None
    model_count: int = 0
    source_count: int = 0

    def __post_init__(self) -> None:
        for name in ("model_count", "source_count"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True)
class EvidenceReference:
    kind: str
    evidence_id: str
    digest: str
    locality: Literal["local", "external"]

    def __post_init__(self) -> None:
        _identifier("evidence kind", self.kind)
        _identifier("evidence ID", self.evidence_id)
        _digest("evidence digest", self.digest)
        if self.locality not in {"local", "external"}:
            raise ValueError("evidence locality must be local or external")


@dataclass(frozen=True)
class EvidenceRecord:
    kind: str
    evidence_id: str
    digest: str
    locality: Literal["local", "external"]

    def __post_init__(self) -> None:
        EvidenceReference(self.kind, self.evidence_id, self.digest, self.locality)


@dataclass(frozen=True)
class PhaseResourceServiceReport:
    resource: str
    service_time_s: float
    offset_s: float = 0.0
    source: Literal["modeled"] = "modeled"

    def __post_init__(self) -> None:
        _identifier("resource", self.resource)
        object.__setattr__(
            self, "service_time_s", _nonnegative("service_time_s", self.service_time_s)
        )
        if self.service_time_s == 0.0:
            raise ValueError("resource service time must be positive")
        object.__setattr__(self, "offset_s", _nonnegative("offset_s", self.offset_s))
        if self.source != "modeled":
            raise ValueError("model report resource source must be modeled")


@dataclass(frozen=True)
class ModelCostContextReport:
    context_digest: str
    wave_kind: str
    physical_sm_count: int
    logical_slot_count: int
    active_physical_sms: int
    active_logical_slots: int
    resident_work_units_per_slot: int
    work_units: int
    topology: tuple[tuple[str, Any], ...]
    estimate_scope: str

    @classmethod
    def create(
        cls,
        *,
        wave_kind: str,
        physical_sm_count: int,
        logical_slot_count: int,
        active_physical_sms: int,
        active_logical_slots: int,
        resident_work_units_per_slot: int,
        work_units: int,
        topology: tuple[tuple[str, Any], ...],
        estimate_scope: str,
    ) -> ModelCostContextReport:
        payload = {
            "wave_kind": wave_kind,
            "physical_sm_count": physical_sm_count,
            "logical_slot_count": logical_slot_count,
            "active_physical_sms": active_physical_sms,
            "active_logical_slots": active_logical_slots,
            "resident_work_units_per_slot": resident_work_units_per_slot,
            "work_units": work_units,
            "topology": tuple(topology),
            "estimate_scope": estimate_scope,
        }
        return cls(context_digest=content_digest(payload), **payload)

    def __post_init__(self) -> None:
        _digest("context digest", self.context_digest)
        _identifier("wave kind", self.wave_kind)
        _identifier("estimate scope", self.estimate_scope)
        for name in (
            "physical_sm_count",
            "logical_slot_count",
            "active_physical_sms",
            "active_logical_slots",
            "resident_work_units_per_slot",
            "work_units",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.active_physical_sms > self.physical_sm_count:
            raise ValueError("active physical SMs exceed physical SMs")
        if self.active_logical_slots > self.logical_slot_count:
            raise ValueError("active logical slots exceed logical slots")
        topology = tuple((str(name), value) for name, value in self.topology)
        names = tuple(name for name, _value in topology)
        if any(not name for name in names) or len(names) != len(set(names)):
            raise ValueError("cost context topology fields must be unique")
        object.__setattr__(self, "topology", topology)
        payload = {
            "wave_kind": self.wave_kind,
            "physical_sm_count": self.physical_sm_count,
            "logical_slot_count": self.logical_slot_count,
            "active_physical_sms": self.active_physical_sms,
            "active_logical_slots": self.active_logical_slots,
            "resident_work_units_per_slot": self.resident_work_units_per_slot,
            "work_units": self.work_units,
            "topology": topology,
            "estimate_scope": self.estimate_scope,
        }
        if content_digest(payload) != self.context_digest:
            raise ValueError("cost context digest differs from its canonical payload")


@dataclass(frozen=True)
class PhaseTimingReport:
    phase_id: str
    context_digest: str
    modeled_latency_s: float
    resources: tuple[PhaseResourceServiceReport, ...]
    calibration_refs: tuple[EvidenceReference, ...] = ()
    memory_evidence_refs: tuple[EvidenceReference, ...] = ()

    def __post_init__(self) -> None:
        _identifier("timing phase ID", self.phase_id)
        _digest("timing context digest", self.context_digest)
        object.__setattr__(
            self,
            "modeled_latency_s",
            _nonnegative("modeled_latency_s", self.modeled_latency_s),
        )
        object.__setattr__(self, "resources", tuple(self.resources))
        if not self.resources or any(
            type(item) is not PhaseResourceServiceReport for item in self.resources
        ):
            raise ValueError("phase timing requires resource service reports")
        if (
            max(item.offset_s + item.service_time_s for item in self.resources)
            > self.modeled_latency_s + 1.0e-18
        ):
            raise ValueError("resource interval exceeds modeled phase latency")
        for name in ("calibration_refs", "memory_evidence_refs"):
            values = tuple(getattr(self, name))
            if any(type(item) is not EvidenceReference for item in values):
                raise TypeError(f"{name} must contain EvidenceReference")
            keys = tuple((item.kind, item.evidence_id) for item in values)
            if len(keys) != len(set(keys)):
                raise ValueError(f"{name} contains duplicate references")
            object.__setattr__(self, name, values)


@dataclass(frozen=True)
class PhasePerformanceReport:
    phase_id: str
    region_id: str
    actor_id: str | None
    placement: Literal["pre_loop", "inner", "post_loop", "finite", "unknown"]
    semantic_operation_ids: tuple[str, ...]
    semantic_operation_kinds: tuple[str, ...]
    work_kinds: tuple[str, ...]
    timings: tuple[PhaseTimingReport, ...]
    cost_status: Literal["complete", "partial", "failed"]
    assumptions: tuple[str, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        _identifier("phase ID", self.phase_id)
        _identifier("phase region ID", self.region_id)
        if self.actor_id is not None:
            _identifier("phase actor ID", self.actor_id)
        if self.placement not in {
            "pre_loop",
            "inner",
            "post_loop",
            "finite",
            "unknown",
        }:
            raise ValueError("phase placement is invalid")
        for name in (
            "semantic_operation_ids",
            "semantic_operation_kinds",
            "work_kinds",
            "assumptions",
        ):
            values = tuple(getattr(self, name))
            _unique(name, values)
            object.__setattr__(self, name, values)
        timings = tuple(self.timings)
        if any(type(item) is not PhaseTimingReport for item in timings):
            raise TypeError("phase timings must contain PhaseTimingReport")
        if any(item.phase_id != self.phase_id for item in timings):
            raise ValueError("phase timing identity differs from its phase")
        context_ids = tuple(item.context_digest for item in timings)
        if len(context_ids) != len(set(context_ids)):
            raise ValueError("phase repeats a timing context")
        object.__setattr__(self, "timings", timings)
        if self.cost_status not in {"complete", "partial", "failed"}:
            raise ValueError("phase cost status is invalid")
        if (self.cost_status == "complete") != bool(timings):
            raise ValueError("complete phase cost and timings disagree")
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))
        if any(type(item) is not Diagnostic for item in self.diagnostics):
            raise TypeError("phase diagnostics must contain Diagnostic")


@dataclass(frozen=True)
class PhaseDependencyReport:
    dependency_id: str
    source_phase_id: str
    source_event: Literal["start", "done"]
    target_phase_id: str
    target_event: Literal["start", "done"]
    kind: str
    iteration_distance: int
    evidence_refs: tuple[EvidenceReference, ...]

    def __post_init__(self) -> None:
        for name in ("dependency_id", "source_phase_id", "target_phase_id", "kind"):
            _identifier(name, getattr(self, name))
        if self.source_event not in {"start", "done"} or self.target_event not in {
            "start",
            "done",
        }:
            raise ValueError("dependency event must be start or done")
        if type(self.iteration_distance) is not int or self.iteration_distance < 0:
            raise ValueError("dependency iteration distance must be non-negative")
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))
        if not self.evidence_refs or any(
            type(item) is not EvidenceReference for item in self.evidence_refs
        ):
            raise ValueError("dependency requires evidence references")


@dataclass(frozen=True)
class PhaseWorkBindingReport:
    phase_id: str
    work_kind: str
    work_schema: str
    work_digest: str
    workload: dict[str, Any]

    def __post_init__(self) -> None:
        _identifier("work phase ID", self.phase_id)
        _identifier("work kind", self.work_kind)
        _identifier("work schema", self.work_schema)
        _digest("work digest", self.work_digest)
        workload = _freeze_json_mapping("phase workload", self.workload)
        expected_fields = {
            "schema_version",
            "kind",
            "flops",
            "bytes",
            "attrs",
            "source_operation_ids",
        }
        if set(workload) != expected_fields:
            raise ValueError("phase workload fields differ from the canonical schema")
        if workload["schema_version"] != self.work_schema:
            raise ValueError("phase workload schema differs from its binding")
        if workload["kind"] != self.work_kind:
            raise ValueError("phase workload kind differs from its binding")
        for name in ("flops", "bytes"):
            value = workload[name]
            if type(value) not in {int, float} or not isfinite(value) or value < 0:
                raise ValueError(f"phase workload {name} must be finite and non-negative")
        if not isinstance(workload["attrs"], Mapping):
            raise TypeError("phase workload attrs must be an object")
        if type(workload["source_operation_ids"]) is not tuple:
            raise TypeError("phase workload source operation IDs must be an array")
        operation_ids = tuple(workload["source_operation_ids"])
        _unique("phase workload source operation IDs", operation_ids, nonempty=True)
        if content_digest(workload) != self.work_digest:
            raise ValueError("work digest differs from its canonical workload")
        object.__setattr__(self, "workload", workload)


@dataclass(frozen=True)
class RegionMembershipReport:
    region_id: str
    kind: str
    phase_ids: tuple[str, ...]
    parent_region_id: str | None = None
    periodic_region_id: str | None = None

    def __post_init__(self) -> None:
        _identifier("region ID", self.region_id)
        _identifier("region kind", self.kind)
        _unique("region phase IDs", tuple(self.phase_ids))
        object.__setattr__(self, "phase_ids", tuple(self.phase_ids))
        if self.parent_region_id is not None:
            _identifier("parent region ID", self.parent_region_id)
        if self.periodic_region_id is not None:
            _identifier("periodic region ID", self.periodic_region_id)


@dataclass(frozen=True)
class CarryReport:
    carry_id: str
    state_id: str
    source_phase_id: str
    target_phase_id: str
    iteration_distance: int
    evidence_refs: tuple[EvidenceReference, ...]

    def __post_init__(self) -> None:
        for name in ("carry_id", "state_id", "source_phase_id", "target_phase_id"):
            _identifier(name, getattr(self, name))
        if type(self.iteration_distance) is not int or self.iteration_distance <= 0:
            raise ValueError("carry iteration distance must be positive")
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))
        if not self.evidence_refs:
            raise ValueError("carry requires evidence")


@dataclass(frozen=True)
class PipelineBufferReport:
    pipeline_id: str
    buffer_fact_id: str
    capacity: int
    acquire_phase_id: str
    release_phase_id: str | None
    evidence_refs: tuple[EvidenceReference, ...]

    def __post_init__(self) -> None:
        _identifier("pipeline ID", self.pipeline_id)
        _identifier("pipeline buffer fact ID", self.buffer_fact_id)
        _identifier("pipeline acquire phase ID", self.acquire_phase_id)
        if self.release_phase_id is not None:
            _identifier("pipeline release phase ID", self.release_phase_id)
        if type(self.capacity) is not int or self.capacity <= 0:
            raise ValueError("pipeline capacity must be positive")
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))
        if not self.evidence_refs:
            raise ValueError("pipeline buffer requires evidence")


@dataclass(frozen=True)
class ResourceOrderReport:
    resource: str
    phase_ids: tuple[str, ...]
    policy: str
    evidence_refs: tuple[EvidenceReference, ...] = ()

    def __post_init__(self) -> None:
        _identifier("resource order resource", self.resource)
        _identifier("resource order policy", self.policy)
        values = tuple(self.phase_ids)
        _unique("resource order phase IDs", values, nonempty=True)
        object.__setattr__(self, "phase_ids", values)
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))


@dataclass(frozen=True)
class OfficialRequestGraphSummary:
    request_id: str
    selected_phase_ids: tuple[str, ...]
    phase_operation_bindings: tuple[tuple[str, tuple[str, ...]], ...]
    operation_kind_bindings: tuple[tuple[str, str], ...]
    phase_work_bindings: tuple[PhaseWorkBindingReport, ...]
    actor_ownership: tuple[tuple[str, str], ...]
    actor_sequences: tuple[tuple[str, tuple[str, ...]], ...]
    region_memberships: tuple[RegionMembershipReport, ...]
    dependencies: tuple[PhaseDependencyReport, ...]
    carries: tuple[CarryReport, ...]
    pipeline_buffers: tuple[PipelineBufferReport, ...]
    resource_orders: tuple[ResourceOrderReport, ...]
    static_structure_digest: str
    producer_request_digest: str
    result_artifact_digest: str | None = None

    def __post_init__(self) -> None:
        _identifier("request graph request ID", self.request_id)
        selected = tuple(self.selected_phase_ids)
        _unique("selected phase IDs", selected, nonempty=True)
        object.__setattr__(self, "selected_phase_ids", selected)
        for name, expected in (
            ("phase_work_bindings", PhaseWorkBindingReport),
            ("region_memberships", RegionMembershipReport),
            ("dependencies", PhaseDependencyReport),
            ("carries", CarryReport),
            ("pipeline_buffers", PipelineBufferReport),
            ("resource_orders", ResourceOrderReport),
        ):
            values = tuple(getattr(self, name))
            if any(type(item) is not expected for item in values):
                raise TypeError(f"{name} contains invalid records")
            object.__setattr__(self, name, values)
        operation_bindings = tuple(
            (phase_id, tuple(operation_ids))
            for phase_id, operation_ids in self.phase_operation_bindings
        )
        operation_phases = tuple(item[0] for item in operation_bindings)
        if set(operation_phases) != set(selected) or len(operation_phases) != len(
            set(operation_phases)
        ):
            raise ValueError("phase operation bindings must cover selected phases")
        for phase_id, operation_ids in operation_bindings:
            _identifier("operation binding phase ID", phase_id)
            _unique("semantic operation IDs", operation_ids)
        object.__setattr__(self, "phase_operation_bindings", operation_bindings)
        kind_bindings = tuple(
            (str(operation_id), str(kind))
            for operation_id, kind in self.operation_kind_bindings
        )
        bound_operation_ids = tuple(item[0] for item in kind_bindings)
        expected_operation_ids = {
            operation_id
            for _phase_id, operation_ids in operation_bindings
            for operation_id in operation_ids
        }
        if (
            set(bound_operation_ids) != expected_operation_ids
            or len(bound_operation_ids) != len(set(bound_operation_ids))
        ):
            raise ValueError("operation kind bindings must cover graph operations")
        for operation_id, kind in kind_bindings:
            _identifier("semantic operation ID", operation_id)
            _identifier("semantic operation kind", kind)
        object.__setattr__(self, "operation_kind_bindings", kind_bindings)
        work_phases = tuple(item.phase_id for item in self.phase_work_bindings)
        if set(work_phases) != set(selected) or len(work_phases) != len(
            set(work_phases)
        ):
            raise ValueError("phase work bindings must cover selected phases")
        ownership = tuple(
            (str(phase), str(actor)) for phase, actor in self.actor_ownership
        )
        if {phase for phase, _actor in ownership} != set(selected):
            raise ValueError("actor ownership must cover selected phases")
        if len(ownership) != len({phase for phase, _actor in ownership}):
            raise ValueError("actor ownership repeats a phase")
        object.__setattr__(self, "actor_ownership", ownership)
        sequences = tuple(
            (str(actor), tuple(phases)) for actor, phases in self.actor_sequences
        )
        if len(sequences) != len({actor for actor, _phases in sequences}):
            raise ValueError("actor sequences repeat an actor")
        sequenced_phases = tuple(
            phase for _actor, phases in sequences for phase in phases
        )
        if set(sequenced_phases) != set(selected) or len(sequenced_phases) != len(
            set(sequenced_phases)
        ):
            raise ValueError("actor sequences must cover selected phases")
        ownership_by_phase = dict(ownership)
        if any(
            ownership_by_phase[phase] != actor
            for actor, phases in sequences
            for phase in phases
        ):
            raise ValueError("actor sequence differs from phase ownership")
        object.__setattr__(self, "actor_sequences", sequences)
        known = set(selected)
        region_ids = tuple(item.region_id for item in self.region_memberships)
        if len(region_ids) != len(set(region_ids)):
            raise ValueError("region memberships repeat a region")
        if any(set(item.phase_ids) - known for item in self.region_memberships):
            raise ValueError("region membership references an unselected phase")
        if {phase for item in self.region_memberships for phase in item.phase_ids} != known:
            raise ValueError("region memberships must cover selected phases")
        for dependency in self.dependencies:
            if {dependency.source_phase_id, dependency.target_phase_id} - known:
                raise ValueError("dependency references an unselected phase")
        for carry in self.carries:
            if {carry.source_phase_id, carry.target_phase_id} - known:
                raise ValueError("carry references an unselected phase")
        for pipeline in self.pipeline_buffers:
            endpoints = {pipeline.acquire_phase_id}
            if pipeline.release_phase_id is not None:
                endpoints.add(pipeline.release_phase_id)
            if endpoints - known:
                raise ValueError("pipeline buffer references an unselected phase")
        for order in self.resource_orders:
            if set(order.phase_ids) - known:
                raise ValueError("resource order references an unselected phase")
        _digest("static structure digest", self.static_structure_digest)
        _digest("producer request digest", self.producer_request_digest)
        if self.result_artifact_digest is not None:
            _digest("result artifact digest", self.result_artifact_digest)


@dataclass(frozen=True)
class PeriodicRegionReport:
    region_id: str
    selected_ii_s: float
    best_ii_s: float
    worst_ii_s: float
    resource_ii_s: float
    recurrence_ii_s: float
    credit_ii_s: float
    search_complete: bool
    endpoint_scope: Literal["model_exhaustive", "searched"]
    orderings_explored: int | None
    phase_starts: tuple[tuple[str, float], ...]
    resource_orders: tuple[tuple[str, tuple[str, ...]], ...]
    evidence_refs: tuple[EvidenceReference, ...]

    def __post_init__(self) -> None:
        PeriodicEstimate(
            self.region_id,
            self.selected_ii_s,
            self.best_ii_s,
            self.worst_ii_s,
            self.resource_ii_s,
            self.recurrence_ii_s,
            self.credit_ii_s,
            self.search_complete,
            self.endpoint_scope,
            self.phase_starts,
            self.resource_orders,
            self.orderings_explored,
        )
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))
        if not self.evidence_refs or any(
            type(item) is not EvidenceReference for item in self.evidence_refs
        ):
            raise ValueError("periodic region requires TileSight result evidence")
        if any(
            item.kind != "tilesight.periodic_result" or item.locality != "local"
            for item in self.evidence_refs
        ):
            raise ValueError("periodic region evidence must be a local TileSight result")


@dataclass(frozen=True)
class WholeKernelModelReport:
    kernel_body_s: float
    launch_s: float
    host_dispatch_s: float
    total_s: float
    per_work_unit_s: float
    resident_group_s: float
    sm_count: int
    work_units: int
    physical_programs: int
    active_work_units: int
    active_physical_ctas: int
    resident_ctas_per_sm: int
    effective_resident_ctas_per_sm: int
    wave_capacity: int
    waves: int
    full_waves: int
    tail_work_units: int
    tail_factor: float
    tail_wave_s: float
    evidence_refs: tuple[EvidenceReference, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "kernel_body_s",
            "launch_s",
            "host_dispatch_s",
            "total_s",
            "per_work_unit_s",
            "resident_group_s",
            "tail_factor",
            "tail_wave_s",
        ):
            object.__setattr__(self, name, _nonnegative(name, getattr(self, name)))
        expected = self.kernel_body_s + self.launch_s + self.host_dispatch_s
        if abs(expected - self.total_s) > 1.0e-15 + 1.0e-10 * max(
            expected, self.total_s
        ):
            raise ValueError("whole-kernel total differs from body + launch + dispatch")
        for name in (
            "sm_count",
            "work_units",
            "physical_programs",
            "active_work_units",
            "active_physical_ctas",
            "resident_ctas_per_sm",
            "effective_resident_ctas_per_sm",
            "wave_capacity",
            "waves",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("full_waves", "tail_work_units"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.effective_resident_ctas_per_sm > self.resident_ctas_per_sm:
            raise ValueError("effective residency exceeds physical residency")
        if self.tail_work_units >= self.wave_capacity:
            raise ValueError("tail work must be smaller than wave capacity")
        if abs(self.tail_factor - self.tail_work_units / self.wave_capacity) > 1.0e-12:
            raise ValueError("tail factor differs from tail work / wave capacity")
        if self.waves != self.full_waves + (1 if self.tail_work_units else 0):
            raise ValueError("wave count differs from full waves and tail")
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))


@dataclass(frozen=True)
class PolicyThreshold:
    name: str
    value: float
    unit: Literal["s", "bytes", "ratio", "count"]

    def __post_init__(self) -> None:
        _identifier("threshold name", self.name)
        object.__setattr__(self, "value", _nonnegative("threshold value", self.value))
        if self.unit not in {"s", "bytes", "ratio", "count"}:
            raise ValueError("threshold unit is invalid")


@dataclass(frozen=True)
class DiagnosisPolicySnapshot:
    policy_id: str
    policy_version: str
    thresholds: tuple[PolicyThreshold, ...]
    resource_taxonomy_version: str
    digest: str

    @classmethod
    def create(
        cls,
        *,
        policy_id: str,
        policy_version: str,
        thresholds: tuple[PolicyThreshold, ...],
        resource_taxonomy_version: str,
    ) -> DiagnosisPolicySnapshot:
        payload = {
            "policy_id": policy_id,
            "policy_version": policy_version,
            "thresholds": tuple(
                {"name": item.name, "value": item.value, "unit": item.unit}
                for item in thresholds
            ),
            "resource_taxonomy_version": resource_taxonomy_version,
        }
        return cls(
            policy_id,
            policy_version,
            tuple(thresholds),
            resource_taxonomy_version,
            content_digest(payload),
        )

    def __post_init__(self) -> None:
        _identifier("policy ID", self.policy_id)
        _identifier("policy version", self.policy_version)
        _identifier("resource taxonomy version", self.resource_taxonomy_version)
        _digest("policy digest", self.digest)
        object.__setattr__(self, "thresholds", tuple(self.thresholds))
        names = tuple(item.name for item in self.thresholds)
        if any(type(item) is not PolicyThreshold for item in self.thresholds) or len(
            names
        ) != len(set(names)):
            raise ValueError("policy thresholds must be unique PolicyThreshold records")
        payload = {
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "thresholds": tuple(
                {"name": item.name, "value": item.value, "unit": item.unit}
                for item in self.thresholds
            ),
            "resource_taxonomy_version": self.resource_taxonomy_version,
        }
        if content_digest(payload) != self.digest:
            raise ValueError("policy digest differs from its canonical payload")


@dataclass(frozen=True)
class NamedMetric:
    name: str
    value: float
    unit: Literal["s", "bytes", "ratio", "count"]
    source: Literal["modeled"] = "modeled"

    def __post_init__(self) -> None:
        _identifier("metric name", self.name)
        object.__setattr__(self, "value", _nonnegative("metric value", self.value))
        if self.unit not in {"s", "bytes", "ratio", "count"}:
            raise ValueError("metric unit is invalid")
        if self.source != "modeled":
            raise ValueError("model report metric source must be modeled")


@dataclass(frozen=True)
class PerformanceDiagnosis:
    diagnosis_id: str
    request_id: str
    kind: Literal[
        "pipeline_bottleneck",
        "transfer_anomaly",
        "cache_utilization",
        "compute_io_overlap",
        "load_imbalance",
        "model_deviation",
    ]
    status: Literal["detected", "not_detected", "inconclusive", "not_evaluated"]
    severity: Literal["info", "warning", "critical"]
    scope_kind: Literal["phase", "periodic_region", "cta", "sm_wave", "kernel"]
    scope_id: str
    summary: str
    modeled_values: tuple[NamedMetric, ...] = ()
    observed_values: tuple[NamedMetric, ...] = ()
    derived_values: tuple[NamedMetric, ...] = ()
    evidence_refs: tuple[EvidenceReference, ...] = ()
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("diagnosis_id", "request_id", "scope_id", "summary"):
            _identifier(name, getattr(self, name))
        if self.kind not in {
            "pipeline_bottleneck",
            "transfer_anomaly",
            "cache_utilization",
            "compute_io_overlap",
            "load_imbalance",
            "model_deviation",
        }:
            raise ValueError("diagnosis kind is invalid")
        if self.status not in {
            "detected",
            "not_detected",
            "inconclusive",
            "not_evaluated",
        }:
            raise ValueError("diagnosis status is invalid")
        if self.severity not in {"info", "warning", "critical"}:
            raise ValueError("diagnosis severity is invalid")
        if self.scope_kind not in {
            "phase",
            "periodic_region",
            "cta",
            "sm_wave",
            "kernel",
        }:
            raise ValueError("diagnosis scope is invalid")
        for name in ("modeled_values", "observed_values", "derived_values"):
            values = tuple(getattr(self, name))
            if any(type(item) is not NamedMetric for item in values):
                raise TypeError(f"{name} must contain NamedMetric")
            metric_names = tuple(item.name for item in values)
            if len(metric_names) != len(set(metric_names)):
                raise ValueError(f"{name} repeats a metric")
            object.__setattr__(self, name, values)
        if self.observed_values:
            raise ValueError("model-mode diagnosis cannot contain observed values")
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))
        if any(type(item) is not EvidenceReference for item in self.evidence_refs):
            raise TypeError("diagnosis evidence must contain EvidenceReference")
        for name in ("assumptions", "limitations"):
            values = tuple(getattr(self, name))
            _unique(name, values)
            object.__setattr__(self, name, values)


@dataclass(frozen=True)
class TileOperationAccessReport:
    """One semantic memory access owned by a reported tile operation."""

    access_id: str
    buffer_id: str
    access_kind: str
    requested_transport: str | None
    region_shape: tuple[int | str, ...]
    predicate_expr_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("access_id", "buffer_id", "access_kind"):
            _identifier(name, getattr(self, name))
        if self.requested_transport is not None:
            _identifier("requested transport", self.requested_transport)
        if self.predicate_expr_id is not None:
            _identifier("access predicate expression ID", self.predicate_expr_id)
        shape = tuple(self.region_shape)
        if any(
            type(item) not in {int, str}
            or (type(item) is int and item < 0)
            or (type(item) is str and not item)
            for item in shape
        ):
            raise ValueError("operation access shape contains an invalid extent")
        object.__setattr__(self, "region_shape", shape)


@dataclass(frozen=True)
class TileOperationBufferReport:
    """Buffer metadata relevant to one reported tile operation."""

    buffer_id: str
    stable_id: str
    name: str
    shape: tuple[int | str, ...]
    dtype: str
    scope: str
    role: str
    access_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("buffer_id", "stable_id", "name", "dtype", "scope", "role"):
            _identifier(name, getattr(self, name))
        shape = tuple(self.shape)
        if any(
            type(item) not in {int, str}
            or (type(item) is int and item < 0)
            or (type(item) is str and not item)
            for item in shape
        ):
            raise ValueError("operation buffer shape contains an invalid extent")
        object.__setattr__(self, "shape", shape)
        accesses = tuple(self.access_ids)
        _unique("operation buffer access IDs", accesses, nonempty=True)
        object.__setattr__(self, "access_ids", accesses)


@dataclass(frozen=True)
class TileOperationReport:
    """Auditable tile metadata and its exact phase bindings.

    Timing remains attached to phases.  ``cost_attribution`` states whether a
    bound phase timing belongs to this operation alone or to a composite/set.
    """

    operation_id: str
    stable_id: str
    kind: str
    region_id: str
    domain_id: str | None
    source_kind: str
    source_extractor_id: str
    source_checkpoint: str | None
    source_confidence: str
    source_ref: str | None
    source_extractor_version: str | None
    primitive_identity: str | None
    call_identity: str | None
    side_effect_status: str
    occurrence_ids: tuple[str, ...]
    control_ids: tuple[str, ...]
    accesses: tuple[TileOperationAccessReport, ...]
    buffers: tuple[TileOperationBufferReport, ...]
    logical_shape: tuple[int | str, ...]
    layout_kinds: tuple[str, ...]
    tile_shapes: tuple[tuple[int | str, ...], ...]
    phase_ids: tuple[str, ...]
    phase_relation: Literal[
        "one_to_one", "composite_phase", "split_operation", "composite_split"
    ]
    work_kinds: tuple[str, ...]
    resource_kinds: tuple[str, ...]
    cost_attribution: Literal[
        "exact_phase_binding",
        "composite_phase_only",
        "split_phase_set",
        "composite_split",
    ]

    def __post_init__(self) -> None:
        for name in (
            "operation_id",
            "stable_id",
            "kind",
            "region_id",
            "source_kind",
            "source_extractor_id",
            "source_confidence",
            "side_effect_status",
        ):
            _identifier(name, getattr(self, name))
        for name in (
            "domain_id",
            "source_checkpoint",
            "source_ref",
            "source_extractor_version",
            "primitive_identity",
            "call_identity",
        ):
            value = getattr(self, name)
            if value is not None:
                _identifier(name, value)
        for name in (
            "occurrence_ids",
            "control_ids",
            "layout_kinds",
            "work_kinds",
            "resource_kinds",
        ):
            values = tuple(getattr(self, name))
            _unique(name, values)
            object.__setattr__(self, name, values)
        phases = tuple(self.phase_ids)
        _unique("operation phase IDs", phases, nonempty=True)
        object.__setattr__(self, "phase_ids", phases)
        accesses = tuple(self.accesses)
        buffers = tuple(self.buffers)
        if any(type(item) is not TileOperationAccessReport for item in accesses):
            raise TypeError("operation accesses contain an invalid record")
        if any(type(item) is not TileOperationBufferReport for item in buffers):
            raise TypeError("operation buffers contain an invalid record")
        _unique("operation access IDs", tuple(item.access_id for item in accesses))
        _unique("operation buffer IDs", tuple(item.buffer_id for item in buffers))
        known_accesses = {item.access_id for item in accesses}
        if any(set(item.access_ids) - known_accesses for item in buffers):
            raise ValueError("operation buffer references a foreign access")
        object.__setattr__(self, "accesses", accesses)
        object.__setattr__(self, "buffers", buffers)
        logical_shape = tuple(self.logical_shape)
        tile_shapes = tuple(tuple(item) for item in self.tile_shapes)
        if any(
            type(extent) not in {int, str}
            or (type(extent) is int and extent < 0)
            or (type(extent) is str and not extent)
            for shape in (logical_shape, *tile_shapes)
            for extent in shape
        ):
            raise ValueError("operation domain/layout contains an invalid extent")
        if len(tile_shapes) != len(self.layout_kinds):
            raise ValueError("operation layout kinds and tile shapes differ")
        object.__setattr__(self, "logical_shape", logical_shape)
        object.__setattr__(self, "tile_shapes", tile_shapes)
        relation_to_attribution = {
            "one_to_one": "exact_phase_binding",
            "composite_phase": "composite_phase_only",
            "split_operation": "split_phase_set",
            "composite_split": "composite_split",
        }
        if relation_to_attribution.get(self.phase_relation) != self.cost_attribution:
            raise ValueError("operation phase relation and cost attribution disagree")


@dataclass(frozen=True)
class ModelRequestReport:
    request_id: str
    request_scope: Literal["periodic_dag", "full_native"]
    executable_scope: Literal["none", "periodic", "full_native"]
    numeric_scope: str | None
    status: Literal["complete", "partial", "failed"]
    error_code: str | None
    official_graph: OfficialRequestGraphSummary | None
    cost_contexts: tuple[ModelCostContextReport, ...]
    tile_operations: tuple[TileOperationReport, ...]
    phases: tuple[PhasePerformanceReport, ...]
    periodic_regions: tuple[PeriodicRegionReport, ...]
    whole_kernel: WholeKernelModelReport | None
    memory: RequestMemoryAnalysis
    diagnosis_ids: tuple[str, ...]
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        _identifier("model request ID", self.request_id)
        if self.request_scope not in {"periodic_dag", "full_native"}:
            raise ValueError("model request scope is invalid")
        if self.executable_scope not in {"none", "periodic", "full_native"}:
            raise ValueError("model executable scope is invalid")
        if self.numeric_scope is not None:
            _identifier("numeric scope", self.numeric_scope)
        if self.status not in {"complete", "partial", "failed"}:
            raise ValueError("model request status is invalid")
        if (
            self.official_graph is not None
            and self.official_graph.request_id != self.request_id
        ):
            raise ValueError("official graph request identity differs")
        for name, expected in (
            ("cost_contexts", ModelCostContextReport),
            ("tile_operations", TileOperationReport),
            ("phases", PhasePerformanceReport),
            ("periodic_regions", PeriodicRegionReport),
        ):
            values = tuple(getattr(self, name))
            if any(type(item) is not expected for item in values):
                raise TypeError(f"{name} contains invalid records")
            object.__setattr__(self, name, values)
        phase_ids = tuple(item.phase_id for item in self.phases)
        _unique("request phase IDs", phase_ids)
        context_ids = tuple(item.context_digest for item in self.cost_contexts)
        _unique("request context digests", context_ids)
        for phase in self.phases:
            if {item.context_digest for item in phase.timings} - set(context_ids):
                raise ValueError("phase timing references an unknown context")
        if self.official_graph is not None and set(phase_ids) != set(
            self.official_graph.selected_phase_ids
        ):
            raise ValueError("request phases differ from official graph selection")
        if self.official_graph is None and self.tile_operations:
            raise ValueError("request without an official graph cannot carry tile operations")
        if self.official_graph is not None:
            graph = self.official_graph
            operation_ids = dict(graph.phase_operation_bindings)
            operation_kinds = dict(graph.operation_kind_bindings)
            work_kinds = {
                item.phase_id: (item.work_kind,) for item in graph.phase_work_bindings
            }
            work_sources = {
                item.phase_id: tuple(item.workload["source_operation_ids"])
                for item in graph.phase_work_bindings
            }
            ownership = dict(graph.actor_ownership)
            memberships = {
                item.region_id: set(item.phase_ids) for item in graph.region_memberships
            }
            reported_operations = {
                item.operation_id: item for item in self.tile_operations
            }
            expected_operation_set = set(operation_kinds)
            if len(reported_operations) != len(self.tile_operations):
                raise ValueError("tile operation IDs must be unique")
            if set(reported_operations) != expected_operation_set:
                raise ValueError("tile operations must cover official graph operations")
            phases_by_operation: dict[str, list[str]] = {
                operation_id: [] for operation_id in expected_operation_set
            }
            phase_width = {}
            for phase_id, bound_ids in graph.phase_operation_bindings:
                phase_width[phase_id] = len(bound_ids)
                for operation_id in bound_ids:
                    phases_by_operation[operation_id].append(phase_id)
            work_by_phase = {
                item.phase_id: item.work_kind for item in graph.phase_work_bindings
            }
            resource_by_phase = {
                item.phase_id: tuple(
                    dict.fromkeys(
                        service.resource
                        for timing in item.timings
                        for service in timing.resources
                    )
                )
                for item in self.phases
            }
            for operation_id, operation in reported_operations.items():
                expected_phases = tuple(phases_by_operation[operation_id])
                composite = any(phase_width[phase_id] > 1 for phase_id in expected_phases)
                relation = (
                    "composite_split"
                    if len(expected_phases) > 1 and composite
                    else "split_operation"
                    if len(expected_phases) > 1
                    else "composite_phase"
                    if composite
                    else "one_to_one"
                )
                if operation.kind != operation_kinds[operation_id]:
                    raise ValueError("tile operation kind differs from official graph")
                if operation.phase_ids != expected_phases or operation.phase_relation != relation:
                    raise ValueError("tile operation phase binding differs from official graph")
                expected_work = tuple(
                    dict.fromkeys(work_by_phase[phase_id] for phase_id in expected_phases)
                )
                expected_resources = tuple(
                    dict.fromkeys(
                        resource
                        for phase_id in expected_phases
                        for resource in resource_by_phase[phase_id]
                    )
                )
                if operation.work_kinds != expected_work:
                    raise ValueError("tile operation work kinds differ from official graph")
                if operation.resource_kinds != expected_resources:
                    raise ValueError("tile operation resources differ from phase timings")
            for phase in self.phases:
                if phase.semantic_operation_ids != operation_ids[phase.phase_id]:
                    raise ValueError("phase operations differ from official graph")
                expected_kinds = tuple(
                    dict.fromkeys(
                        operation_kinds[operation_id]
                        for operation_id in operation_ids[phase.phase_id]
                    )
                )
                if phase.semantic_operation_kinds != expected_kinds:
                    raise ValueError("phase operation kinds differ from official graph")
                if work_sources[phase.phase_id] != operation_ids[phase.phase_id]:
                    raise ValueError("phase workload sources differ from official graph")
                if phase.work_kinds != work_kinds[phase.phase_id]:
                    raise ValueError("phase work kinds differ from official graph")
                if phase.actor_id != ownership[phase.phase_id]:
                    raise ValueError("phase actor differs from official graph")
                if (
                    phase.region_id not in memberships
                    or phase.phase_id not in memberships[phase.region_id]
                ):
                    raise ValueError("phase region differs from official graph")
        known_phases = set(phase_ids)
        periodic_ids = tuple(item.region_id for item in self.periodic_regions)
        _unique("request periodic region IDs", periodic_ids)
        if self.request_scope == "periodic_dag" and self.whole_kernel is not None:
            raise ValueError("periodic request cannot carry a whole-kernel result")
        if self.request_scope == "full_native" and self.periodic_regions:
            raise ValueError("full-native request cannot carry periodic results")
        if self.executable_scope == "periodic":
            if (
                self.request_scope != "periodic_dag"
                or not self.periodic_regions
                or self.whole_kernel is not None
                or self.numeric_scope is None
            ):
                raise ValueError("periodic request result is inconsistent")
        elif self.executable_scope == "full_native":
            if (
                self.request_scope != "full_native"
                or self.periodic_regions
                or self.whole_kernel is None
                or self.numeric_scope is None
            ):
                raise ValueError("full-native request result is inconsistent")
        elif self.periodic_regions or self.whole_kernel is not None:
            raise ValueError("non-executable request cannot carry numeric results")
        periodic_memberships = (
            {}
            if self.official_graph is None
            else {
                item.region_id: set(item.phase_ids)
                for item in self.official_graph.region_memberships
                if item.periodic_region_id == item.region_id
            }
        )
        for region in self.periodic_regions:
            scheduled = {phase_id for phase_id, _start in region.phase_starts}
            ordered = {
                phase_id
                for _resource, ordered_phases in region.resource_orders
                for phase_id in ordered_phases
            }
            expected = periodic_memberships.get(region.region_id)
            if expected is None or scheduled != expected:
                raise ValueError("periodic result differs from its graph region")
            if scheduled - known_phases or ordered - scheduled:
                raise ValueError("periodic result references an unknown phase")
            if (
                self.official_graph is None
                or self.official_graph.result_artifact_digest is None
                or len(region.evidence_refs) != 1
            ):
                raise ValueError("periodic result lacks one official TileSight witness")
            reference = region.evidence_refs[0]
            if (
                reference.kind != "tilesight.periodic_result"
                or reference.locality != "local"
                or reference.evidence_id != f"{self.request_id}:{region.region_id}"
                or reference.digest != self.official_graph.result_artifact_digest
            ):
                raise ValueError("periodic evidence differs from official TileSight result")
        if (
            type(self.memory) is not RequestMemoryAnalysis
            or self.memory.request_id != self.request_id
        ):
            raise ValueError("model request memory analysis identity differs")
        values = tuple(self.diagnosis_ids)
        _unique("request diagnosis IDs", values)
        object.__setattr__(self, "diagnosis_ids", values)
        for name in ("assumptions", "limitations"):
            values = tuple(getattr(self, name))
            _unique(name, values)
            object.__setattr__(self, name, values)
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))
        if any(type(item) is not Diagnostic for item in self.diagnostics):
            raise TypeError("model request diagnostics must contain Diagnostic")


@dataclass(frozen=True)
class ModelPerformanceReport:
    schema_version: str
    mode: Literal["model"]
    status: Literal["complete", "partial"]
    request_reports: tuple[ModelRequestReport, ...]
    diagnoses: tuple[PerformanceDiagnosis, ...]
    diagnosis_policy: DiagnosisPolicySnapshot
    evidence_inventory: tuple[EvidenceRecord, ...]
    semantic_facts_digest: str
    model_evidence_digest: str
    report_digest: str
    diagnostics: tuple[Diagnostic, ...] = ()

    @classmethod
    def create(
        cls,
        *,
        schema_version: str,
        status: Literal["complete", "partial"],
        request_reports: tuple[ModelRequestReport, ...],
        diagnoses: tuple[PerformanceDiagnosis, ...],
        diagnosis_policy: DiagnosisPolicySnapshot,
        evidence_inventory: tuple[EvidenceRecord, ...],
        semantic_facts_digest: str,
        diagnostics: tuple[Diagnostic, ...] = (),
    ) -> ModelPerformanceReport:
        value = object.__new__(cls)
        for name, item in (
            ("schema_version", schema_version),
            ("mode", "model"),
            ("status", status),
            ("request_reports", tuple(request_reports)),
            ("diagnoses", tuple(diagnoses)),
            ("diagnosis_policy", diagnosis_policy),
            ("evidence_inventory", tuple(evidence_inventory)),
            ("semantic_facts_digest", semantic_facts_digest),
            ("model_evidence_digest", "0" * 64),
            ("report_digest", "0" * 64),
            ("diagnostics", tuple(diagnostics)),
        ):
            object.__setattr__(value, name, item)
        object.__setattr__(
            value, "model_evidence_digest", _compute_model_evidence_digest(value)
        )
        object.__setattr__(value, "report_digest", _compute_model_report_digest(value))
        value.__post_init__()
        return value

    def __post_init__(self) -> None:
        if self.schema_version != MODEL_REPORT_SCHEMA_VERSION:
            raise ValueError("unsupported model performance report schema")
        if self.mode != "model":
            raise ValueError("model performance report mode must be model")
        if self.status not in {"complete", "partial"}:
            raise ValueError("model performance report status is invalid")
        object.__setattr__(self, "request_reports", tuple(self.request_reports))
        object.__setattr__(self, "diagnoses", tuple(self.diagnoses))
        object.__setattr__(self, "evidence_inventory", tuple(self.evidence_inventory))
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))
        if not self.request_reports or any(
            type(item) is not ModelRequestReport for item in self.request_reports
        ):
            raise ValueError("model report requires model request reports")
        if any(type(item) is not PerformanceDiagnosis for item in self.diagnoses):
            raise TypeError("model report diagnoses are invalid")
        if type(self.diagnosis_policy) is not DiagnosisPolicySnapshot:
            raise TypeError("model report diagnosis policy is invalid")
        if any(type(item) is not EvidenceRecord for item in self.evidence_inventory):
            raise TypeError("model report evidence inventory is invalid")
        _digest("semantic facts digest", self.semantic_facts_digest)
        if any(type(item) is not Diagnostic for item in self.diagnostics):
            raise TypeError("model report diagnostics are invalid")
        request_ids = tuple(item.request_id for item in self.request_reports)
        _unique("model report request IDs", request_ids, nonempty=True)
        diagnosis_ids = tuple(item.diagnosis_id for item in self.diagnoses)
        _unique("model report diagnosis IDs", diagnosis_ids)
        diagnoses = {item.diagnosis_id: item for item in self.diagnoses}
        for request in self.request_reports:
            if any(
                diagnosis_id not in diagnoses
                or diagnoses[diagnosis_id].request_id != request.request_id
                for diagnosis_id in request.diagnosis_ids
            ):
                raise ValueError("request references a foreign diagnosis")
        if set(diagnosis_ids) != {
            diagnosis_id
            for request in self.request_reports
            for diagnosis_id in request.diagnosis_ids
        }:
            raise ValueError("model report contains unowned diagnoses")
        inventory_keys = tuple(
            (item.kind, item.evidence_id) for item in self.evidence_inventory
        )
        if len(inventory_keys) != len(set(inventory_keys)):
            raise ValueError("evidence inventory repeats an identity")
        references: list[EvidenceReference] = []
        for request in self.request_reports:
            for phase in request.phases:
                for timing in phase.timings:
                    references.extend(timing.calibration_refs)
                    references.extend(timing.memory_evidence_refs)
            graph = request.official_graph
            if graph is not None:
                for dependency in graph.dependencies:
                    references.extend(dependency.evidence_refs)
                for carry in graph.carries:
                    references.extend(carry.evidence_refs)
                for pipeline in graph.pipeline_buffers:
                    references.extend(pipeline.evidence_refs)
                for order in graph.resource_orders:
                    references.extend(order.evidence_refs)
            for region in request.periodic_regions:
                references.extend(region.evidence_refs)
            if request.whole_kernel is not None:
                references.extend(request.whole_kernel.evidence_refs)
        for diagnosis in self.diagnoses:
            references.extend(diagnosis.evidence_refs)
        inventory = {
            (item.kind, item.evidence_id): (item.digest, item.locality)
            for item in self.evidence_inventory
        }
        referenced: dict[tuple[str, str], tuple[str, str]] = {}
        for item in references:
            key = (item.kind, item.evidence_id)
            value = (item.digest, item.locality)
            if key in referenced and referenced[key] != value:
                raise ValueError("one evidence identity has conflicting references")
            referenced[key] = value
        if referenced != inventory:
            raise ValueError("model report evidence references and inventory differ")
        _digest("model evidence digest", self.model_evidence_digest)
        _digest("model report digest", self.report_digest)
        if _compute_model_evidence_digest(self) != self.model_evidence_digest:
            raise ValueError("model evidence digest differs from its canonical payload")
        if _compute_model_report_digest(self) != self.report_digest:
            raise ValueError("model report digest differs from its canonical payload")


def _contract_payload(value: Any, *, omit: frozenset[str] = frozenset()) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _contract_payload(child, omit=omit)
            for key, child in sorted(value.items())
        }
    if is_dataclass(value):
        return {
            item.name: _contract_payload(getattr(value, item.name), omit=omit)
            for item in fields(value)
            if item.name not in omit
        }
    if type(value) in {tuple, list}:
        return [_contract_payload(item, omit=omit) for item in value]
    if value is None or type(value) in {str, int, float, bool}:
        return value
    raise TypeError(f"unsupported report digest value {type(value).__name__}")


def _model_evidence_request_payload(request: ModelRequestReport) -> dict[str, Any]:
    payload = _contract_payload(request)
    del payload["diagnosis_ids"]
    memory = payload.get("memory")
    if isinstance(memory, dict):
        memory.pop("cache_findings", None)
    return payload


def _compute_model_evidence_digest(report: ModelPerformanceReport) -> str:
    return content_digest(
        {
            "schema_version": report.schema_version,
            "mode": report.mode,
            "request_reports": tuple(
                _model_evidence_request_payload(item) for item in report.request_reports
            ),
            "evidence_inventory": _contract_payload(report.evidence_inventory),
            "semantic_facts_digest": report.semantic_facts_digest,
        }
    )


def _compute_model_report_digest(report: ModelPerformanceReport) -> str:
    return content_digest(_contract_payload(report, omit=frozenset({"report_digest"})))

