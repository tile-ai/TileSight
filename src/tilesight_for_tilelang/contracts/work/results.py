"""Canonical results contracts for semantic work and model input."""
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
from .topology import TopologySummary, SemanticAnalysisReport, ActorAssignment, CostBindingDescriptor, ResourceOrderBinding, PipelineReleaseRequirement, PipelineReleaseBinding, MultiplicityMirror, MultiplicityLedgerEntry, MultiplicityLedger, LaunchModelBinding, LaunchTopologyBinding, SmallTileLatencyBinding, SearchConfigBinding, ResidentFixedOrderBinding, ResidentScheduleBinding, NativeExecutionBinding
from .requests import _CALIBRATION_TARGETS, _calibration_value_valid, CalibrationSlot, CalibrationBinding, LoweringRequestTemplate, LoweringRequest, CalibrationRequirement, NonExecutableIRSummary, StructuralProbeReceipt, _closure_digest, StaticClosureReceipt, TileSightReadinessReport, TileSightReadinessSuite, ReadinessFacts
from .readiness import _blocker, _readiness_closure_issues, _static_closure_receipt, validate_tilesight_readiness

_STATUS_ORDER = {
    "semantic": ("complete", "partial", "failed"),
    "work": ("complete", "partial", "symbolic", "opaque", "unsupported", "failed"),
    "topology": ("complete", "partial", "unsupported", "failed"),
    "launch": (
        "complete",
        "projected_periodic_container",
        "partial",
        "unsupported",
        "failed",
    ),
    "cost": ("not_requested", "complete", "partial", "unsupported", "failed"),
    "execution": ("not_requested", "complete", "partial", "unsupported", "failed"),
}


if {key: set(value) for key, value in _STATUS_ORDER.items()} != {
    key: set(value) for key, value in RESULT_AXES.items()
}:  # pragma: no cover - Stage-0 contract drift guard
    raise RuntimeError("lowering status precedence drifted from the Stage-0 axes")


_STATUS_PRIORITY = {
    axis: {status: index for index, status in enumerate(values)}
    for axis, values in _STATUS_ORDER.items()
}


def join_status(axis: str, values: Iterable[str]) -> str:
    values = tuple(values)
    if not values:
        raise ValueError("status join requires at least one value")
    if axis not in _STATUS_PRIORITY:
        raise ValueError(f"unknown status axis: {axis!r}")
    priority = _STATUS_PRIORITY[axis]
    unknown = sorted(set(values) - set(priority))
    if unknown:
        raise ValueError(f"unknown {axis} statuses: {unknown}")
    return max(values, key=priority.__getitem__)


@dataclass(frozen=True)
class ResultObservations:
    request_scope: LoweringScope
    semantic_statuses: tuple[SemanticStatus, ...]
    work_statuses: tuple[WorkStatus, ...]
    topology_statuses: tuple[TopologyStatus, ...]
    launch_statuses: tuple[LaunchStatus, ...]
    cost_statuses: tuple[CostStatus, ...]
    execution_statuses: tuple[ExecutionStatus, ...]
    failure_error_code: str | None = None

    def __post_init__(self) -> None:
        _require_choice(
            "request scope", self.request_scope, ("periodic_dag", "full_native")
        )
        for name in (
            "semantic_statuses",
            "work_statuses",
            "topology_statuses",
            "launch_statuses",
            "cost_statuses",
            "execution_statuses",
        ):
            if not getattr(self, name):
                raise ValueError(f"ResultObservations.{name} cannot be empty")
        for axis, name in (
            ("semantic", "semantic_statuses"),
            ("work", "work_statuses"),
            ("topology", "topology_statuses"),
            ("launch", "launch_statuses"),
            ("cost", "cost_statuses"),
            ("execution", "execution_statuses"),
        ):
            for value in getattr(self, name):
                _require_choice(f"{axis} status", value, RESULT_AXES[axis])
        if (
            self.failure_error_code is not None
            and self.failure_error_code not in ERROR_CODES
        ):
            raise ValueError("failure_error_code is not adapter-owned")


@dataclass(frozen=True)
class ResultDecision:
    request_scope: LoweringScope
    semantic_status: SemanticStatus
    work_status: WorkStatus
    topology_status: TopologyStatus
    launch_status: LaunchStatus
    cost_status: CostStatus
    execution_status: ExecutionStatus
    overall_status: str
    artifact_kind: Literal["none", "periodic", "full_native"]
    official_call_allowed: bool
    error_code: str | None
    strict_exit_code: Literal[0, 2, 3]

    def __post_init__(self) -> None:
        _require_choice(
            "request scope", self.request_scope, ("periodic_dag", "full_native")
        )
        for axis in ("semantic", "work", "topology", "launch", "cost", "execution"):
            _require_choice(
                f"{axis} status", getattr(self, f"{axis}_status"), RESULT_AXES[axis]
            )
        _require_choice(
            "result overall_status",
            self.overall_status,
            (
                "complete",
                "failed",
                "semantic_incomplete",
                "unsupported_execution",
                "unsupported_scope",
                "topology_or_launch_incomplete",
                "work_incomplete_or_opaque",
                "cost_incomplete",
                "execution_incomplete",
            ),
        )
        _require_choice(
            "result artifact_kind",
            self.artifact_kind,
            ("none", "periodic", "full_native"),
        )
        if self.artifact_kind == "periodic" and not (
            self.request_scope == "periodic_dag"
            and self.semantic_status == "complete"
            and self.work_status == "complete"
            and self.topology_status == "complete"
            and self.launch_status == "projected_periodic_container"
            and self.cost_status == "complete"
            and self.execution_status == "not_requested"
            and self.executable_scope == "periodic"
        ):
            raise ValueError("periodic artifact decision violates its scope invariant")
        if self.artifact_kind == "full_native" and not (
            self.request_scope == "full_native"
            and self.semantic_status == "complete"
            and self.work_status == "complete"
            and self.topology_status == "complete"
            and self.launch_status == "complete"
            and self.cost_status == "complete"
            and self.execution_status == "complete"
            and self.executable_scope == "full_native"
        ):
            raise ValueError(
                "full-native artifact decision violates its scope invariant"
            )
        if self.artifact_kind == "none" and self.executable_scope != "none":
            raise ValueError("no-artifact decision cannot claim an executable scope")
        if (self.overall_status == "complete") != (self.artifact_kind != "none"):
            raise ValueError("complete result and executable artifact must coincide")
        if self.official_call_allowed != (self.artifact_kind != "none"):
            raise ValueError("official call permission differs from artifact decision")
        if self.error_code is not None and self.error_code not in ERROR_CODES:
            raise ValueError("result error_code is not adapter-owned")
        expected_exit = (
            0
            if self.overall_status == "complete"
            else 3
            if self.overall_status == "failed"
            else 2
        )
        if self.strict_exit_code != expected_exit:
            raise ValueError("strict exit code differs from overall status")
        if self.overall_status == "complete" and self.error_code is not None:
            raise ValueError("complete result cannot carry an error code")
        if self.overall_status == "failed" and self.error_code is None:
            raise ValueError("failed result requires an adapter-owned error code")

    @property
    def executable_scope(self) -> Literal["none", "periodic", "full_native"]:
        return self.artifact_kind


def derive_result_state(observations: ResultObservations) -> ResultDecision:
    semantic = join_status("semantic", observations.semantic_statuses)
    work = join_status("work", observations.work_statuses)
    topology = join_status("topology", observations.topology_statuses)
    launch = join_status("launch", observations.launch_statuses)
    cost = join_status("cost", observations.cost_statuses)
    execution = join_status("execution", observations.execution_statuses)
    invalid_scope = (
        observations.request_scope == "full_native"
        and launch == "projected_periodic_container"
    ) or (
        observations.request_scope == "periodic_dag"
        and (execution != "not_requested" or launch == "complete")
    )
    if invalid_scope:
        return ResultDecision(
            observations.request_scope,
            semantic,
            work,
            topology,
            "failed",
            cost,
            "failed",
            "failed",
            "none",
            False,
            "INTERNAL_INVARIANT_VIOLATION",
            3,
        )
    required_cost_missing = cost == "not_requested"
    required_execution_missing = (
        observations.request_scope == "full_native" and execution == "not_requested"
    )
    if "failed" in {semantic, work, topology, launch, cost, execution}:
        overall = "failed"
    elif semantic != "complete":
        overall = "semantic_incomplete"
    elif execution == "unsupported":
        overall = "unsupported_execution"
    elif topology == "unsupported" or launch == "unsupported":
        overall = "unsupported_scope"
    elif topology != "complete" or launch == "partial":
        overall = "topology_or_launch_incomplete"
    elif work != "complete":
        overall = "work_incomplete_or_opaque"
    elif required_cost_missing or cost != "complete":
        overall = "cost_incomplete"
    elif required_execution_missing or execution == "partial":
        overall = "execution_incomplete"
    else:
        overall = "complete"
    artifact_kind: Literal["none", "periodic", "full_native"] = "none"
    if overall == "complete" and cost == "complete":
        if (
            observations.request_scope == "periodic_dag"
            and launch == "projected_periodic_container"
        ):
            artifact_kind = "periodic"
        elif (
            observations.request_scope == "full_native"
            and launch == "complete"
            and execution == "complete"
        ):
            artifact_kind = "full_native"
    official_call_allowed = artifact_kind != "none"
    error_code = (
        observations.failure_error_code or "EXTERNAL_COMPONENT_FAILED"
        if overall == "failed"
        else "UNSUPPORTED_STRUCTURE"
        if overall in {"unsupported_execution", "unsupported_scope"}
        else None
    )
    strict_exit_code: Literal[0, 2, 3] = (
        0 if overall == "complete" else 3 if overall == "failed" else 2
    )
    return ResultDecision(
        observations.request_scope,
        semantic,
        work,
        topology,
        launch,
        cost,
        execution,
        overall,
        artifact_kind,
        official_call_allowed,
        error_code,
        strict_exit_code,
    )


def strict_result(result: Any, decision: ResultDecision) -> Any:
    if decision.strict_exit_code == 0:
        return result
    raise AnalysisIncompleteError(result=result, decision=decision)


class AnalysisIncompleteError(RuntimeError):
    """Strict-wrapper signal that retains the complete audit result."""

    def __init__(self, *, result: Any, decision: ResultDecision) -> None:
        super().__init__(f"analysis incomplete: {decision.overall_status}")
        self.result = result
        self.decision = decision


def replace_readiness_fact(facts: ReadinessFacts, **changes: Any) -> ReadinessFacts:
    """Typed helper used by mutation/property gates."""

    return replace(facts, **changes)

