"""Canonical requests contracts for semantic work and model input."""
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

_CALIBRATION_TARGETS = {
    "native_execution.kernel_launch_s": "float",
    "native_execution.host_dispatch_s": "float",
}


def _calibration_value_valid(value_kind: str, value: Any) -> bool:
    return {
        "int": type(value) is int,
        "float": type(value) in {int, float}
        and not isinstance(value, bool)
        and isfinite(float(value)),
        "str": type(value) is str,
        "bool": type(value) is bool,
        "json": True,
    }.get(value_kind, False)


@dataclass(frozen=True)
class CalibrationSlot:
    slot_id: str
    target_path: str
    value_kind: Literal["int", "float", "str", "bool", "json"]
    target_schema_version: Literal["tilesight-native-options/v1"] = (
        "tilesight-native-options/v1"
    )

    def __post_init__(self) -> None:
        _require_id("calibration slot_id", self.slot_id)
        _require_id("calibration target_path", self.target_path)
        if self.target_schema_version != "tilesight-native-options/v1":
            raise ValueError("unknown calibration target schema version")
        expected_kind = _CALIBRATION_TARGETS.get(self.target_path)
        if expected_kind is None:
            raise ValueError(f"unknown calibration target_path: {self.target_path!r}")
        if self.value_kind != expected_kind:
            raise ValueError(
                f"calibration target {self.target_path!r} requires {expected_kind}"
            )

    def bind(self, value: Any) -> CalibrationBinding:
        if not _calibration_value_valid(self.value_kind, value):
            raise TypeError(
                f"calibration slot {self.slot_id!r} requires {self.value_kind}"
            )
        return CalibrationBinding(
            slot_id=self.slot_id,
            target_path=self.target_path,
            value=_freeze_json(value),
            value_kind=self.value_kind,
            target_schema_version=self.target_schema_version,
        )


@dataclass(frozen=True)
class CalibrationBinding:
    slot_id: str
    target_path: str
    value: Any
    value_kind: Literal["int", "float", "str", "bool", "json"]
    target_schema_version: Literal["tilesight-native-options/v1"]

    def __post_init__(self) -> None:
        _require_id("calibration binding slot_id", self.slot_id)
        _require_id("calibration binding target_path", self.target_path)
        if self.target_schema_version != "tilesight-native-options/v1":
            raise ValueError("unknown calibration binding target schema")
        expected_kind = _CALIBRATION_TARGETS.get(self.target_path)
        if expected_kind is None:
            raise ValueError(
                f"unknown calibration binding target: {self.target_path!r}"
            )
        if self.value_kind != expected_kind:
            raise ValueError("calibration binding kind differs from target registry")
        if not _calibration_value_valid(self.value_kind, self.value):
            raise TypeError("calibration binding value differs from its declared kind")
        object.__setattr__(self, "value", _freeze_json(self.value))


@dataclass(frozen=True)
class LoweringRequestTemplate:
    request_id: str
    scope: LoweringScope
    numeric_scope: NumericScope
    parameter_bindings: JsonFields
    periodic_region_ids: tuple[str, ...] = ()
    root_region_id: str | None = None
    launch_binding: LaunchModelBinding | None = None
    native_execution: NativeExecutionBinding | None = None
    extern_mode: Literal["audit", "strict"] = "strict"
    calibration_slots: tuple[CalibrationSlot, ...] = ()

    def __post_init__(self) -> None:
        _require_id("request_id", self.request_id)
        _require_choice(
            "numeric scope",
            self.numeric_scope,
            (
                "semantic_loop_steady_ii",
                "homogeneous_persistent_steady_middle_ii_only",
                "kernel_duration_no_host_dispatch",
            ),
        )
        object.__setattr__(
            self,
            "parameter_bindings",
            _freeze_fields("request parameter_bindings", self.parameter_bindings),
        )
        _require_unique("periodic_region_ids", self.periodic_region_ids)
        _require_unique(
            "calibration slot IDs",
            tuple(item.slot_id for item in self.calibration_slots),
        )
        _require_unique(
            "calibration slot targets",
            tuple(item.target_path for item in self.calibration_slots),
        )
        for slot in self.calibration_slots:
            if slot.target_path.startswith("native_execution."):
                if self.native_execution is None:
                    raise ValueError(
                        "native calibration target requires native_execution"
                    )
                field = slot.target_path.removeprefix("native_execution.")
                if getattr(self.native_execution, field) is not None:
                    raise ValueError(
                        f"calibration target {slot.target_path!r} is already concrete"
                    )
        if self.extern_mode not in {"audit", "strict"}:
            raise ValueError("extern_mode must be 'audit' or 'strict'")
        if self.scope == "periodic_dag":
            if self.numeric_scope == "kernel_duration_no_host_dispatch":
                raise ValueError("periodic request cannot claim kernel-duration scope")
            if not self.periodic_region_ids or self.root_region_id is not None:
                raise ValueError(
                    "periodic request requires region IDs and forbids a native root"
                )
            if self.native_execution is not None:
                raise ValueError(
                    "periodic request cannot carry native execution policy"
                )
        elif self.scope == "full_native":
            if self.numeric_scope != "kernel_duration_no_host_dispatch":
                raise ValueError("full-native request requires kernel-duration scope")
            if self.periodic_region_ids or not self.root_region_id:
                raise ValueError(
                    "full-native request requires one root and forbids periodic selectors"
                )
        else:  # pragma: no cover - Literal runtime guard
            raise ValueError(f"unknown lowering scope: {self.scope!r}")

    def instantiate(self, calibration: Mapping[str, Any]) -> LoweringRequest:
        if type(calibration) is not dict:
            raise TypeError("calibration bindings must use a plain dict")
        expected = {item.slot_id for item in self.calibration_slots}
        if set(calibration) != expected:
            raise ValueError(
                "calibration slot mismatch: "
                f"missing={sorted(expected - set(calibration))}, "
                f"extra={sorted(set(calibration) - expected)}"
            )
        bindings = tuple(
            slot.bind(calibration[slot.slot_id]) for slot in self.calibration_slots
        )
        native = self.native_execution
        for binding in bindings:
            if binding.target_path.startswith("native_execution."):
                field = binding.target_path.removeprefix("native_execution.")
                native = replace(native, **{field: binding.value})
        if native is not None and native.missing_required_fields():
            raise ValueError(
                "instantiated native execution retains unresolved fields: "
                f"{native.missing_required_fields()}"
            )
        return LoweringRequest(
            request_id=self.request_id,
            scope=self.scope,
            numeric_scope=self.numeric_scope,
            parameter_bindings=self.parameter_bindings,
            periodic_region_ids=self.periodic_region_ids,
            root_region_id=self.root_region_id,
            launch_binding=self.launch_binding,
            native_execution=native,
            extern_mode=self.extern_mode,
            calibration_bindings=bindings,
        )


@dataclass(frozen=True)
class LoweringRequest:
    request_id: str
    scope: LoweringScope
    numeric_scope: NumericScope
    parameter_bindings: JsonFields
    periodic_region_ids: tuple[str, ...]
    root_region_id: str | None
    launch_binding: LaunchModelBinding | None
    native_execution: NativeExecutionBinding | None
    extern_mode: Literal["audit", "strict"]
    calibration_bindings: tuple[CalibrationBinding, ...]

    def __post_init__(self) -> None:
        template = LoweringRequestTemplate(
            request_id=self.request_id,
            scope=self.scope,
            numeric_scope=self.numeric_scope,
            parameter_bindings=self.parameter_bindings,
            periodic_region_ids=self.periodic_region_ids,
            root_region_id=self.root_region_id,
            launch_binding=self.launch_binding,
            native_execution=self.native_execution,
            extern_mode=self.extern_mode,
        )
        object.__setattr__(self, "parameter_bindings", template.parameter_bindings)
        _require_unique(
            "calibration binding slot IDs",
            tuple(item.slot_id for item in self.calibration_bindings),
        )
        _require_unique(
            "calibration binding targets",
            tuple(item.target_path for item in self.calibration_bindings),
        )
        for binding in self.calibration_bindings:
            if binding.target_path.startswith("native_execution."):
                if self.native_execution is None:
                    raise ValueError(
                        "native calibration binding lacks native execution"
                    )
                field = binding.target_path.removeprefix("native_execution.")
                if getattr(self.native_execution, field) != binding.value:
                    raise ValueError(
                        f"calibration binding {binding.slot_id!r} disagrees with "
                        "the concrete native execution target"
                    )


@dataclass(frozen=True)
class CalibrationRequirement:
    phase_id: str
    component_id: str
    calibration_key_fields: JsonFields
    logical_resources: tuple[str, ...]
    context_fields: tuple[str, ...]
    conflict_policy: Literal["exclusive_component"] = "exclusive_component"
    composition_policy: Literal["calibrated_workload_timing"] = (
        "calibrated_workload_timing"
    )

    def __post_init__(self) -> None:
        _require_official_id("calibration phase_id", self.phase_id)
        _require_id("calibration component_id", self.component_id)
        object.__setattr__(
            self,
            "calibration_key_fields",
            _freeze_fields("calibration key fields", self.calibration_key_fields),
        )
        _require_unique(
            "calibration logical_resources", self.logical_resources, nonempty=True
        )
        for resource in self.logical_resources:
            _require_official_id("calibration logical resource", resource)
        _require_unique("calibration context_fields", self.context_fields)
        _require_choice(
            "calibration conflict_policy",
            self.conflict_policy,
            ("exclusive_component",),
        )
        _require_choice(
            "calibration composition_policy",
            self.composition_policy,
            ("calibrated_workload_timing",),
        )


@dataclass(frozen=True)
class NonExecutableIRSummary:
    scope: LoweringScope
    kernel_name: str
    selected_region_ids: tuple[str, ...]
    phase_count: int
    actor_count: int
    dependency_count: int
    carry_count: int
    pipeline_buffer_count: int
    resource_sequence_count: int
    multiplicity_entry_count: int
    structure_fingerprint: str

    def __post_init__(self) -> None:
        _require_id("summary kernel_name", self.kernel_name)
        _require_unique(
            "summary selected_region_ids", self.selected_region_ids, nonempty=True
        )
        _require_id("summary structure_fingerprint", self.structure_fingerprint)
        for label in (
            "phase_count",
            "actor_count",
            "dependency_count",
            "carry_count",
            "pipeline_buffer_count",
            "resource_sequence_count",
            "multiplicity_entry_count",
        ):
            if type(getattr(self, label)) is not int or getattr(self, label) < 0:
                raise ValueError(f"{label} must be a non-negative integer")


@dataclass(frozen=True)
class StructuralProbeReceipt:
    scope: LoweringScope
    official_api: str
    tilesight_revision: str
    structure_fingerprint: str
    phase_count: int
    status: Literal[
        "lower_periodic_passed_result_discarded",
        "official_ir_assembled_model_deferred_to_numeric",
    ]

    def __post_init__(self) -> None:
        if self.status != PROBE_BY_SCOPE[self.scope]:
            raise ValueError("probe receipt status does not match request scope")
        _require_id("probe official_api", self.official_api)
        _require_id("probe tilesight_revision", self.tilesight_revision)
        _require_id("probe structure_fingerprint", self.structure_fingerprint)
        if type(self.phase_count) is not int or self.phase_count <= 0:
            raise ValueError("probe phase_count must be positive")


def _closure_digest(payload: tuple[Any, ...]) -> str:
    return sha256(repr(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class StaticClosureReceipt:
    """Serializable, self-verifying static-lowering closure payload."""

    schema_version: Literal["semantic-lowering-closure/v1"]
    selected_phase_ids: tuple[str, ...]
    actor_coverage: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...], str], ...]
    component_coverage: tuple[
        tuple[
            str,
            str,
            str,
            tuple[str, ...],
            JsonFields,
            tuple[str, ...],
            str,
            str,
        ],
        ...,
    ]
    resource_order_coverage: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...]
    dependency_ids: tuple[str, ...]
    carry_ids: tuple[str, ...]
    pipeline_buffer_ids: tuple[str, ...]
    multiplicity_entry_ids: tuple[str, ...]
    actor_count: int
    dependency_count: int
    carry_count: int
    pipeline_buffer_count: int
    resource_sequence_count: int
    multiplicity_entry_count: int
    structure_fingerprint: str
    closure_digest: str

    def __post_init__(self) -> None:
        if self.schema_version != "semantic-lowering-closure/v1":
            raise ValueError("unknown static closure receipt schema")
        _require_unique(
            "closure selected_phase_ids", self.selected_phase_ids, nonempty=True
        )
        for name in (
            "dependency_ids",
            "carry_ids",
            "pipeline_buffer_ids",
            "multiplicity_entry_ids",
        ):
            _require_unique(f"closure {name}", getattr(self, name))
        if any(
            type(item) is not tuple or len(item) != 5 for item in self.actor_coverage
        ):
            raise TypeError("closure actor coverage entries are malformed")
        actor_ids = tuple(item[0] for item in self.actor_coverage)
        _require_unique("closure actor IDs", actor_ids)
        for actor_id, role, phases, sequence, scope in self.actor_coverage:
            _require_official_id("closure actor ID", actor_id)
            _require_choice(
                "closure actor role",
                role,
                ("transfer", "tensor", "scalar", "reduce", "mixed"),
            )
            _require_choice(
                "closure actor scope",
                scope,
                ("unspecified", "thread", "warp", "warpgroup", "cta", "cta_group"),
            )
            if set(phases) != set(sequence) or len(phases) != len(sequence):
                raise ValueError("closure actor sequence differs from its phases")
        actor_phases = tuple(phase for item in self.actor_coverage for phase in item[2])
        if sorted(actor_phases) != sorted(self.selected_phase_ids):
            raise ValueError(
                "closure actors do not own each selected phase exactly once"
            )
        if any(
            type(item) is not tuple or len(item) != 8
            for item in self.component_coverage
        ):
            raise TypeError("closure component coverage entries are malformed")
        component_phases = tuple(item[0] for item in self.component_coverage)
        if component_phases != self.selected_phase_ids:
            raise ValueError("closure components differ from selected phase coverage")
        expected_resources: dict[str, set[str]] = {}
        for (
            phase,
            component,
            work_schema,
            resources,
            _keys,
            _context,
            conflict_policy,
            composition_policy,
        ) in self.component_coverage:
            _require_official_id("closure component phase", phase)
            _require_id("closure component ID", component)
            _require_id("closure work schema", work_schema)
            _require_choice(
                "closure conflict policy", conflict_policy, ("exclusive_component",)
            )
            _require_choice(
                "closure composition policy",
                composition_policy,
                ("calibrated_workload_timing",),
            )
            for resource in resources:
                _require_official_id("closure logical resource", resource)
                expected_resources.setdefault(resource, set()).add(phase)
        if any(
            type(item) is not tuple or len(item) != 3
            for item in self.resource_order_coverage
        ):
            raise TypeError("closure resource-order coverage entries are malformed")
        observed_resources = {item[0]: item[1] for item in self.resource_order_coverage}
        if len(observed_resources) != len(self.resource_order_coverage) or (
            set(observed_resources) != set(expected_resources)
        ):
            raise ValueError("closure resource sequences differ from components")
        for resource, phases in observed_resources.items():
            _require_official_id("closure resource", resource)
            if (
                len(phases) != len(set(phases))
                or set(phases) != expected_resources[resource]
            ):
                raise ValueError("closure resource sequence does not cover its users")
        expected_counts = {
            "actor_count": len(self.actor_coverage),
            "dependency_count": len(self.dependency_ids),
            "carry_count": len(self.carry_ids),
            "pipeline_buffer_count": len(self.pipeline_buffer_ids),
            "resource_sequence_count": len(self.resource_order_coverage),
            "multiplicity_entry_count": len(self.multiplicity_entry_ids),
        }
        for name, expected in expected_counts.items():
            if getattr(self, name) != expected:
                raise ValueError(f"closure {name} differs from its payload")
        _require_id("closure structure_fingerprint", self.structure_fingerprint)
        payload = (
            self.schema_version,
            self.selected_phase_ids,
            self.actor_coverage,
            self.component_coverage,
            self.resource_order_coverage,
            self.dependency_ids,
            self.carry_ids,
            self.pipeline_buffer_ids,
            self.multiplicity_entry_ids,
            self.structure_fingerprint,
        )
        if self.closure_digest != _closure_digest(payload):
            raise ValueError("closure_digest differs from the public closure payload")


@dataclass(frozen=True)
class TileSightReadinessReport:
    request_id: str
    readiness: ReadinessState
    request_template: LoweringRequestTemplate | None
    requested_scope: LoweringScope | None
    selected_region_ids: tuple[str, ...]
    static_assembly_status: Literal["passed", "not_run", "failed"]
    official_probe_status: Literal[
        "lower_periodic_passed_result_discarded",
        "official_ir_assembled_model_deferred_to_numeric",
        "not_run",
        "failed",
    ]
    calibration_requirements: tuple[CalibrationRequirement, ...]
    non_executable_summary: NonExecutableIRSummary | None
    probe_receipt: StructuralProbeReceipt | None
    static_closure_receipt: StaticClosureReceipt | None
    evidence: LoweringEvidence
    blockers: tuple[Diagnostic, ...]

    def __post_init__(self) -> None:
        _require_id("readiness request_id", self.request_id)
        _require_choice(
            "readiness state",
            self.readiness,
            ("complete_except_cost", "not_ready", "failed"),
        )
        _require_unique("readiness selected_region_ids", self.selected_region_ids)
        _require_unique(
            "readiness calibration phase IDs",
            tuple(item.phase_id for item in self.calibration_requirements),
        )
        if self.readiness == "complete_except_cost":
            if self.request_template is None or self.requested_scope is None:
                raise ValueError("ready report requires a request template and scope")
            if self.request_template.request_id != self.request_id:
                raise ValueError("readiness request ID differs from its template")
            if self.request_template.scope != self.requested_scope:
                raise ValueError("readiness scope differs from its template")
            if self.static_assembly_status != "passed":
                raise ValueError("ready report requires passed static assembly")
            if self.official_probe_status != PROBE_BY_SCOPE[self.requested_scope]:
                raise ValueError(
                    "ready report requires the scope-specific official probe"
                )
            if (
                self.probe_receipt is None
                or self.non_executable_summary is None
                or self.static_closure_receipt is None
            ):
                raise ValueError("ready report requires non-executable probe evidence")
            if not self.calibration_requirements:
                raise ValueError("ready report requires calibration key skeletons")
            expected_regions = (
                self.request_template.periodic_region_ids
                if self.requested_scope == "periodic_dag"
                else (self.request_template.root_region_id,)
            )
            if self.selected_region_ids != expected_regions:
                raise ValueError("readiness selected regions differ from the request")
            if self.non_executable_summary.selected_region_ids != expected_regions:
                raise ValueError("readiness summary covers different regions")
            if self.probe_receipt.scope != self.requested_scope:
                raise ValueError("readiness probe scope differs from the request")
            if self.non_executable_summary.scope != self.requested_scope:
                raise ValueError("readiness summary scope differs from the request")
            if (
                self.probe_receipt.structure_fingerprint
                != self.non_executable_summary.structure_fingerprint
            ):
                raise ValueError("probe and summary structure fingerprints differ")
            if (
                self.probe_receipt.phase_count
                != self.non_executable_summary.phase_count
            ):
                raise ValueError("probe and summary phase counts differ")
            closure = self.static_closure_receipt
            requirement_phases = tuple(
                item.phase_id for item in self.calibration_requirements
            )
            if closure.selected_phase_ids != requirement_phases:
                raise ValueError(
                    "calibration requirements differ from closure phase coverage"
                )
            requirement_payload = tuple(
                (
                    item.phase_id,
                    item.component_id,
                    item.logical_resources,
                    item.calibration_key_fields,
                    item.context_fields,
                    item.conflict_policy,
                    item.composition_policy,
                )
                for item in self.calibration_requirements
            )
            closure_requirement_payload = tuple(
                (phase, component, resources, keys, context, conflict, composition)
                for phase, component, _schema, resources, keys, context, conflict, composition in (
                    closure.component_coverage
                )
            )
            if requirement_payload != closure_requirement_payload:
                raise ValueError(
                    "calibration requirements differ from closure components"
                )
            if (
                len(closure.selected_phase_ids)
                != self.non_executable_summary.phase_count
            ):
                raise ValueError("closure and summary phase counts differ")
            if (
                closure.structure_fingerprint
                != self.non_executable_summary.structure_fingerprint
            ):
                raise ValueError("closure and summary fingerprints differ")
            for name in (
                "actor_count",
                "dependency_count",
                "carry_count",
                "pipeline_buffer_count",
                "resource_sequence_count",
                "multiplicity_entry_count",
            ):
                if getattr(closure, name) != getattr(self.non_executable_summary, name):
                    raise ValueError(f"closure and summary {name} differ")
            if self.blockers:
                raise ValueError("ready report cannot carry blockers")
        else:
            if (
                self.official_probe_status != "not_run"
                and self.readiness == "not_ready"
            ):
                raise ValueError("not-ready report cannot run an official probe")
            if self.probe_receipt is not None:
                raise ValueError("incomplete readiness cannot publish a probe receipt")
            if self.static_closure_receipt is not None:
                raise ValueError(
                    "incomplete readiness cannot publish a closure receipt"
                )
            if not self.blockers:
                raise ValueError("incomplete readiness requires at least one blocker")


@dataclass(frozen=True)
class TileSightReadinessSuite:
    case_id: str
    reports: Mapping[str, TileSightReadinessReport]

    def __post_init__(self) -> None:
        _require_id("readiness case_id", self.case_id)
        if not isinstance(self.reports, Mapping) or not self.reports:
            raise TypeError("readiness reports must be a non-empty mapping")
        copied = dict(self.reports)
        if any(type(key) is not str or not key for key in copied):
            raise TypeError("readiness report keys must be non-empty strings")
        _require_unique(
            "readiness suite request IDs",
            tuple(item.request_id for item in copied.values()),
            nonempty=True,
        )
        for key, report in copied.items():
            if key != report.request_id:
                raise ValueError("readiness report mapping key differs from request_id")
        object.__setattr__(
            self,
            "reports",
            MappingProxyType(dict(sorted(copied.items(), key=lambda item: item[0]))),
        )

    def report(self, request_id: str) -> TileSightReadinessReport:
        return self.reports[request_id]


@dataclass(frozen=True)
class ReadinessFacts:
    semantic_status: SemanticStatus
    work_status: WorkStatus
    topology_status: TopologyStatus
    phase_partition_complete: bool
    dependencies_complete: bool
    carries_complete: bool
    pipeline_complete: bool
    actors_complete: bool
    resource_declarations_complete: bool
    resource_orders_complete: bool
    multiplicity_complete: bool
    component_selection_complete: bool
    calibration_key_skeleton_complete: bool
    context_requirements_complete: bool
    production_timing_absent: bool
    static_assembly_status: Literal["passed", "not_run", "failed"]
    official_probe_status: Literal[
        "lower_periodic_passed_result_discarded",
        "official_ir_assembled_model_deferred_to_numeric",
        "not_run",
        "failed",
    ]
    request_template: LoweringRequestTemplate | None
    selected_region_ids: tuple[str, ...]
    selected_phase_ids: tuple[str, ...]
    actor_assignments: tuple[ActorAssignment, ...]
    cost_bindings: tuple[CostBindingDescriptor, ...]
    resource_orders: tuple[ResourceOrderBinding, ...]
    dependency_ids: tuple[str, ...]
    carry_ids: tuple[str, ...]
    pipeline_buffer_ids: tuple[str, ...]
    multiplicity_entry_ids: tuple[str, ...]
    calibration_requirements: tuple[CalibrationRequirement, ...]
    non_executable_summary: NonExecutableIRSummary | None
    probe_receipt: StructuralProbeReceipt | None
    evidence: LoweringEvidence
    blockers: tuple[Diagnostic, ...] = ()
    calibration_payloads_complete: bool = False
    timing_complete: bool = False

    def __post_init__(self) -> None:
        _require_choice(
            "semantic status", self.semantic_status, RESULT_AXES["semantic"]
        )
        _require_choice("work status", self.work_status, RESULT_AXES["work"])
        _require_choice(
            "topology status", self.topology_status, RESULT_AXES["topology"]
        )
        for name in (
            *_STATIC_READINESS_FLAGS,
            "calibration_payloads_complete",
            "timing_complete",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"ReadinessFacts.{name} must be a bool")
        _require_unique("readiness selected_region_ids", self.selected_region_ids)
        _require_unique(
            "readiness selected_phase_ids", self.selected_phase_ids, nonempty=True
        )
        for name in (
            "dependency_ids",
            "carry_ids",
            "pipeline_buffer_ids",
            "multiplicity_entry_ids",
        ):
            _require_unique(f"readiness {name}", getattr(self, name))

