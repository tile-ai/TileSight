"""Public, data-only contracts for semantic-to-TileSight lowering.

The contracts in this module deliberately contain no TileLang, TVM, TileSight,
calibration payload, or executable backend object.  They are the auditable
boundary between semantic/structural analysis and the private assembler.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
from math import isfinite
from types import MappingProxyType
from typing import Any, Literal

from ..dag_lowering_contract import ERROR_CODES, PROBE_BY_SCOPE, RESULT_AXES
from ..models import Diagnostic

LoweringScope = Literal["periodic_dag", "full_native"]
NumericScope = Literal[
    "semantic_loop_steady_ii",
    "homogeneous_persistent_steady_middle_ii_only",
    "kernel_duration_no_host_dispatch",
]
ReadinessState = Literal["complete_except_cost", "not_ready", "failed"]
SemanticStatus = Literal["complete", "partial", "failed"]
WorkStatus = Literal[
    "complete", "partial", "symbolic", "opaque", "unsupported", "failed"
]
TopologyStatus = Literal["complete", "partial", "unsupported", "failed"]
LaunchStatus = Literal[
    "complete", "projected_periodic_container", "partial", "unsupported", "failed"
]
CostStatus = Literal["complete", "partial", "unsupported", "not_requested", "failed"]
ExecutionStatus = Literal[
    "complete", "partial", "unsupported", "not_requested", "failed"
]
WorkFamily = Literal["transfer", "contraction", "pointwise", "reduction"]
JsonFields = tuple[tuple[str, Any], ...]


def _require_id(label: str, value: str) -> None:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{label} must be a non-empty normalized string")


def _require_official_id(label: str, value: str) -> None:
    _require_id(label, value)
    if "/" in value:
        raise ValueError(f"{label} must not contain '/'")


def _require_choice(label: str, value: str, choices: Iterable[str]) -> None:
    if value not in choices:
        raise ValueError(f"unknown {label}: {value!r}")


def _require_unique(
    label: str, values: tuple[str, ...], *, nonempty: bool = False
) -> None:
    if nonempty and not values:
        raise ValueError(f"{label} cannot be empty")
    if any(type(value) is not str or not value for value in values):
        raise TypeError(f"{label} must contain non-empty strings")
    if len(values) != len(set(values)):
        raise ValueError(f"{label} cannot contain duplicates")


def _freeze_json(value: Any) -> Any:
    if value is None or type(value) in {str, int, bool}:
        return value
    if type(value) is float:
        if not isfinite(value):
            raise TypeError("lowering JSON floats must be finite")
        return value
    if type(value) in {tuple, list}:
        return tuple(_freeze_json(item) for item in value)
    if type(value) is dict:
        if any(type(key) is not str for key in value):
            raise TypeError("lowering JSON object keys must be exact strings")
        return tuple(
            (key, _freeze_json(child))
            for key, child in sorted(value.items(), key=lambda item: item[0])
        )
    if isinstance(value, Mapping):
        raise TypeError("lowering JSON mappings must use plain dict")
    raise TypeError(f"{type(value).__name__} is not lowering JSON data")


def _freeze_fields(label: str, values: Mapping[str, Any] | JsonFields) -> JsonFields:
    if type(values) is dict:
        items = tuple(values.items())
    elif type(values) is tuple:
        items = values
    else:
        raise TypeError(f"{label} must use a plain dict or tuple of pairs")
    if any(
        type(item) is not tuple or len(item) != 2 or type(item[0]) is not str
        for item in items
    ):
        raise TypeError(f"{label} entries must be (str, value) pairs")
    keys = tuple(item[0] for item in items)
    if len(keys) != len(set(keys)):
        raise ValueError(f"{label} cannot contain duplicate keys")
    return tuple(
        (key, _freeze_json(value))
        for key, value in sorted(items, key=lambda item: item[0])
    )


def _field_keys(values: JsonFields) -> set[str]:
    return {key for key, _value in values}


@dataclass(frozen=True)
class DimensionProvenance:
    axis: int
    source_kind: Literal[
        "semantic_extent",
        "proved_identity_dimension",
        "explicit_user_binding",
        "periodic_container_projection",
        "unknown_default",
    ]
    source_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.axis) is not int or self.axis < 0:
            raise ValueError("dimension provenance axis must be non-negative")
        _require_choice(
            "dimension provenance source_kind",
            self.source_kind,
            (
                "semantic_extent",
                "proved_identity_dimension",
                "explicit_user_binding",
                "periodic_container_projection",
                "unknown_default",
            ),
        )
        _require_unique(
            "dimension provenance source_ids", self.source_ids, nonempty=True
        )


@dataclass(frozen=True)
class FieldProvenance:
    field: str
    source_kind: Literal[
        "semantic_fact",
        "physical_fact",
        "registered_semantic_rule",
        "explicit_user_binding",
        "model_policy",
        "periodic_container_projection",
        "explicit_kernel_duration_scope",
    ]
    source_ids: tuple[str, ...]
    rule_id: str | None = None
    dimensions: tuple[DimensionProvenance, ...] = ()
    detail: JsonFields = ()

    def __post_init__(self) -> None:
        _require_id("provenance field", self.field)
        _require_choice(
            "provenance source_kind",
            self.source_kind,
            (
                "semantic_fact",
                "physical_fact",
                "registered_semantic_rule",
                "explicit_user_binding",
                "model_policy",
                "periodic_container_projection",
                "explicit_kernel_duration_scope",
            ),
        )
        _require_unique("provenance source_ids", self.source_ids, nonempty=True)
        if self.rule_id is not None:
            _require_id("provenance rule_id", self.rule_id)
        if self.source_kind == "registered_semantic_rule" and self.rule_id is None:
            raise ValueError("registered semantic provenance requires rule_id")
        axes = tuple(item.axis for item in self.dimensions)
        if len(axes) != len(set(axes)):
            raise ValueError("dimension provenance axes cannot repeat")
        object.__setattr__(
            self, "detail", _freeze_fields("provenance detail", self.detail)
        )


@dataclass(frozen=True)
class WorkEvidence:
    evidence_id: str
    operation_ids: tuple[str, ...]
    semantic_fact_ids: tuple[str, ...]
    formula: str
    unit: str
    proof_kind: Literal["exact", "symbolic", "opaque", "unsupported"]
    parameter_bindings: JsonFields = ()

    def __post_init__(self) -> None:
        _require_id("work evidence_id", self.evidence_id)
        _require_unique("work operation_ids", self.operation_ids, nonempty=True)
        _require_unique("work semantic_fact_ids", self.semantic_fact_ids, nonempty=True)
        _require_id("work formula", self.formula)
        _require_id("work unit", self.unit)
        object.__setattr__(
            self,
            "parameter_bindings",
            _freeze_fields("work parameter_bindings", self.parameter_bindings),
        )


@dataclass(frozen=True)
class LogicalWorkSpec:
    schema_version: str
    kind: WorkFamily
    flops: int | float
    bytes: int | float
    attrs: JsonFields
    source_operation_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_id("work schema_version", self.schema_version)
        _require_choice(
            "work kind",
            self.kind,
            ("transfer", "contraction", "pointwise", "reduction"),
        )
        if type(self.flops) not in {int, float} or self.flops < 0:
            raise ValueError("work flops must be non-negative")
        if type(self.bytes) not in {int, float} or self.bytes < 0:
            raise ValueError("work bytes must be non-negative")
        if any(
            type(item) is float and not isfinite(item)
            for item in (self.flops, self.bytes)
        ):
            raise ValueError("work quantities must be finite")
        object.__setattr__(self, "attrs", _freeze_fields("work attrs", self.attrs))
        _require_unique(
            "work source_operation_ids", self.source_operation_ids, nonempty=True
        )


@dataclass(frozen=True)
class AccessProjectionSet:
    """Auditable access facts kept separate from compute Work.

    ``access_scopes`` is available even when unique-address projection is
    unresolved. Byte counts are present only when every access footprint is
    proved exact. Scope is the single source for access-service closure; the
    convenience ``has_global_access`` property is derived from it.
    """

    access_scopes: tuple[str, ...]
    read_bytes: int | None
    write_bytes: int | None
    access_footprints: tuple[tuple[str, str, str, int], ...] = ()
    unproved_access_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_unique("access scopes", self.access_scopes)
        if tuple(sorted(self.access_scopes)) != self.access_scopes:
            raise ValueError("access scopes must be sorted")
        for label, value in (
            ("access read_bytes", self.read_bytes),
            ("access write_bytes", self.write_bytes),
        ):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{label} must be a non-negative integer or None")
        for record in self.access_footprints:
            if (
                type(record) is not tuple
                or len(record) != 4
                or any(type(item) is not str for item in record[:3])
                or type(record[3]) is not int
                or record[3] < 0
            ):
                raise ValueError(
                    "access footprints must be (kind, scope, dtype, bytes)"
                )
        _require_unique("unproved access IDs", self.unproved_access_ids)
        if (self.read_bytes is None) != (self.write_bytes is None):
            raise ValueError("access byte projections must be both exact or both unknown")
        if self.read_bytes is None:
            if self.access_footprints:
                raise ValueError("incomplete access cannot carry exact footprints")
            if not self.unproved_access_ids:
                raise ValueError("incomplete access requires unproved access IDs")
            if not self.access_scopes:
                raise ValueError("incomplete access requires explicit access scopes")
        else:
            if self.unproved_access_ids:
                raise ValueError("exact access cannot carry unproved access IDs")
            footprint_scopes = tuple(
                sorted({record[1] for record in self.access_footprints})
            )
            if footprint_scopes != self.access_scopes:
                raise ValueError("exact access scopes must equal footprint scopes")
            read_bytes = sum(
                record[3]
                for record in self.access_footprints
                if record[0] in {"read", "read_write", "atomic"}
            )
            write_bytes = sum(
                record[3]
                for record in self.access_footprints
                if record[0] in {"write", "read_write", "atomic"}
            )
            if (read_bytes, write_bytes) != (self.read_bytes, self.write_bytes):
                raise ValueError("exact access bytes must equal footprint sums")

    @property
    def has_global_access(self) -> bool:
        return "global" in self.access_scopes


@dataclass(frozen=True)
class SynchronizationWork:
    """Typed synchronization workload reserved for synchronization components."""

    schema_version: str
    kind: str
    operation_count: int
    attrs: JsonFields
    source_operation_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_id("synchronization schema_version", self.schema_version)
        _require_id("synchronization kind", self.kind)
        if type(self.operation_count) is not int or self.operation_count < 0:
            raise ValueError("synchronization operation_count must be non-negative")
        object.__setattr__(
            self, "attrs", _freeze_fields("synchronization attrs", self.attrs)
        )
        _require_unique(
            "synchronization source_operation_ids",
            self.source_operation_ids,
            nonempty=True,
        )


@dataclass(frozen=True)
class WorkFacet:
    """One independently auditable facet of an operation's modeled Work."""

    facet: Literal["compute", "access", "synchronization"]
    status: Literal["complete", "symbolic", "opaque", "unsupported"]
    value: LogicalWorkSpec | AccessProjectionSet | SynchronizationWork | None
    evidence: tuple[WorkEvidence, ...]
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        _require_choice(
            "Work facet", self.facet, ("compute", "access", "synchronization")
        )
        _require_choice(
            "Work facet status",
            self.status,
            ("complete", "symbolic", "opaque", "unsupported"),
        )
        if not self.evidence:
            raise ValueError("Work facet requires evidence")
        _require_unique(
            "Work facet evidence IDs", tuple(item.evidence_id for item in self.evidence)
        )
        if self.status == "complete" and self.value is None:
            raise ValueError("complete Work facet requires a value")
        if (
            self.facet == "compute"
            and self.value is not None
            and not isinstance(self.value, LogicalWorkSpec)
        ):
            raise TypeError("compute facet value must be LogicalWorkSpec")
        if (
            self.facet == "compute"
            and self.status != "complete"
            and self.value is not None
        ):
            raise ValueError("incomplete compute facet cannot carry guessed Work")
        if (
            self.facet == "access"
            and self.value is not None
            and not isinstance(self.value, AccessProjectionSet)
        ):
            raise TypeError("access facet value must be AccessProjectionSet")
        if (
            self.facet == "synchronization"
            and self.value is not None
            and not isinstance(self.value, SynchronizationWork)
        ):
            raise TypeError("synchronization facet value must be SynchronizationWork")
        if self.status == "complete" and self.diagnostics:
            raise ValueError("complete Work facet cannot carry diagnostics")
        if self.status != "complete" and not self.diagnostics:
            raise ValueError("incomplete Work facet requires diagnostics")
        if self.facet == "access" and self.status == "complete":
            assert isinstance(self.value, AccessProjectionSet)
            if (
                self.value.read_bytes is None
                or self.value.write_bytes is None
                or self.value.unproved_access_ids
            ):
                raise ValueError(
                    "complete access facet requires exact byte projections"
                )


@dataclass(frozen=True)
class InterpretedWork:
    """Operation projection with independent compute and access facets.

    The compatibility properties keep the rest of the lowering pipeline on the
    primary compute Work while readiness can inspect each required facet.
    """

    operation_id: str
    compute: WorkFacet
    access: WorkFacet
    synchronization: WorkFacet | None = None

    def __post_init__(self) -> None:
        _require_id("interpreted operation_id", self.operation_id)
        if self.compute.facet != "compute" or self.access.facet != "access":
            raise ValueError("interpreted Work requires compute then access facets")
        if (
            self.synchronization is not None
            and self.synchronization.facet != "synchronization"
        ):
            raise ValueError("interpreted synchronization facet has the wrong kind")
        for facet in (self.compute, self.access, self.synchronization):
            if facet is None:
                continue
            if any(
                self.operation_id not in evidence.operation_ids
                for evidence in facet.evidence
            ):
                raise ValueError(
                    "interpreted operation must be cited by every WorkEvidence"
                )
            expected_proof = "exact" if facet.status == "complete" else facet.status
            if any(
                evidence.proof_kind != expected_proof for evidence in facet.evidence
            ):
                raise ValueError(
                    "Work facet status disagrees with WorkEvidence proof_kind"
                )
        if isinstance(self.compute.value, LogicalWorkSpec):
            if self.compute.value.source_operation_ids != (self.operation_id,):
                raise ValueError("compute Work source must equal interpreted operation")
            attrs = dict(self.compute.value.attrs)
            mirrored_sources = attrs.get("tl.work.source_operation_ids")
            if (
                mirrored_sources is not None
                and mirrored_sources != self.compute.value.source_operation_ids
            ):
                raise ValueError("compute Work source mirror disagrees with its field")
        if (
            self.synchronization is not None
            and isinstance(self.synchronization.value, SynchronizationWork)
            and self.synchronization.value.source_operation_ids != (self.operation_id,)
        ):
            raise ValueError(
                "synchronization Work source must equal interpreted operation"
            )

    @property
    def work(self) -> LogicalWorkSpec | None:
        return (
            self.compute.value
            if isinstance(self.compute.value, LogicalWorkSpec)
            else None
        )

    @property
    def evidence(self) -> WorkEvidence:
        return self.compute.evidence[0]

    @property
    def status(self) -> Literal["complete", "symbolic", "opaque", "unsupported"]:
        return self.compute.status

    @property
    def diagnostics(self) -> tuple[Diagnostic, ...]:
        facets = (self.compute, self.access, self.synchronization)
        return tuple(
            diagnostic
            for facet in facets
            if facet is not None
            for diagnostic in facet.diagnostics
        )

    @property
    def complete_facets(self) -> frozenset[str]:
        facets = (self.compute, self.access, self.synchronization)
        return frozenset(
            facet.facet
            for facet in facets
            if facet is not None and facet.status == "complete"
        )


@dataclass(frozen=True)
class PhaseWorkProjection:
    """One phase's canonical compute Work and all guarded facet alternatives.

    Components consume this object rather than a detached set of facet names,
    so acceptance and calibration keys are derived from the same evidence.
    """

    phase_id: str
    work: LogicalWorkSpec
    alternatives: tuple[InterpretedWork, ...]

    def __post_init__(self) -> None:
        _require_id("phase Work projection ID", self.phase_id)
        if not self.alternatives:
            raise ValueError("phase Work projection requires alternatives")
        operation_ids = tuple(item.operation_id for item in self.alternatives)
        _require_unique("phase Work alternative operation IDs", operation_ids)
        if self.work.source_operation_ids != operation_ids:
            raise ValueError("phase Work sources must equal guarded alternatives")

        def comparable(work: LogicalWorkSpec) -> LogicalWorkSpec:
            attrs = dict(work.attrs)
            attrs["tl.work.source_operation_ids"] = ("operation",)
            return replace(work, attrs=attrs, source_operation_ids=("operation",))

        canonical = comparable(self.work)
        for item in self.alternatives:
            alternative = item.work
            if item.status != "complete" or alternative is None:
                raise ValueError("phase Work alternatives require complete compute Work")
            if comparable(alternative) != canonical:
                raise ValueError(
                    "phase canonical Work disagrees with a guarded alternative"
                )

    @property
    def complete_facets(self) -> frozenset[str]:
        result = set(self.alternatives[0].complete_facets)
        for item in self.alternatives[1:]:
            result.intersection_update(item.complete_facets)
        return frozenset(result)

    def facet_alternatives(self, name: str) -> tuple[WorkFacet, ...]:
        if name not in {"compute", "access", "synchronization"}:
            raise ValueError(f"unknown Work facet: {name!r}")
        result = tuple(getattr(item, name) for item in self.alternatives)
        return tuple(item for item in result if item is not None)


@dataclass(frozen=True)
class WorkAxisOwnership:
    """Proof that one semantic axis is multiplied outside phase-local Work."""

    axis_fact_id: str
    slice_spec: JsonFields
    extent: int | str
    owner: Literal[
        "actor_instances",
        "finite_region",
        "periodic_iteration",
        "persistent_assignment",
        "work_grid",
        "predicate",
        "non_work_mapping",
    ]
    source_fact_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_id("Work ownership axis_fact_id", self.axis_fact_id)
        object.__setattr__(
            self,
            "slice_spec",
            _freeze_fields("Work ownership slice_spec", self.slice_spec),
        )
        if type(self.extent) is int and self.extent <= 0:
            raise ValueError("Work ownership extent must be positive")
        if type(self.extent) not in {int, str} or not self.extent:
            raise TypeError("Work ownership extent must be a positive int or symbol")
        _require_choice(
            "Work ownership owner",
            self.owner,
            (
                "actor_instances",
                "finite_region",
                "periodic_iteration",
                "persistent_assignment",
                "work_grid",
                "predicate",
                "non_work_mapping",
            ),
        )
        _require_unique(
            "Work ownership source_fact_ids", self.source_fact_ids, nonempty=True
        )


@dataclass(frozen=True)
class WorkDomainOwnership:
    """Narrow Stage-3 projection consumed by semantic Work interpretation."""

    axes: tuple[WorkAxisOwnership, ...]

    def __post_init__(self) -> None:
        slices = tuple((item.axis_fact_id, item.slice_spec) for item in self.axes)
        if len(slices) != len(set(slices)):
            raise ValueError("Work ownership axis slices cannot contain duplicates")

    @property
    def lifted_axis_ids(self) -> frozenset[str]:
        return frozenset(
            item.axis_fact_id
            for item in self.axes
            if dict(item.slice_spec).get("kind") == "whole_axis"
        )

    @property
    def partial_axis_ids(self) -> frozenset[str]:
        """Axes with a declared slice that Stage 4 must project or reject."""

        return frozenset(
            item.axis_fact_id
            for item in self.axes
            if dict(item.slice_spec).get("kind") != "whole_axis"
        )


@dataclass(frozen=True)
class PhaseTopologyCostContext:
    """Narrow topology facts permitted in a workload calibration key."""

    phase_id: str
    semantic_threads: int
    pipeline_stages: int | Literal["not_applicable"]
    dependency_pattern: tuple[tuple[Any, ...], ...]
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_official_id("topology cost phase_id", self.phase_id)
        if type(self.semantic_threads) is not int or self.semantic_threads <= 0:
            raise ValueError("semantic_threads must be a positive integer")
        if self.pipeline_stages != "not_applicable" and (
            type(self.pipeline_stages) is not int or self.pipeline_stages <= 0
        ):
            raise ValueError("pipeline_stages must be positive or not_applicable")
        if len(self.dependency_pattern) != len(set(self.dependency_pattern)):
            raise ValueError(
                "topology cost dependency_pattern cannot contain duplicates"
            )
        _require_unique("topology cost evidence_ids", self.evidence_ids)


@dataclass(frozen=True)
class LoweringEvidenceRecord:
    evidence_id: str
    kind: str
    semantic_fact_ids: tuple[str, ...]
    proof: str
    attributes: JsonFields = ()

    def __post_init__(self) -> None:
        _require_id("lowering evidence_id", self.evidence_id)
        _require_id("lowering evidence kind", self.kind)
        _require_unique(
            "lowering evidence semantic_fact_ids", self.semantic_fact_ids, nonempty=True
        )
        _require_id("lowering evidence proof", self.proof)
        object.__setattr__(
            self,
            "attributes",
            _freeze_fields("lowering evidence attributes", self.attributes),
        )


@dataclass(frozen=True)
class LoweringEvidence:
    records: tuple[LoweringEvidenceRecord, ...] = ()

    def __post_init__(self) -> None:
        _require_unique(
            "lowering evidence record IDs",
            tuple(item.evidence_id for item in self.records),
        )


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


_STATIC_READINESS_FLAGS = (
    "phase_partition_complete",
    "dependencies_complete",
    "carries_complete",
    "pipeline_complete",
    "actors_complete",
    "resource_declarations_complete",
    "resource_orders_complete",
    "multiplicity_complete",
    "component_selection_complete",
    "calibration_key_skeleton_complete",
    "context_requirements_complete",
    "production_timing_absent",
)


def _blocker(code: str, message: str, *, category: str = "unsupported") -> Diagnostic:
    return Diagnostic(
        code=code,
        severity="error",
        message=message,
        category=category,
        stage="tilesight_readiness",
        boundary="adapter.lowering.readiness",
    )


def _readiness_closure_issues(facts: ReadinessFacts) -> tuple[str, ...]:
    phases = set(facts.selected_phase_ids)
    issues: list[str] = []
    actor_owners: dict[str, list[str]] = {}
    for actor in facts.actor_assignments:
        for phase in actor.phase_ids:
            actor_owners.setdefault(phase, []).append(actor.actor_id)
    if set(actor_owners) != phases or any(
        len(owners) != 1 for owners in actor_owners.values()
    ):
        issues.append("modeling actors do not cover each selected phase exactly once")
    binding_by_phase = {item.phase_id: item for item in facts.cost_bindings}
    if (
        len(binding_by_phase) != len(facts.cost_bindings)
        or set(binding_by_phase) != phases
    ):
        issues.append(
            "component bindings do not cover each selected phase exactly once"
        )
    requirement_by_phase = {
        item.phase_id: item for item in facts.calibration_requirements
    }
    if (
        len(requirement_by_phase) != len(facts.calibration_requirements)
        or set(requirement_by_phase) != phases
    ):
        issues.append("calibration requirements do not cover selected phases exactly")
    for phase in sorted(set(binding_by_phase) & set(requirement_by_phase)):
        binding = binding_by_phase[phase]
        requirement = requirement_by_phase[phase]
        if (
            requirement.component_id != binding.component_id
            or requirement.calibration_key_fields != binding.calibration_key_fields
            or requirement.logical_resources != binding.logical_resources
            or requirement.context_fields != binding.context_fields
        ):
            issues.append(
                f"calibration requirement disagrees with component for {phase}"
            )
    expected_resources: dict[str, set[str]] = {}
    for binding in facts.cost_bindings:
        for resource in binding.logical_resources:
            expected_resources.setdefault(resource, set()).add(binding.phase_id)
    observed_orders = {item.resource: item for item in facts.resource_orders}
    if len(observed_orders) != len(facts.resource_orders) or (
        set(observed_orders) != set(expected_resources)
    ):
        issues.append("resource-order sequences differ from component resources")
    for resource in sorted(set(observed_orders) & set(expected_resources)):
        order = observed_orders[resource].phase_ids
        if len(order) != len(set(order)) or set(order) != expected_resources[resource]:
            issues.append(f"resource order {resource} does not exactly cover its users")
    summary = facts.non_executable_summary
    if summary is not None:
        if summary.phase_count != len(facts.selected_phase_ids):
            issues.append("summary phase count differs from selected phase IDs")
        if summary.actor_count != len(facts.actor_assignments):
            issues.append("summary actor count differs from actor assignments")
        if summary.dependency_count != len(facts.dependency_ids):
            issues.append("summary dependency count differs from dependency IDs")
        if summary.carry_count != len(facts.carry_ids):
            issues.append("summary carry count differs from carry IDs")
        if summary.pipeline_buffer_count != len(facts.pipeline_buffer_ids):
            issues.append("summary pipeline count differs from pipeline IDs")
        if summary.resource_sequence_count != len(facts.resource_orders):
            issues.append("summary resource count differs from resource orders")
        if summary.multiplicity_entry_count != len(facts.multiplicity_entry_ids):
            issues.append("summary multiplicity count differs from multiplicity IDs")
    return tuple(issues)


def _static_closure_receipt(facts: ReadinessFacts) -> StaticClosureReceipt:
    summary = facts.non_executable_summary
    if summary is None:  # pragma: no cover - guarded by readiness
        raise ValueError("static closure receipt requires a summary")
    actor_coverage = tuple(
        sorted(
            (
                (
                    item.actor_id,
                    item.role,
                    item.phase_ids,
                    item.sequence,
                    item.execution_scope,
                )
                for item in facts.actor_assignments
            ),
            key=lambda item: item[0],
        )
    )
    binding_by_phase = {item.phase_id: item for item in facts.cost_bindings}
    component_coverage = tuple(
        (
            item.phase_id,
            item.component_id,
            item.accepted_work_schema,
            item.logical_resources,
            item.calibration_key_fields,
            item.context_fields,
            item.conflict_policy,
            item.composition_policy,
        )
        for item in (binding_by_phase[phase] for phase in facts.selected_phase_ids)
    )
    resource_order_coverage = tuple(
        sorted(
            (
                (item.resource, item.phase_ids, item.evidence_ids)
                for item in facts.resource_orders
            ),
            key=lambda item: item[0],
        )
    )
    payload = (
        "semantic-lowering-closure/v1",
        facts.selected_phase_ids,
        actor_coverage,
        component_coverage,
        resource_order_coverage,
        tuple(sorted(facts.dependency_ids)),
        tuple(sorted(facts.carry_ids)),
        tuple(sorted(facts.pipeline_buffer_ids)),
        tuple(sorted(facts.multiplicity_entry_ids)),
        summary.structure_fingerprint,
    )
    return StaticClosureReceipt(
        schema_version="semantic-lowering-closure/v1",
        selected_phase_ids=facts.selected_phase_ids,
        actor_coverage=actor_coverage,
        component_coverage=component_coverage,
        resource_order_coverage=resource_order_coverage,
        dependency_ids=tuple(sorted(facts.dependency_ids)),
        carry_ids=tuple(sorted(facts.carry_ids)),
        pipeline_buffer_ids=tuple(sorted(facts.pipeline_buffer_ids)),
        multiplicity_entry_ids=tuple(sorted(facts.multiplicity_entry_ids)),
        actor_count=len(facts.actor_assignments),
        dependency_count=len(facts.dependency_ids),
        carry_count=len(facts.carry_ids),
        pipeline_buffer_count=len(facts.pipeline_buffer_ids),
        resource_sequence_count=len(facts.resource_orders),
        multiplicity_entry_count=len(facts.multiplicity_entry_ids),
        structure_fingerprint=summary.structure_fingerprint,
        closure_digest=_closure_digest(payload),
    )


def validate_tilesight_readiness(
    *, request_id: str, facts: ReadinessFacts
) -> TileSightReadinessReport:
    """Derive readiness without consulting calibration payloads or Timing."""

    blockers = list(facts.blockers)
    failed = (
        "failed" in {facts.semantic_status, facts.work_status, facts.topology_status}
        or facts.static_assembly_status == "failed"
        or facts.official_probe_status == "failed"
    )
    if facts.semantic_status != "complete":
        blockers.append(
            _blocker("DAG_READINESS_SEMANTIC", "semantic facts are incomplete")
        )
    if facts.work_status != "complete":
        blockers.append(
            _blocker("DAG_READINESS_WORK", "Work interpretation is incomplete")
        )
    if facts.topology_status != "complete":
        blockers.append(_blocker("DAG_READINESS_TOPOLOGY", "topology is incomplete"))
    closure_issues = _readiness_closure_issues(facts)
    if closure_issues:
        failed = True
        blockers.extend(
            _blocker("DAG_READINESS_CLOSURE", issue, category="internal")
            for issue in closure_issues
        )
    for name in _STATIC_READINESS_FLAGS:
        if not getattr(facts, name):
            blockers.append(_blocker("DAG_READINESS_STATIC_FIELD", f"{name} is false"))
    template = facts.request_template
    if template is None:
        blockers.append(
            _blocker("DAG_READINESS_REQUEST", "request template is missing")
        )
    else:
        if template.launch_binding is None:
            blockers.append(
                _blocker("DAG_READINESS_LAUNCH", "launch binding is missing")
            )
        else:
            blockers.extend(
                _blocker("DAG_READINESS_LAUNCH", f"launch.{name} is missing")
                for name in template.launch_binding.missing_required_fields()
            )
            blockers.extend(
                _blocker("DAG_READINESS_LAUNCH", issue)
                for issue in template.launch_binding.provenance_issues(template.scope)
            )
            if any(
                type(extent) is not int
                for grid in (
                    template.launch_binding.work_grid,
                    template.launch_binding.physical_grid,
                )
                if grid is not None
                for extent in grid
            ):
                blockers.append(
                    _blocker(
                        "DAG_READINESS_LAUNCH",
                        "official lowering requires concrete launch grids",
                    )
                )
        if template.scope == "full_native":
            if template.native_execution is None:
                blockers.append(
                    _blocker(
                        "DAG_READINESS_EXECUTION", "native execution binding is missing"
                    )
                )
            else:
                blockers.extend(
                    _blocker(
                        "DAG_READINESS_EXECUTION",
                        f"native_execution.{name} is missing",
                    )
                    for name in template.native_execution.missing_required_fields(
                        tuple(item.target_path for item in template.calibration_slots)
                    )
                )
                if template.launch_binding is not None:
                    blockers.extend(
                        _blocker("DAG_READINESS_EXECUTION", issue)
                        for issue in template.native_execution.compatibility_issues(
                            template.launch_binding
                        )
                    )
        expected_probe = PROBE_BY_SCOPE[template.scope]
        if facts.static_assembly_status != "passed":
            blockers.append(
                _blocker("DAG_READINESS_ASSEMBLY", "static assembly has not passed")
            )
        if facts.official_probe_status != expected_probe:
            blockers.append(
                _blocker(
                    "DAG_READINESS_PROBE",
                    "scope-specific official probe has not passed",
                )
            )
        if facts.probe_receipt is None:
            blockers.append(_blocker("DAG_READINESS_PROBE", "probe receipt is missing"))
        if facts.non_executable_summary is None:
            blockers.append(
                _blocker("DAG_READINESS_SUMMARY", "non-executable summary is missing")
            )
        expected_regions = (
            template.periodic_region_ids
            if template.scope == "periodic_dag"
            else (template.root_region_id,)
        )
        consistency_issues: list[str] = []
        if request_id != template.request_id:
            consistency_issues.append("validator request_id differs from the request")
        if facts.selected_region_ids != expected_regions:
            consistency_issues.append("selected regions differ from the request")
        if facts.non_executable_summary is not None:
            if facts.non_executable_summary.scope != template.scope:
                consistency_issues.append("summary scope differs from the request")
            if facts.non_executable_summary.selected_region_ids != expected_regions:
                consistency_issues.append("summary regions differ from the request")
        if facts.probe_receipt is not None:
            if facts.probe_receipt.scope != template.scope:
                consistency_issues.append("probe scope differs from the request")
            if facts.non_executable_summary is not None and (
                facts.probe_receipt.structure_fingerprint
                != facts.non_executable_summary.structure_fingerprint
            ):
                consistency_issues.append("probe fingerprint differs from the summary")
            if facts.non_executable_summary is not None and (
                facts.probe_receipt.phase_count
                != facts.non_executable_summary.phase_count
            ):
                consistency_issues.append("probe phase count differs from the summary")
        if consistency_issues:
            failed = True
            blockers.extend(
                _blocker("DAG_READINESS_INTERNAL_MISMATCH", issue, category="internal")
                for issue in consistency_issues
            )
    if not facts.calibration_requirements:
        blockers.append(
            _blocker("DAG_READINESS_COMPONENT", "calibration requirements are missing")
        )

    probe_ran = facts.official_probe_status in set(PROBE_BY_SCOPE.values())
    if blockers and probe_ran:
        blockers.append(
            _blocker(
                "DAG_READINESS_PROBE_PRECONDITION",
                "official probe ran before static readiness was complete",
                category="internal",
            )
        )

    if blockers:
        return TileSightReadinessReport(
            request_id=request_id,
            readiness="failed" if failed else "not_ready",
            request_template=template,
            requested_scope=None if template is None else template.scope,
            selected_region_ids=facts.selected_region_ids,
            static_assembly_status=facts.static_assembly_status,
            official_probe_status=(
                "failed" if facts.official_probe_status == "failed" else "not_run"
            ),
            calibration_requirements=facts.calibration_requirements,
            non_executable_summary=facts.non_executable_summary,
            probe_receipt=None,
            static_closure_receipt=None,
            evidence=facts.evidence,
            blockers=tuple(blockers),
        )
    requirement_by_phase = {
        item.phase_id: item for item in facts.calibration_requirements
    }
    canonical_requirements = tuple(
        requirement_by_phase[phase] for phase in facts.selected_phase_ids
    )
    return TileSightReadinessReport(
        request_id=request_id,
        readiness="complete_except_cost",
        request_template=template,
        requested_scope=template.scope,
        selected_region_ids=facts.selected_region_ids,
        static_assembly_status="passed",
        official_probe_status=PROBE_BY_SCOPE[template.scope],
        calibration_requirements=canonical_requirements,
        non_executable_summary=facts.non_executable_summary,
        probe_receipt=facts.probe_receipt,
        static_closure_receipt=_static_closure_receipt(facts),
        evidence=facts.evidence,
        blockers=(),
    )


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


__all__ = [
    "AccessProjectionSet",
    "ActorAssignment",
    "AnalysisIncompleteError",
    "CalibrationBinding",
    "CalibrationRequirement",
    "CalibrationSlot",
    "CostBindingDescriptor",
    "DimensionProvenance",
    "FieldProvenance",
    "InterpretedWork",
    "LaunchModelBinding",
    "LaunchTopologyBinding",
    "LogicalWorkSpec",
    "LoweringEvidence",
    "LoweringEvidenceRecord",
    "LoweringRequest",
    "LoweringRequestTemplate",
    "MultiplicityLedger",
    "MultiplicityLedgerEntry",
    "MultiplicityMirror",
    "NativeExecutionBinding",
    "NonExecutableIRSummary",
    "NumericScope",
    "PhaseTopologyCostContext",
    "PhaseWorkProjection",
    "PipelineReleaseBinding",
    "PipelineReleaseRequirement",
    "ReadinessFacts",
    "ResidentFixedOrderBinding",
    "ResidentScheduleBinding",
    "ResourceOrderBinding",
    "ResultDecision",
    "ResultObservations",
    "SearchConfigBinding",
    "SemanticAnalysisReport",
    "SmallTileLatencyBinding",
    "StaticClosureReceipt",
    "StructuralProbeReceipt",
    "SynchronizationWork",
    "TileSightReadinessReport",
    "TileSightReadinessSuite",
    "TopologySummary",
    "WorkAxisOwnership",
    "WorkDomainOwnership",
    "WorkEvidence",
    "WorkFacet",
    "derive_result_state",
    "join_status",
    "replace_readiness_fact",
    "strict_result",
    "validate_tilesight_readiness",
]
