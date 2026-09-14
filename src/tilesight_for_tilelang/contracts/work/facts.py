"""Canonical facts contracts for semantic work and model input."""
from __future__ import annotations

from collections.abc import Iterable, Mapping

from dataclasses import dataclass, replace

from hashlib import sha256

from math import isfinite

from types import MappingProxyType

from typing import Any, Literal

from .policies import ERROR_CODES, PROBE_BY_SCOPE, RESULT_AXES

from ..core import Diagnostic
from .valid_region import CopyValidRegion

from .common import LoweringScope, NumericScope, ReadinessState, SemanticStatus, WorkStatus, TopologyStatus, LaunchStatus, CostStatus, ExecutionStatus, WorkFamily, JsonFields, _require_id, _require_official_id, _require_choice, _require_unique, _freeze_json, _freeze_fields, _field_keys, _STATIC_READINESS_FLAGS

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
    proof_kind: Literal["exact", "approximate", "symbolic", "opaque", "unsupported"]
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
    unresolved. Byte counts are resolved accounting quantities; typed-copy
    boundary approximations are explicit in valid_regions. Scope is the single source for access-service closure; the
    convenience ``has_global_access`` property is derived from it.
    """

    access_scopes: tuple[str, ...]
    read_bytes: int | None
    write_bytes: int | None
    access_footprints: tuple[tuple[str, str, str, int], ...] = ()
    unproved_access_ids: tuple[str, ...] = ()
    valid_regions: tuple[CopyValidRegion, ...] = ()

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
                    "complete access facet requires resolved byte projections"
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
            if (facet.facet == "access" and facet.status == "complete"
                    and any(item.status == "approximate" for item in facet.value.valid_regions)):
                expected_proof = "approximate"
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
