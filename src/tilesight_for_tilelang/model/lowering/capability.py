"""V2 capability and result-state contracts for the TileSight lowering path.

This module is deliberately data-only.  It does not import TileLang, TVM,
TileSight, a calibration payload, or a live backend artifact.  Stage A uses it
to make raw diagnostics, modeled service, readiness, and the final decision
share one request-scoped source of truth.  Numeric assembly remains disabled
until the later planning/service stages can provide a valid planning token.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from enum import Enum
from typing import Any, Literal

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.coverage_contracts import CompiledKernelKey, LoweringRequestKey
from tilesight_for_tilelang.dag_lowering_contract import ERROR_CODES
from tilesight_for_tilelang.contracts.core import Diagnostic
from tilesight_for_tilelang.contracts.work import LogicalWorkSpec, TileSightReadinessReport

CAPABILITY_SCHEMA_VERSION = "tilesight-capability/v2"
RESULT_DECISION_SCHEMA_VERSION = "tilesight-result-decision/v2"
DEMAND_PROJECTOR_ID = "tilelang.scope-side-service-demand"
DEMAND_PROJECTOR_VERSION = "1"
DIAGNOSTIC_RESOLUTION_CATALOG_VERSION = "1"
READINESS_PROJECTOR_ID = "tilelang.readiness-envelope"
READINESS_PROJECTOR_VERSION = "2"
ARTIFACT_CONTEXT_PROJECTOR_ID = "tilelang.official-artifact-context"
ARTIFACT_CONTEXT_PROJECTOR_VERSION = "1"
LIVE_STRUCTURE_PROJECTOR_ID = "tilesight.live-structure"
LIVE_STRUCTURE_PROJECTOR_VERSION = "2"

_DIGEST_LENGTH = 64


def _wire(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Diagnostic):
        return _diagnostic_payload(value)
    if isinstance(value, Mapping):
        return {
            str(key): _wire(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if hasattr(value, "__dataclass_fields__"):
        return _wire(asdict(value))
    if type(value) in {set, frozenset}:
        return sorted((_wire(item) for item in value), key=repr)
    if type(value) in {tuple, list}:
        return [_wire(item) for item in value]
    return value


def _diagnostic_payload(value: Diagnostic) -> dict[str, Any]:
    return {
        "code": value.code,
        "severity": value.severity,
        "message": value.message,
        "source_path": value.source_path,
        "details": _wire(value.details),
        "category": value.category,
        "stage": value.stage,
        "suggestion": value.suggestion,
        "boundary": value.boundary,
    }


def _digest(value: Any) -> str:
    return content_digest(_wire(value))


def _structural_wire(value: Any, *, _stack: frozenset[int] = frozenset()) -> Any:
    """Deterministically project live TileSight IR without repr or object identity."""

    if value is None or type(value) in {str, int, float, bool}:
        return value
    if isinstance(value, Enum):
        return {
            "$enum": f"{type(value).__module__}.{type(value).__qualname__}",
            "value": _structural_wire(value.value, _stack=_stack),
        }
    identity = id(value)
    if identity in _stack:
        raise ValueError("official live structure contains a cycle")
    nested = _stack | {identity}
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise TypeError("official live structure mappings require string keys")
        return {
            "$map": tuple(
                (key, _structural_wire(child, _stack=nested))
                for key, child in sorted(value.items())
            )
        }
    if type(value) in {tuple, list}:
        return tuple(_structural_wire(child, _stack=nested) for child in value)
    if type(value) in {set, frozenset}:
        children = tuple(_structural_wire(child, _stack=nested) for child in value)
        return {"$set": tuple(sorted(children, key=_digest))}
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "$dataclass": f"{type(value).__module__}.{type(value).__qualname__}",
            "fields": tuple(
                (
                    item.name,
                    _structural_wire(getattr(value, item.name), _stack=nested),
                )
                for item in fields(value)
            ),
        }
    raise TypeError(
        "official live structure contains unsupported value "
        f"{type(value).__module__}.{type(value).__qualname__}"
    )


def _typed_live_digest(value: Any, expected_type: type[Any]) -> str:
    observed = f"{type(value).__module__}.{type(value).__qualname__}"
    expected = f"{expected_type.__module__}.{expected_type.__qualname__}"
    if type(value) is not expected_type:
        raise TypeError(f"official live object must be {expected}, got {observed}")
    return _digest(
        {
            "projector_id": LIVE_STRUCTURE_PROJECTOR_ID,
            "projector_version": LIVE_STRUCTURE_PROJECTOR_VERSION,
            "root_type": observed,
            "structure": _structural_wire(value),
        }
    )


def _typed_live_digest_one_of(value: Any, expected_types: tuple[type[Any], ...]) -> str:
    observed = f"{type(value).__module__}.{type(value).__qualname__}"
    expected_names = tuple(
        f"{item.__module__}.{item.__qualname__}" for item in expected_types
    )
    if all(type(value) is not item for item in expected_types):
        raise TypeError(
            "official live object has unsupported type "
            f"{observed}; expected one of {sorted(expected_names)}"
        )
    return _digest(
        {
            "projector_id": LIVE_STRUCTURE_PROJECTOR_ID,
            "projector_version": LIVE_STRUCTURE_PROJECTOR_VERSION,
            "root_type": observed,
            "structure": _structural_wire(value),
        }
    )


def _require_text(label: str, value: str) -> None:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{label} must be a non-empty normalized string")


def _require_digest(label: str, value: str) -> None:
    if (
        type(value) is not str
        or len(value) != _DIGEST_LENGTH
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")


def _require_unique(
    label: str, values: tuple[str, ...], *, nonempty: bool = False
) -> None:
    if nonempty and not values:
        raise ValueError(f"{label} cannot be empty")
    if any(type(value) is not str or not value for value in values):
        raise TypeError(f"{label} must contain non-empty strings")
    if len(values) != len(set(values)):
        raise ValueError(f"{label} cannot contain duplicates")


def _require_choice(label: str, value: str, choices: Iterable[str]) -> None:
    if value not in choices:
        raise ValueError(f"unknown {label}: {value!r}")


@dataclass(frozen=True)
class SymbolicExpr:
    """Canonical, non-evaluated symbolic expression retained for audit."""

    operator: Literal["symbol", "add", "mul", "ceildiv", "max", "min"]
    operands: tuple[int | str | SymbolicExpr, ...]

    def __post_init__(self) -> None:
        _require_choice(
            "symbolic operator",
            self.operator,
            ("symbol", "add", "mul", "ceildiv", "max", "min"),
        )
        if not self.operands:
            raise ValueError("symbolic expression requires operands")
        for operand in self.operands:
            if type(operand) is int:
                if operand < 0:
                    raise ValueError("symbolic integer operands must be non-negative")
            elif type(operand) is str:
                _require_text("symbolic name", operand)
            elif not isinstance(operand, SymbolicExpr):
                raise TypeError(
                    "symbolic operands must be ints, names, or SymbolicExpr"
                )
        if self.operator == "symbol" and (
            len(self.operands) != 1 or type(self.operands[0]) is not str
        ):
            raise ValueError("symbol expressions require exactly one name")

    @property
    def digest(self) -> str:
        return _digest({"schema_version": "symbolic-expr/v1", **asdict(self)})


@dataclass(frozen=True)
class GuardStep:
    control_fact_id: str
    arm_id: str
    predicate_outcome: Literal["true", "false", "case"]

    def __post_init__(self) -> None:
        _require_text("control_fact_id", self.control_fact_id)
        _require_text("arm_id", self.arm_id)
        _require_choice(
            "predicate outcome", self.predicate_outcome, ("true", "false", "case")
        )


@dataclass(frozen=True)
class AlternativeOccurrenceKey:
    kernel: CompiledKernelKey
    operation_id: str
    guard_path: tuple[GuardStep, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.kernel, CompiledKernelKey):
            raise TypeError("alternative occurrence requires a compiled kernel")
        _require_text("operation_id", self.operation_id)
        if any(not isinstance(item, GuardStep) for item in self.guard_path):
            raise TypeError("guard_path must contain GuardStep values")
        control_ids = tuple(item.control_fact_id for item in self.guard_path)
        if len(control_ids) != len(set(control_ids)):
            raise ValueError("guard_path cannot repeat one control fact")

    @property
    def digest(self) -> str:
        return _digest({"schema_version": "alternative-occurrence/v1", **asdict(self)})


@dataclass(frozen=True)
class GuardedAccessOccurrenceKey:
    kernel: CompiledKernelKey
    semantic_access_id: str
    alternative_key: AlternativeOccurrenceKey

    def __post_init__(self) -> None:
        if not isinstance(self.kernel, CompiledKernelKey):
            raise TypeError("guarded access requires a compiled kernel")
        if self.alternative_key.kernel != self.kernel:
            raise ValueError("guarded access and alternative have different owners")
        _require_text("semantic_access_id", self.semantic_access_id)

    @property
    def digest(self) -> str:
        return _digest(
            {"schema_version": "guarded-access-occurrence/v1", **asdict(self)}
        )


@dataclass(frozen=True)
class ServiceDemandKey:
    access_key: GuardedAccessOccurrenceKey
    scope_side_id: str
    direction: Literal["read", "write"]
    side_ordinal: int

    def __post_init__(self) -> None:
        if not isinstance(self.access_key, GuardedAccessOccurrenceKey):
            raise TypeError("service demand requires a guarded access key")
        _require_text("scope_side_id", self.scope_side_id)
        _require_choice("service direction", self.direction, ("read", "write"))
        if type(self.side_ordinal) is not int or self.side_ordinal < 0:
            raise ValueError("side_ordinal must be a non-negative integer")

    @property
    def digest(self) -> str:
        return _digest({"schema_version": "service-demand-key/v1", **asdict(self)})


@dataclass(frozen=True)
class AccessDemandMembership:
    """Canonical relation between one semantic access and all of its demands."""

    access_key: GuardedAccessOccurrenceKey
    raw_access_digest: str
    demand_keys: tuple[ServiceDemandKey, ...]
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_digest("raw access digest", self.raw_access_digest)
        if not self.demand_keys:
            raise ValueError("an access membership requires at least one demand")
        if any(item.access_key != self.access_key for item in self.demand_keys):
            raise ValueError("access membership contains a demand for another access")
        _require_unique(
            "access membership demand keys",
            tuple(item.digest for item in self.demand_keys),
        )
        _require_unique(
            "access membership evidence IDs", self.evidence_ids, nonempty=True
        )

    @property
    def digest(self) -> str:
        return _digest(
            {"schema_version": "access-demand-membership/v1", **asdict(self)}
        )


_MEMBERSHIP_AXES = (
    "semantic",
    "work",
    "service",
    "topology",
    "launch",
    "cost",
    "execution",
)


@dataclass(frozen=True)
class RequestMembershipLedger:
    """Complete, request-owned universe consumed by capability and preflight.

    The digest is derived, never supplied.  This prevents a caller from deleting
    one access/demand or moving an axis observation to another request while
    retaining a plausible-looking outer SHA-256 value.
    """

    request_key: LoweringRequestKey
    projector_id: str
    projector_version: str
    root_subject_ids: tuple[str, ...]
    phase_occurrence_ids: tuple[str, ...]
    call_occurrence_ids: tuple[str, ...]
    access_memberships: tuple[AccessDemandMembership, ...]
    diagnostic_occurrence_ids: tuple[str, ...]
    axis_occurrence_ids: tuple[tuple[str, tuple[str, ...]], ...]
    static_structure_digest: str
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.request_key, LoweringRequestKey):
            raise TypeError("membership ledger requires a LoweringRequestKey")
        _require_text("membership projector ID", self.projector_id)
        _require_text("membership projector version", self.projector_version)
        for label in (
            "root_subject_ids",
            "phase_occurrence_ids",
            "call_occurrence_ids",
            "diagnostic_occurrence_ids",
        ):
            _require_unique(label, getattr(self, label))
        _require_unique("membership evidence IDs", self.evidence_ids, nonempty=True)
        _require_digest(
            "membership static structure digest", self.static_structure_digest
        )
        access_ids = tuple(item.access_key.digest for item in self.access_memberships)
        _require_unique("membership access universe", access_ids)
        if any(
            item.access_key.kernel != self.request_key.kernel
            for item in self.access_memberships
        ):
            raise ValueError("membership access belongs to another request kernel")
        axes = tuple(item[0] for item in self.axis_occurrence_ids)
        if axes != _MEMBERSHIP_AXES:
            raise ValueError("membership axes must use the canonical seven-axis order")
        all_axis_ids: list[str] = []
        for axis, occurrence_ids in self.axis_occurrence_ids:
            _require_unique(
                f"{axis} membership occurrences", occurrence_ids, nonempty=True
            )
            all_axis_ids.extend(occurrence_ids)
        _require_unique("cross-axis membership occurrences", tuple(all_axis_ids))

    @property
    def demand_keys(self) -> tuple[ServiceDemandKey, ...]:
        return tuple(
            demand
            for membership in self.access_memberships
            for demand in membership.demand_keys
        )

    @property
    def axis_map(self) -> dict[str, tuple[str, ...]]:
        return dict(self.axis_occurrence_ids)

    @property
    def digest(self) -> str:
        return _digest(
            {"schema_version": "request-membership-ledger/v1", **asdict(self)}
        )


@dataclass(frozen=True)
class PlanningTokenReceipt:
    """Typed proof that one planner covered the exact request demand universe."""

    request_key: LoweringRequestKey
    descriptor_snapshot_digest: str
    component_registry_digest: str
    prerequisite_digest: str
    demand_membership_digest: str
    planner_id: str
    planner_version: str
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.request_key, LoweringRequestKey):
            raise TypeError("planning receipt requires a LoweringRequestKey")
        for label in (
            "descriptor_snapshot_digest",
            "component_registry_digest",
            "prerequisite_digest",
            "demand_membership_digest",
        ):
            _require_digest(label, getattr(self, label))
        _require_text("planner ID", self.planner_id)
        _require_text("planner version", self.planner_version)
        _require_unique(
            "planning receipt evidence IDs", self.evidence_ids, nonempty=True
        )

    @property
    def digest(self) -> str:
        return _digest({"schema_version": "planning-token-receipt/v1", **asdict(self)})


@dataclass(frozen=True)
class PlanningAuthoritySnapshot:
    """The exact current P/C authority against which receipts are validated."""

    descriptor_snapshot_digest: str
    component_registry_digest: str
    prerequisite_digest: str
    authority_id: str
    authority_version: str
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        for label in (
            "descriptor_snapshot_digest",
            "component_registry_digest",
            "prerequisite_digest",
        ):
            _require_digest(label, getattr(self, label))
        _require_text("planning authority ID", self.authority_id)
        _require_text("planning authority version", self.authority_version)
        _require_unique(
            "planning authority evidence IDs", self.evidence_ids, nonempty=True
        )

    @property
    def digest(self) -> str:
        return _digest(
            {"schema_version": "planning-authority-snapshot/v1", **asdict(self)}
        )


# Stage A deliberately has no active Stage-P/C planning authority. A receipt
# supplied together with a caller-constructed snapshot is not authority: both
# values could have been forged by the same caller. Stage P/C must replace this
# closed state with a registry-owned digest before any receipt is consumable.
ACTIVE_PLANNING_AUTHORITY_DIGEST: str | None = None


_RESOURCE_BY_SCOPE_DIRECTION = {
    ("global", "read"): "hbm_read",
    ("global", "write"): "hbm_write",
    ("shared", "read"): "smem_read",
    ("shared", "write"): "smem_write",
    ("fragment", "read"): "fragment_read",
    ("fragment", "write"): "fragment_write",
    ("local", "read"): "local_read",
    ("local", "write"): "local_write",
    ("scalar_state", "read"): "scalar_state_read",
    ("scalar_state", "write"): "scalar_state_write",
    ("unknown", "read"): "unresolved",
    ("unknown", "write"): "unresolved",
}
SCOPE_SIDE_CLASSIFICATION_TABLE_DIGEST = _digest(
    {
        "schema_version": "scope-side-service-classification/v1",
        "entries": tuple(
            (scope, direction, resource)
            for (scope, direction), resource in sorted(
                _RESOURCE_BY_SCOPE_DIRECTION.items()
            )
        ),
    }
)


@dataclass(frozen=True)
class AccessServiceView:
    access_key: GuardedAccessOccurrenceKey
    demand_key: ServiceDemandKey
    direction: Literal["read", "write"]
    side_role: Literal["source", "target", "value"]
    side_scope: Literal[
        "global", "shared", "fragment", "local", "scalar_state", "unknown"
    ]
    source_scope: str | None
    target_scope: str | None
    logical_elements: int | SymbolicExpr | None
    logical_bytes: int | SymbolicExpr | None
    request_status: Literal["complete", "symbolic", "unresolved"]
    service_resource: Literal[
        "hbm_read",
        "hbm_write",
        "smem_read",
        "smem_write",
        "fragment_read",
        "fragment_write",
        "local_read",
        "local_write",
        "scalar_state_read",
        "scalar_state_write",
        "unresolved",
    ]
    transport: Literal[
        "tma",
        "cp_async",
        "vector_ldst",
        "scalar_ldst",
        "intra_actor",
        "not_applicable",
        "unresolved",
    ]
    address_mapping: Literal["proved_injective", "proved_many_to_one", "unresolved"]
    service_assumption: Literal[
        "exact_logical_request",
        "ideal_coalesced",
        "ideal_bank_conflict_free",
        "component_internal",
        "unresolved",
    ]
    assumption_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    classification_table_digest: str = SCOPE_SIDE_CLASSIFICATION_TABLE_DIGEST

    def __post_init__(self) -> None:
        if self.access_key != self.demand_key.access_key:
            raise ValueError("service view and demand have different access keys")
        if self.direction != self.demand_key.direction:
            raise ValueError("service view and demand have different directions")
        _require_choice("side role", self.side_role, ("source", "target", "value"))
        _require_choice(
            "side scope",
            self.side_scope,
            ("global", "shared", "fragment", "local", "scalar_state", "unknown"),
        )
        expected_resource = _RESOURCE_BY_SCOPE_DIRECTION[
            (self.side_scope, self.direction)
        ]
        if self.service_resource != expected_resource:
            raise ValueError("service resource differs from the scope-side table")
        _require_digest("classification table digest", self.classification_table_digest)
        if self.classification_table_digest != SCOPE_SIDE_CLASSIFICATION_TABLE_DIGEST:
            raise ValueError("service view uses a foreign classification table")
        _require_choice(
            "request status",
            self.request_status,
            ("complete", "symbolic", "unresolved"),
        )
        for label, value in (
            ("logical_elements", self.logical_elements),
            ("logical_bytes", self.logical_bytes),
        ):
            if (
                value is not None
                and not isinstance(value, SymbolicExpr)
                and (type(value) is not int or value < 0)
            ):
                raise TypeError(f"{label} must be non-negative, symbolic, or None")
        if self.request_status == "complete" and (
            type(self.logical_bytes) is not int or self.side_scope == "unknown"
        ):
            raise ValueError(
                "complete service request requires concrete bytes and scope"
            )
        if self.request_status == "symbolic" and not (
            isinstance(self.logical_bytes, SymbolicExpr)
            or isinstance(self.logical_elements, SymbolicExpr)
        ):
            raise ValueError("symbolic service request must retain a symbolic amount")
        if self.request_status == "unresolved" and self.logical_bytes is not None:
            raise ValueError("unresolved service request cannot claim logical bytes")
        if self.side_scope == "global":
            if self.transport in {"vector_ldst", "scalar_ldst"}:
                expected_assumption = "ideal_coalesced"
            elif self.transport in {"tma", "cp_async"}:
                expected_assumption = "exact_logical_request"
            else:
                raise ValueError(
                    "global service requires typed LD/ST or transfer transport"
                )
        elif self.side_scope == "shared":
            if self.transport in {"vector_ldst", "scalar_ldst"}:
                expected_assumption = "ideal_bank_conflict_free"
            elif self.transport in {"tma", "cp_async"}:
                expected_assumption = "exact_logical_request"
            else:
                raise ValueError(
                    "shared service requires typed LD/ST or transfer transport"
                )
        elif self.side_scope in {"fragment", "local", "scalar_state"}:
            if self.transport not in {"intra_actor", "not_applicable"}:
                raise ValueError("internal service cannot use external transport")
            expected_assumption = "component_internal"
        else:
            if not (
                self.transport == "unresolved"
                and self.service_assumption == "unresolved"
                and self.service_resource == "unresolved"
            ):
                raise ValueError("unknown service side must remain unresolved")
            expected_assumption = "unresolved"
        if self.service_assumption != expected_assumption:
            raise ValueError("service assumption disagrees with transport/scope")
        if self.transport in {"tma", "cp_async"} and not (
            (self.side_role == "source" and self.direction == "read")
            or (self.side_role == "target" and self.direction == "write")
        ):
            raise ValueError("typed transfer transport uses an invalid role/direction")
        _require_unique(
            "service assumption IDs",
            self.assumption_ids,
            nonempty=self.service_assumption != "unresolved",
        )
        _require_unique("service evidence IDs", self.evidence_ids, nonempty=True)

    @property
    def digest(self) -> str:
        return _digest({"schema_version": "access-service-view/v1", **asdict(self)})


@dataclass(frozen=True)
class ModeledServiceAlternative:
    alternative_key: AlternativeOccurrenceKey
    demands: tuple[AccessServiceView, ...]
    service_work: LogicalWorkSpec
    service_work_digest: str

    def __post_init__(self) -> None:
        if not self.demands:
            raise ValueError("modeled service alternative requires service demands")
        demand_ids = tuple(item.demand_key.digest for item in self.demands)
        _require_unique("modeled service demand keys", demand_ids, nonempty=True)
        if any(
            item.access_key.alternative_key != self.alternative_key
            for item in self.demands
        ):
            raise ValueError("modeled service demand belongs to another alternative")
        if not isinstance(self.service_work, LogicalWorkSpec):
            raise TypeError("modeled service alternative requires LogicalWorkSpec")
        _require_digest("modeled service Work digest", self.service_work_digest)
        if self.service_work_digest != _digest(self.service_work):
            raise ValueError("modeled service Work digest is stale")


@dataclass(frozen=True)
class GuardedModeledServiceProjection:
    service_group_id: str
    placement: Literal["origin_phase", "synthetic_member"]
    composition: Literal["single_resource", "coupled_transfer"]
    required_resource_sides: tuple[tuple[str, str], ...]
    coupling_validity_id: str | None
    coupling_validity_version: str | None
    alternatives: tuple[ModeledServiceAlternative, ...]
    canonical_service_work: LogicalWorkSpec
    canonical_service_work_digest: str
    planning_token_digest: str
    aggregation_policy_id: str
    startup_policy_id: str

    def __post_init__(self) -> None:
        _require_text("service group ID", self.service_group_id)
        _require_choice(
            "service placement", self.placement, ("origin_phase", "synthetic_member")
        )
        _require_choice(
            "service composition",
            self.composition,
            ("single_resource", "coupled_transfer"),
        )
        if not self.required_resource_sides:
            raise ValueError("service projection requires resource sides")
        if len(self.required_resource_sides) != len(set(self.required_resource_sides)):
            raise ValueError("service projection contains duplicate resource sides")
        if self.composition == "coupled_transfer":
            if not self.coupling_validity_id or not self.coupling_validity_version:
                raise ValueError("coupled transfer requires a validity contract")
        elif (
            self.coupling_validity_id is not None
            or self.coupling_validity_version is not None
        ):
            raise ValueError("single-resource service cannot claim coupling validity")
        if not self.alternatives:
            raise ValueError("service projection requires guarded alternatives")
        alternative_ids = tuple(
            item.alternative_key.digest for item in self.alternatives
        )
        _require_unique("service alternative keys", alternative_ids, nonempty=True)
        if not isinstance(self.canonical_service_work, LogicalWorkSpec):
            raise TypeError("service projection requires canonical LogicalWorkSpec")
        _require_digest(
            "canonical service Work digest", self.canonical_service_work_digest
        )
        if self.canonical_service_work_digest != _digest(self.canonical_service_work):
            raise ValueError("canonical service Work digest is stale")
        if any(
            item.service_work != self.canonical_service_work
            for item in self.alternatives
        ):
            raise ValueError(
                "guarded service alternatives are not canonically equivalent"
            )
        _require_digest("service planning token digest", self.planning_token_digest)
        _require_text("aggregation policy ID", self.aggregation_policy_id)
        _require_text("startup policy ID", self.startup_policy_id)


@dataclass(frozen=True)
class ModeledServiceFacet:
    status: Literal["complete", "symbolic", "unsupported", "failed"]
    request: tuple[AccessServiceView, ...]
    value: GuardedModeledServiceProjection | None
    evidence_ids: tuple[str, ...]
    diagnostics: tuple[Diagnostic, ...]

    def __post_init__(self) -> None:
        _require_choice(
            "modeled service facet status",
            self.status,
            ("complete", "symbolic", "unsupported", "failed"),
        )
        if not self.request:
            raise ValueError("modeled service facet must retain its request")
        demand_ids = tuple(item.demand_key.digest for item in self.request)
        _require_unique("modeled service facet demand keys", demand_ids, nonempty=True)
        _require_unique(
            "modeled service facet evidence IDs", self.evidence_ids, nonempty=True
        )
        if any(not isinstance(item, Diagnostic) for item in self.diagnostics):
            raise TypeError("modeled service diagnostics must be Diagnostic values")
        if self.status == "complete":
            if self.value is None:
                raise ValueError("complete modeled service facet requires a projection")
            projected = {
                demand.demand_key.digest
                for alternative in self.value.alternatives
                for demand in alternative.demands
            }
            if projected != set(demand_ids):
                raise ValueError("modeled service projection differs from its request")
            if any(item.request_status != "complete" for item in self.request):
                raise ValueError(
                    "complete modeled service facet has non-concrete request"
                )
        elif self.value is not None:
            raise ValueError(
                "incomplete modeled service facet cannot carry a projection"
            )
        if (
            self.status in {"symbolic", "unsupported", "failed"}
            and not self.diagnostics
        ):
            raise ValueError("incomplete modeled service facet requires diagnostics")


@dataclass(frozen=True)
class DiagnosticOccurrence:
    occurrence_id: str
    kernel: CompiledKernelKey
    owner_axis: Literal[
        "semantic",
        "work",
        "service",
        "topology",
        "launch",
        "cost",
        "execution",
        "fidelity",
        "unknown",
    ]
    diagnostic: Diagnostic
    origin_operation_ids: tuple[str, ...]
    origin_phase_ids: tuple[str, ...]
    subject_access_keys: tuple[GuardedAccessOccurrenceKey, ...]
    subject_effect_ids: tuple[str, ...]
    subject_topology_occurrence_ids: tuple[str, ...]
    subject_launch_ids: tuple[str, ...]
    subject_component_ids: tuple[str, ...]
    subject_cost_ids: tuple[str, ...]
    subject_execution_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.kernel, CompiledKernelKey):
            raise TypeError("diagnostic occurrence requires a compiled kernel")
        if not isinstance(self.diagnostic, Diagnostic):
            raise TypeError("diagnostic occurrence requires a Diagnostic")
        for access in self.subject_access_keys:
            if access.kernel != self.kernel:
                raise ValueError("diagnostic subject belongs to another kernel")
        for label in (
            "origin_operation_ids",
            "origin_phase_ids",
            "subject_effect_ids",
            "subject_topology_occurrence_ids",
            "subject_launch_ids",
            "subject_component_ids",
            "subject_cost_ids",
            "subject_execution_ids",
        ):
            _require_unique(label, getattr(self, label))
        _require_unique("diagnostic evidence IDs", self.evidence_ids, nonempty=True)
        if self.owner_axis == "unknown":
            pass
        elif self.owner_axis in {"semantic", "work", "service", "fidelity"}:
            if not (self.subject_access_keys or self.subject_effect_ids):
                raise ValueError(
                    "semantic/work/service diagnostic lacks a typed subject"
                )
        elif self.owner_axis == "topology" and not self.subject_topology_occurrence_ids:
            raise ValueError("topology diagnostic lacks topology subjects")
        elif self.owner_axis == "launch" and not self.subject_launch_ids:
            raise ValueError("launch diagnostic lacks launch subjects")
        elif self.owner_axis == "cost" and not self.subject_cost_ids:
            raise ValueError("cost diagnostic lacks cost subjects")
        elif self.owner_axis == "execution" and not self.subject_execution_ids:
            raise ValueError("execution diagnostic lacks execution subjects")
        expected = self.canonical_occurrence_id(
            kernel=self.kernel,
            owner_axis=self.owner_axis,
            diagnostic=self.diagnostic,
            origin_operation_ids=self.origin_operation_ids,
            origin_phase_ids=self.origin_phase_ids,
            subject_access_keys=self.subject_access_keys,
            subject_effect_ids=self.subject_effect_ids,
            subject_topology_occurrence_ids=self.subject_topology_occurrence_ids,
            subject_launch_ids=self.subject_launch_ids,
            subject_component_ids=self.subject_component_ids,
            subject_cost_ids=self.subject_cost_ids,
            subject_execution_ids=self.subject_execution_ids,
            evidence_ids=self.evidence_ids,
        )
        if self.occurrence_id != expected:
            raise ValueError("diagnostic occurrence ID is not canonical")

    @classmethod
    def build(cls, **values: Any) -> DiagnosticOccurrence:
        values = dict(values)
        values["occurrence_id"] = cls.canonical_occurrence_id(**values)
        return cls(**values)

    @staticmethod
    def canonical_occurrence_id(**values: Any) -> str:
        payload = dict(values)
        diagnostic = payload.pop("diagnostic")
        payload["diagnostic"] = _diagnostic_payload(diagnostic)
        return "diag1:" + _digest(
            {"schema_version": "diagnostic-occurrence/v1", **_wire(payload)}
        )

    @property
    def digest(self) -> str:
        return _digest(
            {"schema_version": "diagnostic-occurrence-record/v1", **_wire(asdict(self))}
        )


@dataclass(frozen=True)
class ServiceConsumptionEntry:
    entry_id: str
    demand_key: ServiceDemandKey
    view_digest: str
    origin_phase_id: str
    status: Literal[
        "consumed_by_origin_component", "consumed_by_service_phase", "unresolved"
    ]
    owner_id: str | None
    owner_kind: Literal["origin_component", "service_phase", "unresolved"]
    logical_bytes: int | SymbolicExpr | None
    direction: Literal["read", "write"]
    source_scope: str | None
    target_scope: str | None
    service_resource: str
    transport: str
    assumption_ids: tuple[str, ...]
    planning_token: PlanningTokenReceipt | None
    service_group_id: str | None
    aggregation_policy_id: str | None
    startup_policy_id: str | None
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_text("service entry ID", self.entry_id)
        _require_digest("service view digest", self.view_digest)
        _require_text("origin phase ID", self.origin_phase_id)
        _require_choice(
            "service entry status",
            self.status,
            ("consumed_by_origin_component", "consumed_by_service_phase", "unresolved"),
        )
        if self.direction != self.demand_key.direction:
            raise ValueError("service entry direction differs from its demand key")
        _require_unique("service entry assumption IDs", self.assumption_ids)
        _require_unique("service entry evidence IDs", self.evidence_ids, nonempty=True)
        if self.status == "unresolved":
            if not (
                self.owner_kind == "unresolved"
                and self.owner_id is None
                and self.planning_token is None
                and self.service_group_id is None
                and self.aggregation_policy_id is None
                and self.startup_policy_id is None
            ):
                raise ValueError("unresolved service entry cannot claim an owner/token")
        elif self.status == "consumed_by_origin_component":
            if not (
                self.owner_kind == "origin_component"
                and type(self.owner_id) is str
                and self.owner_id
                and isinstance(self.planning_token, PlanningTokenReceipt)
                and self.service_group_id is None
                and self.aggregation_policy_id is None
                and self.startup_policy_id is None
            ):
                raise ValueError(
                    "origin-consumed service entry has inconsistent ownership"
                )
            if (
                self.planning_token.request_key.kernel
                != self.demand_key.access_key.kernel
            ):
                raise ValueError("planning token belongs to another request kernel")
        else:
            if not (
                self.owner_kind == "service_phase"
                and type(self.owner_id) is str
                and self.owner_id
                and isinstance(self.planning_token, PlanningTokenReceipt)
                and type(self.service_group_id) is str
                and self.service_group_id
                and type(self.aggregation_policy_id) is str
                and self.aggregation_policy_id
                and type(self.startup_policy_id) is str
                and self.startup_policy_id
            ):
                raise ValueError("service-phase entry lacks group/policy ownership")
            if (
                self.planning_token.request_key.kernel
                != self.demand_key.access_key.kernel
            ):
                raise ValueError("planning token belongs to another request kernel")

    @classmethod
    def from_view(
        cls,
        view: AccessServiceView,
        *,
        origin_phase_id: str,
        status: str,
        owner_id: str | None,
        owner_kind: str,
        planning_token: PlanningTokenReceipt | None,
        service_group_id: str | None = None,
        aggregation_policy_id: str | None = None,
        startup_policy_id: str | None = None,
        evidence_ids: tuple[str, ...],
    ) -> ServiceConsumptionEntry:
        if planning_token is not None and not isinstance(
            planning_token, PlanningTokenReceipt
        ):
            raise TypeError("planning_token must be a PlanningTokenReceipt")
        payload = {
            "demand_digest": view.demand_key.digest,
            "view_digest": view.digest,
            "origin_phase_id": origin_phase_id,
            "status": status,
            "owner_id": owner_id,
            "owner_kind": owner_kind,
            "planning_token_digest": planning_token.digest if planning_token else None,
            "service_group_id": service_group_id,
            "aggregation_policy_id": aggregation_policy_id,
            "startup_policy_id": startup_policy_id,
            "evidence_ids": evidence_ids,
        }
        return cls(
            entry_id="service1:" + _digest(payload),
            demand_key=view.demand_key,
            view_digest=view.digest,
            origin_phase_id=origin_phase_id,
            status=status,
            owner_id=owner_id,
            owner_kind=owner_kind,
            logical_bytes=view.logical_bytes,
            direction=view.direction,
            source_scope=view.source_scope,
            target_scope=view.target_scope,
            service_resource=view.service_resource,
            transport=view.transport,
            assumption_ids=view.assumption_ids,
            planning_token=planning_token,
            service_group_id=service_group_id,
            aggregation_policy_id=aggregation_policy_id,
            startup_policy_id=startup_policy_id,
            evidence_ids=evidence_ids,
        )

    @property
    def digest(self) -> str:
        return _digest(
            {"schema_version": "service-consumption-entry/v1", **asdict(self)}
        )


@dataclass(frozen=True)
class ResolvedDiagnosticImpact:
    diagnostic_occurrence_id: str
    blocks: frozenset[
        Literal[
            "semantic_graph",
            "achievable_latency",
            "cache_fidelity",
            "implementation_fidelity",
        ]
    ]
    resolution_rule_id: str
    service_entry_ids: tuple[str, ...]
    effect_owner_ids: tuple[str, ...]
    assumption_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_text("diagnostic occurrence ID", self.diagnostic_occurrence_id)
        allowed = {
            "semantic_graph",
            "achievable_latency",
            "cache_fidelity",
            "implementation_fidelity",
        }
        if not self.blocks <= allowed:
            raise ValueError("resolved diagnostic contains unknown capability blocks")
        _require_text("resolution rule ID", self.resolution_rule_id)
        _require_unique("service entry IDs", self.service_entry_ids)
        _require_unique("effect owner IDs", self.effect_owner_ids)
        _require_unique("resolved assumption IDs", self.assumption_ids)
        _require_unique("resolved evidence IDs", self.evidence_ids, nonempty=True)


@dataclass(frozen=True)
class DiagnosticResolutionRule:
    rule_id: str
    diagnostic_code: str
    owner_axis: str
    resolution_kind: Literal["service_closure", "axis_delegate", "always_block"]
    default_blocks: frozenset[str]
    resolved_blocks: frozenset[str]

    def __post_init__(self) -> None:
        for label, value in (
            ("rule_id", self.rule_id),
            ("diagnostic_code", self.diagnostic_code),
            ("owner_axis", self.owner_axis),
        ):
            _require_text(label, value)


POINTWISE_ADDRESS_RULE = DiagnosticResolutionRule(
    rule_id="diagnostic.pointwise-address-achievable.v1",
    diagnostic_code="DAG_WORK_POINTWISE_ADDRESS_NONINJECTIVE",
    owner_axis="work",
    resolution_kind="service_closure",
    default_blocks=frozenset({"achievable_latency", "implementation_fidelity"}),
    resolved_blocks=frozenset({"implementation_fidelity"}),
)
DIAGNOSTIC_RESOLUTION_RULES = {
    POINTWISE_ADDRESS_RULE.diagnostic_code: POINTWISE_ADDRESS_RULE
}
DIAGNOSTIC_RESOLUTION_CATALOG_DIGEST = _digest(
    {
        "schema_version": "diagnostic-resolution-catalog/v1",
        "rules": tuple(DIAGNOSTIC_RESOLUTION_RULES.values()),
    }
)


@dataclass(frozen=True)
class CapabilityAssessmentInputs:
    request_key: LoweringRequestKey
    membership_ledger: RequestMembershipLedger
    diagnostic_occurrences: tuple[DiagnosticOccurrence, ...]
    service_views: tuple[AccessServiceView, ...]
    service_ledger: tuple[ServiceConsumptionEntry, ...]
    planning_authority: PlanningAuthoritySnapshot | None
    planning_receipts: tuple[PlanningTokenReceipt, ...]
    typed_effect_owners: tuple[tuple[str, str], ...]
    topology_issue_owner_ids: tuple[str, ...]
    launch_observation_owner_ids: tuple[str, ...]
    cost_observation_owner_ids: tuple[str, ...]
    execution_observation_owner_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.request_key, LoweringRequestKey):
            raise TypeError("assessment inputs require a LoweringRequestKey")
        if self.membership_ledger.request_key != self.request_key:
            raise ValueError("membership ledger belongs to another request")
        kernel = self.request_key.kernel
        if any(item.kernel != kernel for item in self.diagnostic_occurrences):
            raise ValueError("diagnostic occurrence is outside the request kernel")
        if any(item.access_key.kernel != kernel for item in self.service_views):
            raise ValueError("service view is outside the request kernel")
        occurrence_ids = tuple(
            item.occurrence_id for item in self.diagnostic_occurrences
        )
        _require_unique("diagnostic occurrence universe", occurrence_ids)
        demand_keys = tuple(item.demand_key.digest for item in self.service_views)
        _require_unique("service demand universe", demand_keys)
        canonical_demands = tuple(
            item.digest for item in self.membership_ledger.demand_keys
        )
        if set(demand_keys) != set(canonical_demands):
            raise ValueError(
                "service views do not exactly cover request demand universe"
            )
        membership_accesses = {
            item.access_key.digest: item
            for item in self.membership_ledger.access_memberships
        }
        for occurrence in self.diagnostic_occurrences:
            if (
                occurrence.occurrence_id
                not in self.membership_ledger.diagnostic_occurrence_ids
            ):
                raise ValueError(
                    "diagnostic occurrence is outside canonical membership"
                )
            if any(
                item.digest not in membership_accesses
                for item in occurrence.subject_access_keys
            ):
                raise ValueError("diagnostic access is outside canonical membership")
        if {item.occurrence_id for item in self.diagnostic_occurrences} != set(
            self.membership_ledger.diagnostic_occurrence_ids
        ):
            raise ValueError("diagnostics do not exactly cover canonical membership")
        ledger_keys = tuple(item.demand_key.digest for item in self.service_ledger)
        _require_unique("service ledger demand keys", ledger_keys)
        if set(ledger_keys) != set(demand_keys):
            raise ValueError("service ledger does not exactly cover demand universe")
        view_by_demand = {item.demand_key.digest: item for item in self.service_views}
        for entry in self.service_ledger:
            view = view_by_demand[entry.demand_key.digest]
            mirrored = (
                entry.view_digest,
                entry.logical_bytes,
                entry.direction,
                entry.source_scope,
                entry.target_scope,
                entry.service_resource,
                entry.transport,
                entry.assumption_ids,
            )
            expected = (
                view.digest,
                view.logical_bytes,
                view.direction,
                view.source_scope,
                view.target_scope,
                view.service_resource,
                view.transport,
                view.assumption_ids,
            )
            if mirrored != expected:
                raise ValueError(
                    "service ledger does not mirror its latest service view"
                )
        receipt_by_digest = {item.digest: item for item in self.planning_receipts}
        _require_unique("planning receipt universe", tuple(receipt_by_digest))
        if self.planning_receipts and not isinstance(
            self.planning_authority, PlanningAuthoritySnapshot
        ):
            raise ValueError(
                "consumable receipts require the current planning authority"
            )
        if not self.planning_receipts and self.planning_authority is not None:
            raise ValueError(
                "unused planning authority cannot be attached to assessment"
            )
        if self.planning_authority is not None:
            if ACTIVE_PLANNING_AUTHORITY_DIGEST is None:
                raise ValueError("Stage P/C planning authority is not active")
            if self.planning_authority.digest != ACTIVE_PLANNING_AUTHORITY_DIGEST:
                raise ValueError("planning authority is not the active authority")
        for receipt in self.planning_receipts:
            if receipt.request_key != self.request_key:
                raise ValueError("planning receipt belongs to another request")
            if receipt.demand_membership_digest != self.membership_ledger.digest:
                raise ValueError("planning receipt consumed another demand membership")
            authority = self.planning_authority
            assert authority is not None
            observed_authority = (
                receipt.descriptor_snapshot_digest,
                receipt.component_registry_digest,
                receipt.prerequisite_digest,
                receipt.planner_id,
                receipt.planner_version,
            )
            expected_authority = (
                authority.descriptor_snapshot_digest,
                authority.component_registry_digest,
                authority.prerequisite_digest,
                authority.authority_id,
                authority.authority_version,
            )
            if observed_authority != expected_authority:
                raise ValueError("planning receipt differs from current authority")
        for entry in self.service_ledger:
            if entry.status == "unresolved":
                continue
            token = entry.planning_token
            if token is None or receipt_by_digest.get(token.digest) != token:
                raise ValueError(
                    "service consumption lacks a registered planning receipt"
                )
        effect_ids = tuple(item[0] for item in self.typed_effect_owners)
        _require_unique("typed effect ownership", effect_ids)
        for effect_id, owner_id in self.typed_effect_owners:
            _require_text("effect ID", effect_id)
            _require_text("effect owner ID", owner_id)
        for label in (
            "topology_issue_owner_ids",
            "launch_observation_owner_ids",
            "cost_observation_owner_ids",
            "execution_observation_owner_ids",
        ):
            _require_unique(label, getattr(self, label))
        expected_axis_owners = self.membership_ledger.axis_map
        owner_checks = {
            "topology": self.topology_issue_owner_ids,
            "launch": self.launch_observation_owner_ids,
            "cost": self.cost_observation_owner_ids,
            "execution": self.execution_observation_owner_ids,
        }
        for axis, owners in owner_checks.items():
            if set(owners) != set(expected_axis_owners[axis]):
                raise ValueError(
                    f"{axis} owners do not exactly cover canonical membership"
                )

    @property
    def selector_membership_projector_id(self) -> str:
        return self.membership_ledger.projector_id

    @property
    def selector_membership_projector_version(self) -> str:
        return self.membership_ledger.projector_version

    @property
    def request_membership_digest(self) -> str:
        return self.membership_ledger.digest

    @property
    def input_digest(self) -> str:
        return _digest(
            {
                "schema_version": "capability-assessment-input/v1",
                **asdict(self),
                "diagnostic_resolution_catalog_digest": DIAGNOSTIC_RESOLUTION_CATALOG_DIGEST,
                "demand_projector_id": DEMAND_PROJECTOR_ID,
                "demand_projector_version": DEMAND_PROJECTOR_VERSION,
            }
        )


@dataclass(frozen=True)
class CapabilityAssessment:
    assessment_schema_version: str
    request_key: LoweringRequestKey
    selector_membership_projector_id: str
    selector_membership_projector_version: str
    request_membership_digest: str
    assessment_input_digest: str
    modeling_intent_digest: str
    diagnostic_occurrence_universe_digest: str
    service_demand_universe_digest: str
    access_service_view_universe_digest: str
    typed_effect_ownership_digest: str
    service_ledger_digest: str
    topology_issue_union_digest: str
    launch_observation_universe_digest: str
    cost_observation_universe_digest: str
    execution_observation_universe_digest: str
    diagnostic_resolution_catalog_digest: str
    demand_projector_id: str
    demand_projector_version: str
    resolved_impacts: tuple[ResolvedDiagnosticImpact, ...]
    achievable_latency_ready: bool

    def __post_init__(self) -> None:
        if self.assessment_schema_version != CAPABILITY_SCHEMA_VERSION:
            raise ValueError("unsupported capability assessment schema")
        if not isinstance(self.request_key, LoweringRequestKey):
            raise TypeError("assessment requires a LoweringRequestKey")
        for label in (
            "request_membership_digest",
            "assessment_input_digest",
            "modeling_intent_digest",
            "diagnostic_occurrence_universe_digest",
            "service_demand_universe_digest",
            "access_service_view_universe_digest",
            "typed_effect_ownership_digest",
            "service_ledger_digest",
            "topology_issue_union_digest",
            "launch_observation_universe_digest",
            "cost_observation_universe_digest",
            "execution_observation_universe_digest",
            "diagnostic_resolution_catalog_digest",
        ):
            _require_digest(label, getattr(self, label))
        if self.modeling_intent_digest != self.request_key.modeling_intent_digest:
            raise ValueError("assessment modeling intent differs from the request")
        if (
            self.diagnostic_resolution_catalog_digest
            != DIAGNOSTIC_RESOLUTION_CATALOG_DIGEST
        ):
            raise ValueError("assessment uses a foreign diagnostic catalog")
        if (self.demand_projector_id, self.demand_projector_version) != (
            DEMAND_PROJECTOR_ID,
            DEMAND_PROJECTOR_VERSION,
        ):
            raise ValueError("assessment uses a foreign demand projector")
        impact_ids = tuple(
            item.diagnostic_occurrence_id for item in self.resolved_impacts
        )
        _require_unique("resolved diagnostic impacts", impact_ids)
        expected_ready = all(
            "achievable_latency" not in item.blocks for item in self.resolved_impacts
        )
        if self.achievable_latency_ready != expected_ready:
            raise ValueError("achievable readiness differs from resolved impacts")

    @property
    def digest(self) -> str:
        return _digest({"schema_version": CAPABILITY_SCHEMA_VERSION, **asdict(self)})


def build_capability_assessment(
    inputs: CapabilityAssessmentInputs,
) -> CapabilityAssessment:
    views_by_access: dict[str, list[AccessServiceView]] = defaultdict(list)
    for view in inputs.service_views:
        views_by_access[view.access_key.digest].append(view)
    ledger_by_demand = {item.demand_key.digest: item for item in inputs.service_ledger}
    effect_owners = dict(inputs.typed_effect_owners)
    impacts = []
    for occurrence in sorted(
        inputs.diagnostic_occurrences, key=lambda item: item.occurrence_id
    ):
        rule = DIAGNOSTIC_RESOLUTION_RULES.get(occurrence.diagnostic.code)
        if rule is None or occurrence.owner_axis == "unknown":
            impacts.append(
                ResolvedDiagnosticImpact(
                    diagnostic_occurrence_id=occurrence.occurrence_id,
                    blocks=frozenset(
                        {
                            "semantic_graph",
                            "achievable_latency",
                            "cache_fidelity",
                            "implementation_fidelity",
                        }
                    ),
                    resolution_rule_id="diagnostic.unknown.fail-closed.v1",
                    service_entry_ids=(),
                    effect_owner_ids=(),
                    assumption_ids=(),
                    evidence_ids=occurrence.evidence_ids,
                )
            )
            continue
        if occurrence.owner_axis != rule.owner_axis:
            raise ValueError("diagnostic owner axis differs from its catalog rule")
        required_views = []
        access_complete = bool(occurrence.subject_access_keys)
        for access in occurrence.subject_access_keys:
            matched = views_by_access.get(access.digest, [])
            if not matched:
                access_complete = False
            required_views.extend(matched)
        entries = []
        for view in required_views:
            entry = ledger_by_demand.get(view.demand_key.digest)
            if entry is None or entry.status == "unresolved":
                access_complete = False
            else:
                entries.append(entry)
        effect_owner_ids = []
        effect_complete = True
        for effect_id in occurrence.subject_effect_ids:
            owner = effect_owners.get(effect_id)
            if owner is None:
                effect_complete = False
            else:
                effect_owner_ids.append(owner)
        resolved = (
            rule.resolution_kind == "service_closure"
            and access_complete
            and effect_complete
        )
        blocks = rule.resolved_blocks if resolved else rule.default_blocks
        assumptions = tuple(
            sorted(
                {
                    assumption
                    for item in required_views
                    for assumption in item.assumption_ids
                }
            )
        )
        evidence = tuple(
            sorted(
                {
                    *occurrence.evidence_ids,
                    *(evidence for item in entries for evidence in item.evidence_ids),
                }
            )
        )
        impacts.append(
            ResolvedDiagnosticImpact(
                diagnostic_occurrence_id=occurrence.occurrence_id,
                blocks=frozenset(blocks),
                resolution_rule_id=rule.rule_id,
                service_entry_ids=tuple(sorted(item.entry_id for item in entries)),
                effect_owner_ids=tuple(sorted(effect_owner_ids)),
                assumption_ids=assumptions,
                evidence_ids=evidence,
            )
        )
    return CapabilityAssessment(
        assessment_schema_version=CAPABILITY_SCHEMA_VERSION,
        request_key=inputs.request_key,
        selector_membership_projector_id=inputs.selector_membership_projector_id,
        selector_membership_projector_version=inputs.selector_membership_projector_version,
        request_membership_digest=inputs.request_membership_digest,
        assessment_input_digest=inputs.input_digest,
        modeling_intent_digest=inputs.request_key.modeling_intent_digest,
        diagnostic_occurrence_universe_digest=_digest(inputs.diagnostic_occurrences),
        service_demand_universe_digest=_digest(
            tuple(item.demand_key for item in inputs.service_views)
        ),
        access_service_view_universe_digest=_digest(inputs.service_views),
        typed_effect_ownership_digest=_digest(inputs.typed_effect_owners),
        service_ledger_digest=_digest(inputs.service_ledger),
        topology_issue_union_digest=_digest(inputs.topology_issue_owner_ids),
        launch_observation_universe_digest=_digest(inputs.launch_observation_owner_ids),
        cost_observation_universe_digest=_digest(inputs.cost_observation_owner_ids),
        execution_observation_universe_digest=_digest(
            inputs.execution_observation_owner_ids
        ),
        diagnostic_resolution_catalog_digest=DIAGNOSTIC_RESOLUTION_CATALOG_DIGEST,
        demand_projector_id=DEMAND_PROJECTOR_ID,
        demand_projector_version=DEMAND_PROJECTOR_VERSION,
        resolved_impacts=tuple(impacts),
        achievable_latency_ready=all(
            "achievable_latency" not in item.blocks for item in impacts
        ),
    )


def validate_capability_assessment(
    assessment: CapabilityAssessment, inputs: CapabilityAssessmentInputs
) -> None:
    rebuilt = build_capability_assessment(inputs)
    if assessment != rebuilt:
        raise ValueError(
            "capability assessment is stale or inconsistent with its inputs"
        )


SERVICE_STATUSES = ("complete", "partial", "unsupported", "failed")
_STATUS_ORDER = {
    "semantic": ("complete", "partial", "failed"),
    "work": ("complete", "partial", "symbolic", "opaque", "unsupported", "failed"),
    "service": SERVICE_STATUSES,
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
_STATUS_PRIORITY = {
    axis: {status: index for index, status in enumerate(values)}
    for axis, values in _STATUS_ORDER.items()
}
_AXIS_PRIORITY = (
    "semantic",
    "work",
    "service",
    "topology",
    "launch",
    "cost",
    "execution",
)


@dataclass(frozen=True)
class AxisStatusObservation:
    axis: Literal[
        "semantic", "work", "service", "topology", "launch", "cost", "execution"
    ]
    status: str
    reason_code: str
    occurrence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.axis not in _STATUS_ORDER:
            raise ValueError(f"unknown result axis: {self.axis!r}")
        _require_choice(f"{self.axis} status", self.status, _STATUS_ORDER[self.axis])
        _require_text("axis reason code", self.reason_code)
        _require_unique("axis occurrence IDs", self.occurrence_ids, nonempty=True)
        if self.status == "failed" and self.reason_code not in ERROR_CODES:
            raise ValueError("failed axis reason must be an adapter-owned error code")

    @property
    def digest(self) -> str:
        return _digest({"schema_version": "axis-status-observation/v1", **asdict(self)})


def _joined_axis(
    observations: tuple[AxisStatusObservation, ...], axis: str
) -> tuple[str, AxisStatusObservation]:
    selected = tuple(item for item in observations if item.axis == axis)
    if not selected:
        raise ValueError(f"result observations omit the {axis} axis")
    priority = _STATUS_PRIORITY[axis]
    joined_status = max((item.status for item in selected), key=priority.__getitem__)
    primary = min(
        (item for item in selected if item.status == joined_status),
        key=lambda item: (item.occurrence_ids, item.reason_code),
    )
    return joined_status, primary


def canonical_request_id(request_key: LoweringRequestKey) -> str:
    return f"lowering.request.{request_key.digest}"


def static_observation_digest(observations: tuple[AxisStatusObservation, ...]) -> str:
    selected = tuple(
        sorted(
            (
                item
                for item in observations
                if item.axis in {"semantic", "work", "service", "topology", "launch"}
            ),
            key=lambda item: (item.axis, item.occurrence_ids, item.reason_code),
        )
    )
    return _digest(
        {"schema_version": "static-axis-observations/v1", "observations": selected}
    )


def _readiness_payload_digest(report: TileSightReadinessReport) -> str:
    from tilesight_for_tilelang.model.lowering.codec import encode_lowering_contract

    return _digest(encode_lowering_contract(report))


@dataclass(frozen=True)
class ReadinessReportEnvelopeV2:
    lowering_request_key: LoweringRequestKey
    canonical_request_id: str
    report_schema_version: str
    report_projector_id: str
    report_projector_version: str
    consumed_static_observation_digest: str
    request_membership_digest: str
    static_structure_digest: str
    report_payload_digest: str
    failure_error_code: str | None
    report: TileSightReadinessReport

    def __post_init__(self) -> None:
        if not isinstance(self.lowering_request_key, LoweringRequestKey):
            raise TypeError("readiness envelope requires a LoweringRequestKey")
        expected_id = canonical_request_id(self.lowering_request_key)
        if (
            self.canonical_request_id != expected_id
            or self.report.request_id != expected_id
        ):
            raise ValueError("readiness report does not use its canonical request ID")
        if self.report_schema_version != "tilesight-readiness-envelope/v2":
            raise ValueError("unsupported readiness envelope schema")
        if (self.report_projector_id, self.report_projector_version) != (
            READINESS_PROJECTOR_ID,
            READINESS_PROJECTOR_VERSION,
        ):
            raise ValueError("readiness envelope uses a foreign projector")
        _require_digest(
            "consumed static observation digest",
            self.consumed_static_observation_digest,
        )
        _require_digest(
            "readiness request membership digest", self.request_membership_digest
        )
        _require_digest(
            "readiness static structure digest", self.static_structure_digest
        )
        _require_digest("readiness report payload digest", self.report_payload_digest)
        if self.report_payload_digest != _readiness_payload_digest(self.report):
            raise ValueError("readiness report payload digest is stale")
        expected_scope = self.lowering_request_key.request_scope.value
        if self.report.readiness == "complete_except_cost":
            if (
                self.report.request_template is None
                or self.report.requested_scope is None
            ):
                raise ValueError("ready report lacks template/scope")
            if (
                self.report.request_template.request_id != expected_id
                or self.report.request_template.scope != expected_scope
                or self.report.requested_scope != expected_scope
            ):
                raise ValueError("ready report template differs from the request key")
        elif (
            self.report.request_template is not None
            or self.report.requested_scope is not None
        ):
            if (
                self.report.request_template is None
                or self.report.requested_scope is None
            ):
                raise ValueError("incomplete readiness has a partial template/scope")
            if (
                self.report.request_template.request_id != expected_id
                or self.report.request_template.scope != expected_scope
                or self.report.requested_scope != expected_scope
            ):
                raise ValueError(
                    "incomplete report template differs from the request key"
                )
        if self.report.readiness == "failed":
            if self.failure_error_code not in ERROR_CODES:
                raise ValueError(
                    "failed readiness requires an adapter-owned error code"
                )
        elif self.failure_error_code is not None:
            raise ValueError("non-failed readiness cannot carry a failure error code")

    @property
    def digest(self) -> str:
        return _digest(
            {"schema_version": "readiness-report-envelope/v2", **asdict(self)}
        )


def wrap_readiness_report(
    request_key: LoweringRequestKey,
    report: TileSightReadinessReport,
    *,
    consumed_static_observation_digest: str,
    membership_ledger: RequestMembershipLedger,
    failure_error_code: str | None = None,
) -> ReadinessReportEnvelopeV2:
    if membership_ledger.request_key != request_key:
        raise ValueError("readiness membership belongs to another request")
    request_id = canonical_request_id(request_key)
    template = report.request_template
    if template is not None:
        template = replace(template, request_id=request_id)
    canonical_report = replace(report, request_id=request_id, request_template=template)
    return ReadinessReportEnvelopeV2(
        lowering_request_key=request_key,
        canonical_request_id=request_id,
        report_schema_version="tilesight-readiness-envelope/v2",
        report_projector_id=READINESS_PROJECTOR_ID,
        report_projector_version=READINESS_PROJECTOR_VERSION,
        consumed_static_observation_digest=consumed_static_observation_digest,
        request_membership_digest=membership_ledger.digest,
        static_structure_digest=membership_ledger.static_structure_digest,
        report_payload_digest=_readiness_payload_digest(canonical_report),
        failure_error_code=failure_error_code,
        report=canonical_report,
    )


@dataclass(frozen=True)
class ResultObservationsV2:
    request_key: LoweringRequestKey
    request_scope: Literal["periodic_dag", "full_native"]
    axis_observations: tuple[AxisStatusObservation, ...]
    capability_assessment: CapabilityAssessment
    readiness_report: ReadinessReportEnvelopeV2
    readiness_report_digest: str
    readiness_postcondition: Literal["not_run", "passed", "failed"]
    readiness_postcondition_reason: str | None
    failure_error_code: str | None

    def __post_init__(self) -> None:
        if self.request_scope != self.request_key.request_scope.value:
            raise ValueError("result observation scope differs from its request key")
        if self.capability_assessment.request_key != self.request_key:
            raise ValueError("capability assessment belongs to another request")
        if self.readiness_report.lowering_request_key != self.request_key:
            raise ValueError("readiness envelope belongs to another request")
        if self.readiness_report_digest != self.readiness_report.digest:
            raise ValueError("readiness envelope digest is stale")
        axes = {item.axis for item in self.axis_observations}
        if axes != set(_AXIS_PRIORITY):
            raise ValueError("result observations must cover all seven axes")
        readiness = self.readiness_report.report.readiness
        allowed_pair = {
            ("complete_except_cost", "passed"),
            ("not_ready", "passed"),
            ("failed", "failed"),
        }
        if (readiness, self.readiness_postcondition) not in allowed_pair:
            raise ValueError("readiness state/postcondition combination is illegal")
        if self.readiness_postcondition == "failed":
            _require_text(
                "readiness postcondition reason", self.readiness_postcondition_reason
            )
        elif self.readiness_postcondition_reason is not None:
            raise ValueError(
                "passed readiness postcondition cannot carry a failure reason"
            )
        joined = {
            axis: _joined_axis(self.axis_observations, axis) for axis in _AXIS_PRIORITY
        }
        failed = [axis for axis in _AXIS_PRIORITY if joined[axis][0] == "failed"]
        expected_error = joined[failed[0]][1].reason_code if failed else None
        if self.failure_error_code != expected_error:
            raise ValueError("failure_error_code differs from the primary failed axis")

    @property
    def digest(self) -> str:
        return _digest({"schema_version": "result-observations/v2", **asdict(self)})


@dataclass(frozen=True)
class PreflightValidationContext:
    membership_ledger: RequestMembershipLedger
    request_content_digest: str
    official_static_structure_digest: str
    execution_binding_digest: str
    artifact_context_projector_id: str
    artifact_context_projector_version: str

    def __post_init__(self) -> None:
        if not isinstance(self.membership_ledger, RequestMembershipLedger):
            raise TypeError("preflight context requires a membership ledger")
        for label in (
            "request_membership_digest",
            "request_content_digest",
            "official_static_structure_digest",
            "execution_binding_digest",
        ):
            _require_digest(label, getattr(self, label))
        _require_text(
            "artifact context projector ID", self.artifact_context_projector_id
        )
        _require_text(
            "artifact context projector version",
            self.artifact_context_projector_version,
        )
        if self.request_content_digest != self.membership_ledger.request_key.digest:
            raise ValueError("preflight context request digest is not canonical")
        if (
            self.official_static_structure_digest
            != self.membership_ledger.static_structure_digest
        ):
            raise ValueError(
                "preflight static structure differs from membership ledger"
            )

    @property
    def request_membership_digest(self) -> str:
        return self.membership_ledger.digest


@dataclass(frozen=True)
class PreflightDecisionV2:
    request_key: LoweringRequestKey
    request_scope: Literal["periodic_dag", "full_native"]
    requested_capability: Literal["achievable_latency"]
    request_content_digest: str
    official_static_structure_digest: str
    execution_binding_digest: str
    request_membership_digest: str
    artifact_context_projector_id: str
    artifact_context_projector_version: str
    artifact_context_digest: str
    decision_status: Literal[
        "ready",
        "failed",
        "semantic_incomplete",
        "work_incomplete_or_opaque",
        "service_incomplete",
        "capability_unresolved",
        "readiness_incomplete",
        "unsupported_execution",
        "unsupported_scope",
        "topology_or_launch_incomplete",
        "cost_incomplete",
        "execution_incomplete",
    ]
    semantic_status: str
    work_status: str
    service_status: str
    topology_status: str
    launch_status: str
    cost_status: str
    execution_status: str
    capability_assessment_digest: str
    blocking_occurrence_ids: tuple[str, ...]
    primary_reason_code: str
    readiness_report_digest: str
    readiness_state: Literal["complete_except_cost", "not_ready", "failed"]
    expected_artifact_kind: Literal["none", "periodic", "full_native"]
    official_call_allowed: bool
    error_code: str | None

    def __post_init__(self) -> None:
        if self.request_scope != self.request_key.request_scope.value:
            raise ValueError("preflight scope differs from its request key")
        if self.requested_capability != "achievable_latency":
            raise ValueError("V2 preflight only supports achievable latency")
        for label in (
            "request_content_digest",
            "official_static_structure_digest",
            "execution_binding_digest",
            "request_membership_digest",
            "artifact_context_digest",
            "capability_assessment_digest",
            "readiness_report_digest",
        ):
            _require_digest(label, getattr(self, label))
        _require_unique(
            "preflight blocking occurrence IDs", self.blocking_occurrence_ids
        )
        _require_text("preflight primary reason", self.primary_reason_code)
        expected_artifact_context = _digest(
            {
                "schema_version": "official-artifact-context/v1",
                "request_content_digest": self.request_content_digest,
                "official_static_structure_digest": self.official_static_structure_digest,
                "execution_binding_digest": self.execution_binding_digest,
                "request_membership_digest": self.request_membership_digest,
                "capability_assessment_digest": self.capability_assessment_digest,
                "readiness_report_digest": self.readiness_report_digest,
                "projector_id": self.artifact_context_projector_id,
                "projector_version": self.artifact_context_projector_version,
            }
        )
        if self.artifact_context_digest != expected_artifact_context:
            raise ValueError("preflight artifact context digest is not canonical")
        for axis in _AXIS_PRIORITY:
            _require_choice(
                f"preflight {axis} status",
                getattr(self, f"{axis}_status"),
                _STATUS_ORDER[axis],
            )
        expected_ready = self.decision_status == "ready"
        if self.official_call_allowed != expected_ready:
            raise ValueError(
                "official-call authorization differs from preflight status"
            )
        expected_kind = (
            "periodic"
            if expected_ready and self.request_scope == "periodic_dag"
            else "full_native"
            if expected_ready
            else "none"
        )
        if self.expected_artifact_kind != expected_kind:
            raise ValueError(
                "expected artifact kind differs from preflight status/scope"
            )
        if self.error_code is not None and self.error_code not in ERROR_CODES:
            raise ValueError("preflight error code is not adapter-owned")
        if self.decision_status == "failed" and self.error_code is None:
            raise ValueError("failed preflight requires an adapter-owned error code")
        if (
            self.decision_status
            not in {"failed", "unsupported_execution", "unsupported_scope"}
            and self.error_code is not None
        ):
            raise ValueError("ordinary incomplete preflight cannot carry an error code")
        invalid_scope = (
            self.request_scope == "full_native"
            and self.launch_status == "projected_periodic_container"
        ) or (
            self.request_scope == "periodic_dag"
            and (
                self.execution_status != "not_requested"
                or self.launch_status == "complete"
            )
        )
        statuses = {axis: getattr(self, f"{axis}_status") for axis in _AXIS_PRIORITY}
        if invalid_scope or "failed" in statuses.values():
            derived_status = "failed"
        elif self.semantic_status != "complete":
            derived_status = "semantic_incomplete"
        elif (
            self.request_scope == "full_native"
            and self.execution_status == "unsupported"
        ):
            derived_status = "unsupported_execution"
        elif (
            self.topology_status == "unsupported" or self.launch_status == "unsupported"
        ):
            derived_status = "unsupported_scope"
        elif (
            self.topology_status != "complete"
            or (
                self.request_scope == "periodic_dag"
                and self.launch_status != "projected_periodic_container"
            )
            or (
                self.request_scope == "full_native" and self.launch_status != "complete"
            )
        ):
            derived_status = "topology_or_launch_incomplete"
        elif self.work_status != "complete":
            derived_status = "work_incomplete_or_opaque"
        elif self.service_status != "complete":
            derived_status = "service_incomplete"
        elif self.blocking_occurrence_ids:
            derived_status = "capability_unresolved"
        elif self.readiness_state == "failed":
            derived_status = "failed"
        elif self.readiness_state == "not_ready":
            derived_status = "readiness_incomplete"
        elif self.cost_status != "complete":
            derived_status = "cost_incomplete"
        elif (
            self.request_scope == "full_native" and self.execution_status != "complete"
        ):
            derived_status = "execution_incomplete"
        else:
            derived_status = "ready"
        if self.decision_status != derived_status:
            raise ValueError(
                "preflight decision is not the total function of its fields"
            )

    @property
    def digest(self) -> str:
        return _digest({"schema_version": "preflight-decision/v2", **asdict(self)})


def derive_preflight(
    observations: ResultObservationsV2,
    *,
    assessment_inputs: CapabilityAssessmentInputs,
    context: PreflightValidationContext,
) -> PreflightDecisionV2:
    validate_capability_assessment(
        observations.capability_assessment, assessment_inputs
    )
    if context.request_membership_digest != assessment_inputs.request_membership_digest:
        raise ValueError("preflight membership digest differs from capability inputs")
    if context.request_content_digest != observations.request_key.digest:
        raise ValueError("preflight request content digest is not canonical")
    if (
        observations.readiness_report.consumed_static_observation_digest
        != static_observation_digest(observations.axis_observations)
    ):
        raise ValueError("readiness envelope consumed stale static observations")
    if context.membership_ledger != assessment_inputs.membership_ledger:
        raise ValueError("preflight membership ledger differs from capability inputs")
    if (
        observations.readiness_report.request_membership_digest
        != context.membership_ledger.digest
        or observations.readiness_report.static_structure_digest
        != context.membership_ledger.static_structure_digest
    ):
        raise ValueError("readiness envelope consumed another request structure")
    membership_by_axis = context.membership_ledger.axis_map
    for item in observations.axis_observations:
        if set(item.occurrence_ids) != set(membership_by_axis[item.axis]):
            raise ValueError(
                "axis observation does not exactly cover request membership"
            )
    joined = {
        axis: _joined_axis(observations.axis_observations, axis)
        for axis in _AXIS_PRIORITY
    }
    statuses = {axis: value[0] for axis, value in joined.items()}
    primaries = {axis: value[1] for axis, value in joined.items()}
    scope = observations.request_scope
    invalid_scope = (
        scope == "full_native" and statuses["launch"] == "projected_periodic_container"
    ) or (
        scope == "periodic_dag"
        and (
            statuses["execution"] != "not_requested" or statuses["launch"] == "complete"
        )
    )
    readiness = observations.readiness_report.report.readiness
    blockers = tuple(
        item.diagnostic_occurrence_id
        for item in observations.capability_assessment.resolved_impacts
        if "achievable_latency" in item.blocks
    )
    error_code: str | None = None
    if invalid_scope:
        status = "failed"
        reason = "REQUEST_SCOPE_INVARIANT_VIOLATION"
        error_code = "INTERNAL_INVARIANT_VIOLATION"
    else:
        failed_axes = [axis for axis in _AXIS_PRIORITY if statuses[axis] == "failed"]
        if failed_axes:
            status = "failed"
            reason = primaries[failed_axes[0]].reason_code
            error_code = observations.failure_error_code
        elif statuses["semantic"] != "complete":
            status = "semantic_incomplete"
            reason = primaries["semantic"].reason_code
        elif scope == "full_native" and statuses["execution"] == "unsupported":
            status = "unsupported_execution"
            reason = primaries["execution"].reason_code
            error_code = "UNSUPPORTED_STRUCTURE"
        elif (
            statuses["topology"] == "unsupported" or statuses["launch"] == "unsupported"
        ):
            status = "unsupported_scope"
            axis = "topology" if statuses["topology"] == "unsupported" else "launch"
            reason = primaries[axis].reason_code
            error_code = "UNSUPPORTED_STRUCTURE"
        elif (
            statuses["topology"] != "complete"
            or (
                scope == "periodic_dag"
                and statuses["launch"] != "projected_periodic_container"
            )
            or (scope == "full_native" and statuses["launch"] != "complete")
        ):
            status = "topology_or_launch_incomplete"
            axis = "topology" if statuses["topology"] != "complete" else "launch"
            reason = primaries[axis].reason_code
        elif statuses["work"] != "complete":
            status = "work_incomplete_or_opaque"
            reason = primaries["work"].reason_code
        elif statuses["service"] != "complete":
            status = "service_incomplete"
            reason = primaries["service"].reason_code
        elif not observations.capability_assessment.achievable_latency_ready:
            status = "capability_unresolved"
            reason = "CAPABILITY_UNRESOLVED"
        elif readiness == "failed":
            status = "failed"
            reason = observations.readiness_postcondition_reason or "READINESS_FAILED"
            error_code = observations.readiness_report.failure_error_code
        elif readiness == "not_ready":
            status = "readiness_incomplete"
            reason = observations.readiness_report.report.blockers[0].code
        elif statuses["cost"] != "complete":
            status = "cost_incomplete"
            reason = primaries["cost"].reason_code
        elif scope == "full_native" and statuses["execution"] != "complete":
            status = "execution_incomplete"
            reason = primaries["execution"].reason_code
        else:
            status = "ready"
            reason = "PREFLIGHT_READY"
    artifact_context = _digest(
        {
            "schema_version": "official-artifact-context/v1",
            "request_content_digest": context.request_content_digest,
            "official_static_structure_digest": context.official_static_structure_digest,
            "execution_binding_digest": context.execution_binding_digest,
            "request_membership_digest": context.request_membership_digest,
            "capability_assessment_digest": observations.capability_assessment.digest,
            "readiness_report_digest": observations.readiness_report_digest,
            "projector_id": context.artifact_context_projector_id,
            "projector_version": context.artifact_context_projector_version,
        }
    )
    ready = status == "ready"
    return PreflightDecisionV2(
        request_key=observations.request_key,
        request_scope=scope,
        requested_capability="achievable_latency",
        request_content_digest=context.request_content_digest,
        official_static_structure_digest=context.official_static_structure_digest,
        execution_binding_digest=context.execution_binding_digest,
        request_membership_digest=context.request_membership_digest,
        artifact_context_projector_id=context.artifact_context_projector_id,
        artifact_context_projector_version=context.artifact_context_projector_version,
        artifact_context_digest=artifact_context,
        decision_status=status,
        semantic_status=statuses["semantic"],
        work_status=statuses["work"],
        service_status=statuses["service"],
        topology_status=statuses["topology"],
        launch_status=statuses["launch"],
        cost_status=statuses["cost"],
        execution_status=statuses["execution"],
        capability_assessment_digest=observations.capability_assessment.digest,
        blocking_occurrence_ids=blockers,
        primary_reason_code=reason,
        readiness_report_digest=observations.readiness_report_digest,
        readiness_state=readiness,
        expected_artifact_kind=(
            "periodic"
            if ready and scope == "periodic_dag"
            else "full_native"
            if ready
            else "none"
        ),
        official_call_allowed=ready,
        error_code=error_code,
    )


@dataclass(frozen=True)
class OfficialArtifactMetadata:
    artifact_kind: Literal["periodic", "full_native"]
    artifact_digest: str
    artifact_digest_schema_version: str
    artifact_digest_projector_id: str
    artifact_digest_projector_version: str
    request_key: LoweringRequestKey
    artifact_context_digest: str
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_choice(
            "artifact kind", self.artifact_kind, ("periodic", "full_native")
        )
        _require_digest("artifact digest", self.artifact_digest)
        _require_digest("artifact context digest", self.artifact_context_digest)
        for label in (
            "artifact_digest_schema_version",
            "artifact_digest_projector_id",
            "artifact_digest_projector_version",
        ):
            _require_text(label, getattr(self, label))
        _require_unique("artifact evidence IDs", self.evidence_ids, nonempty=True)


@dataclass(frozen=True)
class OfficialCallOutcome:
    request_key: LoweringRequestKey
    authorized_preflight_digest: str
    performed: bool
    status: Literal["not_run", "succeeded", "failed"]
    candidate_artifact: OfficialArtifactMetadata | None
    artifact_postcondition: Literal["not_run", "passed", "failed"]
    primary_reason_code: str
    error_code: str | None
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_digest("authorized preflight digest", self.authorized_preflight_digest)
        _require_choice(
            "official call status", self.status, ("not_run", "succeeded", "failed")
        )
        _require_text("outcome primary reason", self.primary_reason_code)
        _require_unique("outcome evidence IDs", self.evidence_ids, nonempty=True)
        if self.status == "not_run":
            expected = (False, None, "not_run", None)
        elif self.status == "failed":
            expected = (True, None, "not_run", self.error_code)
            if self.error_code not in ERROR_CODES:
                raise ValueError("failed official call requires adapter-owned error")
        else:
            if self.candidate_artifact is None:
                raise ValueError("successful official call requires artifact metadata")
            if self.candidate_artifact.request_key != self.request_key:
                raise ValueError("official artifact belongs to another request")
            if self.artifact_postcondition not in {"passed", "failed"}:
                raise ValueError("successful call requires an artifact postcondition")
            expected = (
                True,
                self.candidate_artifact,
                self.artifact_postcondition,
                None,
            )
        observed = (
            self.performed,
            self.candidate_artifact,
            self.artifact_postcondition,
            self.error_code,
        )
        if observed != expected:
            raise ValueError("official call outcome fields are inconsistent")

    @property
    def digest(self) -> str:
        return _digest({"schema_version": "official-call-outcome/v1", **asdict(self)})


def not_run_outcome(preflight: PreflightDecisionV2) -> OfficialCallOutcome:
    return OfficialCallOutcome(
        request_key=preflight.request_key,
        authorized_preflight_digest=preflight.digest,
        performed=False,
        status="not_run",
        candidate_artifact=None,
        artifact_postcondition="not_run",
        primary_reason_code="OFFICIAL_CALL_NOT_AUTHORIZED",
        error_code=None,
        evidence_ids=("preflight:" + preflight.digest,),
    )


def periodic_live_payload(
    periodic_dags: Mapping[str, Any],
    schedules: Mapping[str, Any],
    summaries: Mapping[str, Any],
) -> dict[str, Any]:
    """Project the exact live periodic payload at the producer boundary."""

    from tilesight.fused_op_pipeline_wave.periodic_schedule import PeriodicDAG

    return {
        "periodic_dag_digests": tuple(
            (key, _typed_live_digest(value, PeriodicDAG))
            for key, value in periodic_dags.items()
        ),
        "schedules": tuple((key, asdict(value)) for key, value in schedules.items()),
        "summaries": tuple((key, asdict(value)) for key, value in summaries.items()),
    }


def full_native_live_payload(
    *,
    kernel_ir: Any,
    region_ir: Any,
    execution_binding: Any,
    native_result: Any,
    static_structure_digest: str,
    kernel_body_s: float,
    total_s: float,
    per_work_unit_s: float,
    resident_ctas_per_sm: int,
    effective_resident_ctas_per_sm: int,
    waves: int,
) -> dict[str, Any]:
    """Project the exact live native payload at the producer boundary."""

    from tilesight.tilesight_new_api.ir import KernelIR
    from tilesight.tilesight_new_api.native_executor import NativeModelResult
    from tilesight.tilesight_new_api.regions import (
        LoopRegion,
        PhaseRegion,
        SequenceRegion,
    )

    kernel_ir_digest = _typed_live_digest(kernel_ir, KernelIR)
    region_ir_digest = _typed_live_digest_one_of(
        region_ir, (PhaseRegion, SequenceRegion, LoopRegion)
    )
    native_result_digest = _typed_live_digest(native_result, NativeModelResult)
    mirrored_numeric = (
        kernel_body_s,
        total_s,
        per_work_unit_s,
        resident_ctas_per_sm,
        effective_resident_ctas_per_sm,
        waves,
    )
    expected_numeric = (
        native_result.kernel_body_s,
        native_result.total_s,
        native_result.per_work_unit_s,
        native_result.resident_ctas_per_sm,
        native_result.effective_resident_ctas_per_sm,
        native_result.grid.waves,
    )
    if mirrored_numeric != expected_numeric:
        raise ValueError("full-native numeric summary differs from live result")
    return {
        "static_structure_digest": static_structure_digest,
        "kernel_ir_digest": kernel_ir_digest,
        "region_ir_digest": region_ir_digest,
        "native_result_digest": native_result_digest,
        "execution_binding_digest": _digest(execution_binding),
        "kernel_body_s": kernel_body_s,
        "total_s": total_s,
        "per_work_unit_s": per_work_unit_s,
        "resident_ctas_per_sm": resident_ctas_per_sm,
        "effective_resident_ctas_per_sm": effective_resident_ctas_per_sm,
        "waves": waves,
    }


def live_payload_digest(payload: Mapping[str, Any]) -> str:
    """Return the producer witness for one already type-checked live payload."""

    return _digest(
        {
            "projector_id": LIVE_STRUCTURE_PROJECTOR_ID,
            "projector_version": LIVE_STRUCTURE_PROJECTOR_VERSION,
            "payload": payload,
        }
    )


def project_official_artifact(
    preflight: PreflightDecisionV2, artifact: Any
) -> OfficialArtifactMetadata:
    """Project data-only metadata from an actual official artifact container."""

    from tilesight_for_tilelang.model.lowering.results import FullNativeArtifact, PeriodicArtifact

    if type(artifact) not in {PeriodicArtifact, FullNativeArtifact}:
        raise TypeError(
            "official artifact must be PeriodicArtifact or FullNativeArtifact"
        )
    if (
        artifact.producer_request_digest != preflight.request_key.digest
        or artifact.producer_artifact_context_digest
        != preflight.artifact_context_digest
    ):
        raise ValueError("official artifact producer identity differs from preflight")

    if type(artifact) is PeriodicArtifact:
        kind = "periodic"
        payload = periodic_live_payload(
            artifact.periodic_dags, artifact.schedules, artifact.summaries
        )
    elif type(artifact) is FullNativeArtifact:
        kind = "full_native"
        payload = full_native_live_payload(
            kernel_ir=artifact.kernel_ir,
            region_ir=artifact.region_ir,
            execution_binding=artifact.execution_binding,
            native_result=artifact.native_result,
            static_structure_digest=artifact.static_structure_digest,
            kernel_body_s=artifact.kernel_body_s,
            total_s=artifact.total_s,
            per_work_unit_s=artifact.per_work_unit_s,
            resident_ctas_per_sm=artifact.resident_ctas_per_sm,
            effective_resident_ctas_per_sm=(artifact.effective_resident_ctas_per_sm),
            waves=artifact.waves,
        )
        binding_digest = payload["execution_binding_digest"]
        if binding_digest != preflight.execution_binding_digest:
            raise ValueError(
                "official artifact execution binding differs from preflight"
            )
        if (
            artifact.static_structure_digest
            != preflight.official_static_structure_digest
        ):
            raise ValueError("official artifact structure differs from preflight")
    if live_payload_digest(payload) != artifact.producer_live_payload_digest:
        raise ValueError("official artifact differs from its producer payload witness")
    if not preflight.official_call_allowed or kind != preflight.expected_artifact_kind:
        raise ValueError("official artifact kind is not authorized by preflight")
    artifact_digest = _digest(
        {
            "schema_version": "official-artifact/v3",
            "request_digest": preflight.request_key.digest,
            "preflight_digest": preflight.digest,
            "artifact_context_digest": preflight.artifact_context_digest,
            "artifact_kind": kind,
            "payload": payload,
        }
    )
    return OfficialArtifactMetadata(
        artifact_kind=kind,
        artifact_digest=artifact_digest,
        artifact_digest_schema_version="official-artifact/v3",
        artifact_digest_projector_id="tilelang.official-artifact",
        artifact_digest_projector_version="3",
        request_key=preflight.request_key,
        artifact_context_digest=preflight.artifact_context_digest,
        evidence_ids=(
            "preflight:" + preflight.digest,
            "artifact-context:" + preflight.artifact_context_digest,
        ),
    )


def successful_official_outcome(
    preflight: PreflightDecisionV2, artifact: Any
) -> OfficialCallOutcome:
    """Derive an outcome from an artifact bound inside its official producer."""

    from tilesight_for_tilelang.model.lowering.results import FullNativeArtifact, PeriodicArtifact

    if not preflight.official_call_allowed:
        raise ValueError("official success handler requires an authorized preflight")
    if type(artifact) not in {PeriodicArtifact, FullNativeArtifact}:
        raise TypeError(
            "official artifact must be PeriodicArtifact or FullNativeArtifact"
        )
    metadata = project_official_artifact(preflight, artifact)
    outcome = OfficialCallOutcome(
        request_key=preflight.request_key,
        authorized_preflight_digest=preflight.digest,
        performed=True,
        status="succeeded",
        candidate_artifact=metadata,
        artifact_postcondition="passed",
        primary_reason_code="OFFICIAL_CALL_SUCCEEDED",
        error_code=None,
        evidence_ids=("official-call:" + metadata.artifact_digest,),
    )
    return outcome


@dataclass(frozen=True)
class ResultDecisionV2:
    preflight: PreflightDecisionV2
    preflight_digest: str
    outcome: OfficialCallOutcome
    overall_status: str
    artifact_kind: Literal["none", "periodic", "full_native"]
    artifact: OfficialArtifactMetadata | None
    official_call_performed: bool
    primary_reason_code: str
    error_code: str | None
    strict_exit_code: Literal[0, 2, 3]

    def __post_init__(self) -> None:
        if self.preflight_digest != self.preflight.digest:
            raise ValueError("result carries a stale preflight digest")
        if (
            self.outcome.request_key != self.preflight.request_key
            or self.outcome.authorized_preflight_digest != self.preflight_digest
        ):
            raise ValueError("result outcome is not authorized by its preflight")
        if self.official_call_performed != self.outcome.performed:
            raise ValueError("result call-performed flag differs from outcome")
        _require_choice(
            "result overall status",
            self.overall_status,
            (
                "complete",
                "failed",
                "semantic_incomplete",
                "work_incomplete_or_opaque",
                "service_incomplete",
                "capability_unresolved",
                "readiness_incomplete",
                "unsupported_execution",
                "unsupported_scope",
                "topology_or_launch_incomplete",
                "cost_incomplete",
                "execution_incomplete",
            ),
        )
        if self.artifact_kind == "none":
            if self.artifact is not None:
                raise ValueError("no-artifact result cannot publish metadata")
        else:
            if (
                self.artifact is None
                or self.artifact.artifact_kind != self.artifact_kind
            ):
                raise ValueError("result artifact kind differs from metadata")
            if self.artifact != self.outcome.candidate_artifact:
                raise ValueError("result artifact differs from the official outcome")
        if self.overall_status == "complete":
            if (
                self.artifact is None
                or self.error_code is not None
                or self.strict_exit_code != 0
            ):
                raise ValueError("complete result has inconsistent artifact/error/exit")
        elif self.overall_status == "failed":
            if (
                self.artifact is not None
                or self.error_code not in ERROR_CODES
                or self.strict_exit_code != 3
            ):
                raise ValueError("failed result has inconsistent artifact/error/exit")
        elif (
            self.artifact is not None
            or self.error_code is not None
            or self.strict_exit_code != 2
        ):
            raise ValueError("incomplete result has inconsistent artifact/error/exit")
        if self.overall_status == "complete" and not (
            self.preflight.official_call_allowed
            and self.outcome.status == "succeeded"
            and self.outcome.artifact_postcondition == "passed"
        ):
            raise ValueError("complete result lacks a successful authorized outcome")
        if self.overall_status not in {"complete", "failed"} and not (
            not self.preflight.official_call_allowed
            and self.outcome.status == "not_run"
            and self.overall_status == self.preflight.decision_status
        ):
            raise ValueError("incomplete result does not preserve its preflight state")
        _require_text("result primary reason", self.primary_reason_code)

    @property
    def digest(self) -> str:
        return _digest(
            {"schema_version": RESULT_DECISION_SCHEMA_VERSION, **asdict(self)}
        )


def finalize_result_decision(
    preflight: PreflightDecisionV2,
    outcome: OfficialCallOutcome,
    *,
    live_artifact: Any | None = None,
) -> ResultDecisionV2:
    if (
        outcome.request_key != preflight.request_key
        or outcome.authorized_preflight_digest != preflight.digest
    ):
        raise ValueError("official outcome belongs to another preflight")
    if not preflight.official_call_allowed:
        if outcome.status != "not_run" or live_artifact is not None:
            return ResultDecisionV2(
                preflight=preflight,
                preflight_digest=preflight.digest,
                outcome=outcome,
                overall_status="failed",
                artifact_kind="none",
                artifact=None,
                official_call_performed=outcome.performed,
                primary_reason_code="OFFICIAL_CALL_FORBIDDEN",
                error_code="INTERNAL_INVARIANT_VIOLATION",
                strict_exit_code=3,
            )
        return ResultDecisionV2(
            preflight=preflight,
            preflight_digest=preflight.digest,
            outcome=outcome,
            overall_status=preflight.decision_status,
            artifact_kind="none",
            artifact=None,
            official_call_performed=False,
            primary_reason_code=preflight.primary_reason_code,
            error_code=preflight.error_code,
            strict_exit_code=3 if preflight.decision_status == "failed" else 2,
        )
    if outcome.status == "not_run":
        return ResultDecisionV2(
            preflight=preflight,
            preflight_digest=preflight.digest,
            outcome=outcome,
            overall_status="failed",
            artifact_kind="none",
            artifact=None,
            official_call_performed=False,
            primary_reason_code="OFFICIAL_CALL_NOT_RUN",
            error_code="INTERNAL_INVARIANT_VIOLATION",
            strict_exit_code=3,
        )
    if outcome.status == "failed":
        return ResultDecisionV2(
            preflight=preflight,
            preflight_digest=preflight.digest,
            outcome=outcome,
            overall_status="failed",
            artifact_kind="none",
            artifact=None,
            official_call_performed=True,
            primary_reason_code=outcome.primary_reason_code,
            error_code=outcome.error_code,
            strict_exit_code=3,
        )
    candidate = outcome.candidate_artifact
    projected = None
    if live_artifact is not None:
        try:
            projected = project_official_artifact(preflight, live_artifact)
        except (ImportError, OSError, TypeError, ValueError):
            projected = None
    if (
        candidate is None
        or outcome.artifact_postcondition != "passed"
        or candidate.artifact_kind != preflight.expected_artifact_kind
        or candidate.artifact_context_digest != preflight.artifact_context_digest
        or projected != candidate
    ):
        return ResultDecisionV2(
            preflight=preflight,
            preflight_digest=preflight.digest,
            outcome=outcome,
            overall_status="failed",
            artifact_kind="none",
            artifact=None,
            official_call_performed=True,
            primary_reason_code="ARTIFACT_POSTCONDITION_FAILED",
            error_code="ARTIFACT_INVALID",
            strict_exit_code=3,
        )
    return ResultDecisionV2(
        preflight=preflight,
        preflight_digest=preflight.digest,
        outcome=outcome,
        overall_status="complete",
        artifact_kind=candidate.artifact_kind,
        artifact=candidate,
        official_call_performed=True,
        primary_reason_code="OFFICIAL_CALL_COMPLETE",
        error_code=None,
        strict_exit_code=0,
    )


def support_disposition(
    decision: ResultDecisionV2,
    *,
    entry_disposition: str = "concrete_primfunc",
    external_lowering_failed: bool = False,
) -> Literal[
    "supported",
    "partial",
    "unsupported",
    "failed",
    "external_failed",
    "entry_unavailable",
]:
    if entry_disposition == "entry_provider_unavailable":
        return "entry_unavailable"
    if external_lowering_failed:
        return "external_failed"
    if decision.overall_status == "failed":
        return "failed"
    if decision.overall_status in {"unsupported_execution", "unsupported_scope"}:
        return "unsupported"
    if decision.overall_status == "complete":
        return "supported"
    return "partial"


def capability_contract_snapshot() -> dict[str, Any]:
    payload = {
        "schema_version": "stage-a-capability-contract-snapshot/v1",
        "capability_schema_version": CAPABILITY_SCHEMA_VERSION,
        "result_decision_schema_version": RESULT_DECISION_SCHEMA_VERSION,
        "status_registry": _STATUS_ORDER,
        "axis_priority": _AXIS_PRIORITY,
        "scope_side_classification_table_digest": SCOPE_SIDE_CLASSIFICATION_TABLE_DIGEST,
        "diagnostic_resolution_catalog_digest": DIAGNOSTIC_RESOLUTION_CATALOG_DIGEST,
        "demand_projector": (DEMAND_PROJECTOR_ID, DEMAND_PROJECTOR_VERSION),
        "readiness_projector": (READINESS_PROJECTOR_ID, READINESS_PROJECTOR_VERSION),
        "artifact_context_projector": (
            ARTIFACT_CONTEXT_PROJECTOR_ID,
            ARTIFACT_CONTEXT_PROJECTOR_VERSION,
        ),
        "live_structure_projector": (
            LIVE_STRUCTURE_PROJECTOR_ID,
            LIVE_STRUCTURE_PROJECTOR_VERSION,
        ),
        "planning_authority_schema_version": "planning-authority-snapshot/v1",
        "active_planning_authority_digest": ACTIVE_PLANNING_AUTHORITY_DIGEST,
    }
    return {**payload, "snapshot_digest": _digest(payload)}


__all__ = [
    "ACTIVE_PLANNING_AUTHORITY_DIGEST",
    "ARTIFACT_CONTEXT_PROJECTOR_ID",
    "ARTIFACT_CONTEXT_PROJECTOR_VERSION",
    "CAPABILITY_SCHEMA_VERSION",
    "LIVE_STRUCTURE_PROJECTOR_ID",
    "LIVE_STRUCTURE_PROJECTOR_VERSION",
    "SCOPE_SIDE_CLASSIFICATION_TABLE_DIGEST",
    "AccessDemandMembership",
    "AccessServiceView",
    "AlternativeOccurrenceKey",
    "AxisStatusObservation",
    "CapabilityAssessment",
    "CapabilityAssessmentInputs",
    "DiagnosticOccurrence",
    "GuardStep",
    "GuardedAccessOccurrenceKey",
    "GuardedModeledServiceProjection",
    "ModeledServiceAlternative",
    "ModeledServiceFacet",
    "OfficialArtifactMetadata",
    "OfficialCallOutcome",
    "PlanningAuthoritySnapshot",
    "PlanningTokenReceipt",
    "PreflightDecisionV2",
    "PreflightValidationContext",
    "ReadinessReportEnvelopeV2",
    "RequestMembershipLedger",
    "ResolvedDiagnosticImpact",
    "ResultDecisionV2",
    "ResultObservationsV2",
    "ServiceConsumptionEntry",
    "ServiceDemandKey",
    "SymbolicExpr",
    "build_capability_assessment",
    "canonical_request_id",
    "capability_contract_snapshot",
    "derive_preflight",
    "finalize_result_decision",
    "not_run_outcome",
    "project_official_artifact",
    "static_observation_digest",
    "successful_official_outcome",
    "support_disposition",
    "validate_capability_assessment",
    "wrap_readiness_report",
]
