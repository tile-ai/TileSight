"""Frozen metadata contracts for the adapter maintainability catalog.

These objects describe upstream surfaces, executable adapter components, and
hardening obligations.  They do not participate in kernel analysis routing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeAlias

CATALOG_SCHEMA_VERSION = "1.0"
_SCHEMA_VERSION_PATTERN = re.compile(r"(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)")


class FallbackPolicy(str, Enum):
    REJECT = "reject"
    SEMANTIC_OPAQUE_PARTIAL = "semantic_opaque_partial"
    PHYSICAL_UNKNOWN_PARTIAL = "physical_unknown_partial"
    SCHEDULE_UNRESOLVED_PARTIAL = "schedule_unresolved_partial"
    COST_UNAVAILABLE = "cost_unavailable"


class CouplingClass(str, Enum):
    CORE_CONTRACT = "core_contract"
    TILELANG_PYTHON_API = "tilelang_python_api"
    TILELANG_SEMANTIC_TIR = "tilelang_semantic_tir"
    TILELANG_LOWERING = "tilelang_lowering"
    CUDA_ARTIFACT = "cuda_artifact"
    BINARY_RUNTIME = "binary_runtime"
    TILESIGHT_BACKEND = "tilesight_backend"
    LEGACY_COMPATIBILITY = "legacy_compatibility"


class SelectorKind(str, Enum):
    TIR_CALL = "tir_call"
    OP_ATTRIBUTE = "op_attribute"
    EXECUTABLE_PATTERN = "executable_pattern"
    TEMPLATE_SIGNATURE = "template_signature"
    RUNTIME_FIELD = "runtime_field"


class ProviderMode(str, Enum):
    CALLABLE_MEMBERSHIP = "callable_membership"
    PYTHON_OBJECT = "python_object"
    SOURCE_ANCHOR = "source_anchor"


class ArtifactLevel(str, Enum):
    LOWERED_TIR = "lowered_tir"
    GENERATED_CUDA = "generated_cuda"
    GENERATED_CUDA_INLINE_PTX = "generated_cuda_inline_ptx"
    PTX = "ptx"
    BINARY_METADATA = "binary_metadata"
    RUNTIME_QUERY = "runtime_query"
    SASS = "sass"


class RelationKind(str, Enum):
    EMITS = "emits"
    DECODED_AS = "decoded_as"
    MAY_LOWER_TO = "may_lower_to"
    INTRODUCED_BY_PASS = "introduced_by_pass"
    RENDERED_AS = "rendered_as"
    BOUND_AS_EVIDENCE = "bound_as_evidence"
    VALIDATED_BY = "validated_by"


class OriginKind(str, Enum):
    USER_EXPLICIT = "user_explicit"
    SEMANTIC_BUILDER = "semantic_builder"
    LOWERING_SELECTED = "lowering_selected"
    LOWERING_INTRODUCED = "lowering_introduced"
    CODEGEN_RENDERED = "codegen_rendered"
    BINARY_REPORTED = "binary_reported"
    RUNTIME_REPORTED = "runtime_reported"


class EvidenceStage(str, Enum):
    ANALYSIS_INPUT = "analysis_input"
    SEMANTIC_FACT = "semantic_fact"
    SEMANTIC_DERIVED = "semantic_derived"
    LOWERED_TIR = "lowered_tir"
    GENERATED_ARTIFACT = "generated_artifact"
    BINARY_METADATA = "binary_metadata"
    RUNTIME_QUERY = "runtime_query"


class PredicateOperator(str, Enum):
    EQ = "eq"
    NE = "ne"
    IN = "in"
    EXISTS = "exists"


class FieldValueKind(str, Enum):
    STRING = "string"
    INTEGER = "integer"
    BOOLEAN = "boolean"


class ComponentKind(str, Enum):
    SEMANTIC_EXTRACTOR = "semantic_extractor"
    SEMANTIC_DECODER = "semantic_decoder"
    PHYSICAL_EXTRACTOR = "physical_extractor"
    PROJECTOR = "projector"
    VALIDATOR = "validator"
    COST_COMPONENT = "cost_component"
    LEGACY_BRIDGE = "legacy_bridge"


class TestEvidenceKind(str, Enum):
    SYNTHETIC_NEGATIVE = "synthetic_negative"
    SYNTHETIC_POSITIVE = "synthetic_positive"
    REAL_KERNEL = "real_kernel"


_ID_PATTERNS = {
    "surface": re.compile(r"^TL\.(?:SEM|PHY)(?:\.[A-Z0-9_]+)+\.V[1-9]\d*$"),
    "selector": re.compile(r"^SELECTOR(?:\.[A-Z0-9_]+)+\.V[1-9]\d*$"),
    "component": re.compile(
        r"^(?:SEM|PHY|SCH|CONTRACT|COST|COMPAT)(?:\.[A-Z0-9_]+)+\.V[1-9]\d*$"
    ),
    "family": re.compile(
        r"^FAMILY\.(?:SEM|PHY|SCH|COST|CORE)(?:\.[A-Z0-9_]+)+\.V[1-9]\d*$"
    ),
    "rule": re.compile(r"^(?:SEM|PHY|SCH|COST|CORE)(?:\.[A-Z0-9_]+)+\.\d{3}$"),
    "relation": re.compile(r"^REL(?:\.[A-Z0-9_]+)+\.V[1-9]\d*$"),
    "field": re.compile(r"^FIELD(?:\.[A-Z0-9_]+)+\.V[1-9]\d*$"),
    "test": re.compile(r"^TEST(?:\.[A-Z0-9_]+)+\.\d{3}$"),
    "gate": re.compile(r"^GATE(?:\.[A-Z0-9_]+)+\.V[1-9]\d*$"),
    "coverage": re.compile(r"^COVERAGE(?:\.[A-Z0-9_]+)+\.V[1-9]\d*$"),
}


def require_catalog_id(value: str, kind: str) -> None:
    if type(value) is not str or _ID_PATTERNS[kind].fullmatch(value) is None:
        raise ValueError(f"invalid {kind} catalog ID {value!r}")


def _require_text(value: str, label: str) -> None:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{label} must be normalized non-empty text")


def _schema_version(value: str, label: str) -> tuple[int, int]:
    _require_text(value, label)
    match = _SCHEMA_VERSION_PATTERN.fullmatch(value)
    if match is None:
        raise ValueError(f"{label} must be a major.minor schema version")
    return int(match.group("major")), int(match.group("minor"))


def _require_unique(
    values: tuple[str, ...], label: str, *, nonempty: bool = False
) -> None:
    if type(values) is not tuple or any(
        type(item) is not str or not item for item in values
    ):
        raise TypeError(f"{label} must be a tuple of non-empty strings")
    if nonempty and not values:
        raise ValueError(f"{label} cannot be empty")
    if len(values) != len(set(values)):
        raise ValueError(f"{label} cannot contain duplicates")


def _require_enum(value: Any, enum_type: type[Enum], label: str) -> None:
    if type(value) is not enum_type:
        raise TypeError(f"{label} must be exactly {enum_type.__name__}")


def _require_predicate_scalar(value: Any, label: str) -> None:
    if value is None or type(value) in {str, int, bool}:
        return
    raise TypeError(f"{label} must be canonical null/string/integer/boolean data")


@dataclass(frozen=True)
class SourceLocator:
    repository: str
    revision: str
    relative_path: str
    symbol: str
    locator_kind: str = "source_symbol"

    def __post_init__(self) -> None:
        for label in (
            "repository",
            "revision",
            "relative_path",
            "symbol",
            "locator_kind",
        ):
            _require_text(getattr(self, label), f"SourceLocator.{label}")
        if self.relative_path.startswith(("/", "\\")) or ":\\" in self.relative_path:
            raise ValueError("SourceLocator.relative_path must be repository-relative")


@dataclass(frozen=True)
class SelectorRef:
    id: str
    kind: SelectorKind
    value: str
    provider_symbol: str
    provider_mode: ProviderMode

    def __post_init__(self) -> None:
        require_catalog_id(self.id, "selector")
        _require_enum(self.kind, SelectorKind, "SelectorRef.kind")
        _require_text(self.value, "SelectorRef.value")
        _require_text(self.provider_symbol, "SelectorRef.provider_symbol")
        _require_enum(self.provider_mode, ProviderMode, "SelectorRef.provider_mode")


@dataclass(frozen=True)
class Always:
    pass


@dataclass(frozen=True)
class RelationPredicate:
    field_id: str
    operator: PredicateOperator
    value: Any
    evidence_stage: EvidenceStage

    def __post_init__(self) -> None:
        require_catalog_id(self.field_id, "field")
        _require_enum(self.operator, PredicateOperator, "RelationPredicate.operator")
        _require_enum(
            self.evidence_stage, EvidenceStage, "RelationPredicate.evidence_stage"
        )
        if self.operator is PredicateOperator.EXISTS:
            if self.value is not None:
                raise ValueError("exists predicate value must be null")
            return
        if self.operator is PredicateOperator.IN:
            if type(self.value) is not tuple or not self.value:
                raise TypeError("in predicate value must be a non-empty tuple")
            for item in self.value:
                _require_predicate_scalar(item, "RelationPredicate.value item")
            if len({type(item) for item in self.value}) != 1:
                raise TypeError("in predicate values must have one exact scalar type")
            return
        _require_predicate_scalar(self.value, "RelationPredicate.value")
        if self.value is None:
            raise TypeError("eq/ne predicate value cannot be null")


Condition: TypeAlias = "Always | RelationPredicate | AllOf | AnyOf | Not"


def _require_conditions(values: tuple[Condition, ...], label: str) -> None:
    if type(values) is not tuple or not values:
        raise ValueError(f"{label} must be a non-empty tuple")
    allowed = (Always, RelationPredicate, AllOf, AnyOf, Not)
    if any(type(item) not in allowed for item in values):
        raise TypeError(f"{label} contains an unsupported condition node")


@dataclass(frozen=True)
class AllOf:
    predicates: tuple[Condition, ...]

    def __post_init__(self) -> None:
        _require_conditions(self.predicates, "AllOf.predicates")


@dataclass(frozen=True)
class AnyOf:
    predicates: tuple[Condition, ...]

    def __post_init__(self) -> None:
        _require_conditions(self.predicates, "AnyOf.predicates")


@dataclass(frozen=True)
class Not:
    predicate: Condition

    def __post_init__(self) -> None:
        if type(self.predicate) not in (Always, RelationPredicate, AllOf, AnyOf, Not):
            raise TypeError("Not.predicate contains an unsupported condition node")


@dataclass(frozen=True)
class FieldDescriptor:
    id: str
    value_kind: FieldValueKind
    evidence_stages: tuple[EvidenceStage, ...]
    allowed_operators: tuple[PredicateOperator, ...]
    added_in_catalog_schema: str = CATALOG_SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_catalog_id(self.id, "field")
        _require_enum(self.value_kind, FieldValueKind, "FieldDescriptor.value_kind")
        if type(self.evidence_stages) is not tuple or not self.evidence_stages:
            raise ValueError("FieldDescriptor.evidence_stages cannot be empty")
        if any(type(item) is not EvidenceStage for item in self.evidence_stages):
            raise TypeError(
                "FieldDescriptor.evidence_stages must contain EvidenceStage"
            )
        if len(self.evidence_stages) != len(set(self.evidence_stages)):
            raise ValueError(
                "FieldDescriptor.evidence_stages cannot contain duplicates"
            )
        if type(self.allowed_operators) is not tuple or not self.allowed_operators:
            raise ValueError("FieldDescriptor.allowed_operators cannot be empty")
        if any(type(item) is not PredicateOperator for item in self.allowed_operators):
            raise TypeError(
                "FieldDescriptor.allowed_operators must contain PredicateOperator"
            )
        if len(self.allowed_operators) != len(set(self.allowed_operators)):
            raise ValueError(
                "FieldDescriptor.allowed_operators cannot contain duplicates"
            )
        added = _schema_version(
            self.added_in_catalog_schema, "FieldDescriptor.added_in_catalog_schema"
        )
        if added > _schema_version(CATALOG_SCHEMA_VERSION, "CATALOG_SCHEMA_VERSION"):
            raise ValueError(
                "FieldDescriptor cannot be added after the active catalog schema"
            )


@dataclass(frozen=True)
class TileLangSurface:
    id: str
    upstream_revision: str
    selectors: tuple[SelectorRef, ...]
    authority_refs: tuple[SourceLocator, ...]
    emitted_fact_kinds: tuple[str, ...]
    producer_component_ids: tuple[str, ...]
    fallback: FallbackPolicy
    coupling: CouplingClass = CouplingClass.TILELANG_SEMANTIC_TIR

    def __post_init__(self) -> None:
        require_catalog_id(self.id, "surface")
        if not self.id.startswith("TL.SEM."):
            raise ValueError("TileLangSurface ID must use TL.SEM")
        _require_text(self.upstream_revision, "TileLangSurface.upstream_revision")
        if type(self.selectors) is not tuple or not self.selectors:
            raise ValueError("TileLangSurface.selectors cannot be empty")
        if any(type(item) is not SelectorRef for item in self.selectors):
            raise TypeError("TileLangSurface.selectors must contain SelectorRef")
        if type(self.authority_refs) is not tuple or not self.authority_refs:
            raise ValueError("TileLangSurface.authority_refs cannot be empty")
        if any(type(item) is not SourceLocator for item in self.authority_refs):
            raise TypeError("TileLangSurface.authority_refs must contain SourceLocator")
        _require_unique(
            self.emitted_fact_kinds, "TileLangSurface.emitted_fact_kinds", nonempty=True
        )
        _require_unique(
            self.producer_component_ids,
            "TileLangSurface.producer_component_ids",
            nonempty=True,
        )
        _require_enum(self.fallback, FallbackPolicy, "TileLangSurface.fallback")
        _require_enum(self.coupling, CouplingClass, "TileLangSurface.coupling")


@dataclass(frozen=True)
class ArtifactInstructionSurface:
    id: str
    architecture: str
    artifact_level: ArtifactLevel
    checkpoint_kind: str
    selectors: tuple[SelectorRef, ...]
    authority_refs: tuple[SourceLocator, ...]
    canonical_fingerprint_families: tuple[str, ...]
    emitted_physical_kinds: tuple[str, ...]
    extractor_component_ids: tuple[str, ...]
    fallback: FallbackPolicy
    coupling: CouplingClass = CouplingClass.CUDA_ARTIFACT

    def __post_init__(self) -> None:
        require_catalog_id(self.id, "surface")
        if not self.id.startswith("TL.PHY."):
            raise ValueError("ArtifactInstructionSurface ID must use TL.PHY")
        _require_text(self.architecture, "ArtifactInstructionSurface.architecture")
        _require_enum(
            self.artifact_level,
            ArtifactLevel,
            "ArtifactInstructionSurface.artifact_level",
        )
        _require_text(
            self.checkpoint_kind, "ArtifactInstructionSurface.checkpoint_kind"
        )
        if type(self.selectors) is not tuple or not self.selectors:
            raise ValueError("ArtifactInstructionSurface.selectors cannot be empty")
        if any(type(item) is not SelectorRef for item in self.selectors):
            raise TypeError(
                "ArtifactInstructionSurface.selectors must contain SelectorRef"
            )
        if type(self.authority_refs) is not tuple or not self.authority_refs:
            raise ValueError(
                "ArtifactInstructionSurface.authority_refs cannot be empty"
            )
        if any(type(item) is not SourceLocator for item in self.authority_refs):
            raise TypeError(
                "ArtifactInstructionSurface.authority_refs must contain SourceLocator"
            )
        _require_unique(
            self.canonical_fingerprint_families,
            "ArtifactInstructionSurface.canonical_fingerprint_families",
            nonempty=True,
        )
        _require_unique(
            self.emitted_physical_kinds,
            "ArtifactInstructionSurface.emitted_physical_kinds",
            nonempty=True,
        )
        _require_unique(
            self.extractor_component_ids,
            "ArtifactInstructionSurface.extractor_component_ids",
            nonempty=True,
        )
        _require_enum(
            self.fallback, FallbackPolicy, "ArtifactInstructionSurface.fallback"
        )
        _require_enum(
            self.coupling, CouplingClass, "ArtifactInstructionSurface.coupling"
        )


@dataclass(frozen=True)
class RuleFamily:
    id: str
    title: str
    rationale: str
    coupling: CouplingClass

    def __post_init__(self) -> None:
        require_catalog_id(self.id, "family")
        _require_text(self.title, "RuleFamily.title")
        _require_text(self.rationale, "RuleFamily.rationale")
        _require_enum(self.coupling, CouplingClass, "RuleFamily.coupling")


@dataclass(frozen=True)
class HardeningRule:
    id: str
    family_id: str
    layer: str
    statement: str
    authority_fact_kinds: tuple[str, ...]
    producer_component_ids: tuple[str, ...]
    projector_component_ids: tuple[str, ...]
    validator_component_ids: tuple[str, ...]
    diagnostic_codes: tuple[str, ...]
    failure_policy: FallbackPolicy
    tilelang_surface_ids: tuple[str, ...] = ()
    artifact_surface_ids: tuple[str, ...] = ()
    test_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require_catalog_id(self.id, "rule")
        require_catalog_id(self.family_id, "family")
        _require_text(self.layer, "HardeningRule.layer")
        _require_text(self.statement, "HardeningRule.statement")
        _require_unique(
            self.authority_fact_kinds,
            "HardeningRule.authority_fact_kinds",
            nonempty=True,
        )
        _require_unique(
            self.producer_component_ids, "HardeningRule.producer_component_ids"
        )
        _require_unique(
            self.projector_component_ids, "HardeningRule.projector_component_ids"
        )
        _require_unique(
            self.validator_component_ids,
            "HardeningRule.validator_component_ids",
            nonempty=True,
        )
        _require_unique(
            self.diagnostic_codes, "HardeningRule.diagnostic_codes", nonempty=True
        )
        if any(
            re.fullmatch(r"[A-Z][A-Z0-9_]+", item) is None
            for item in self.diagnostic_codes
        ):
            raise ValueError(
                "HardeningRule.diagnostic_codes must be normalized uppercase identities"
            )
        _require_enum(
            self.failure_policy, FallbackPolicy, "HardeningRule.failure_policy"
        )
        _require_unique(self.tilelang_surface_ids, "HardeningRule.tilelang_surface_ids")
        _require_unique(self.artifact_surface_ids, "HardeningRule.artifact_surface_ids")
        _require_unique(self.test_ids, "HardeningRule.test_ids", nonempty=True)


@dataclass(frozen=True)
class ComponentDescriptor:
    id: str
    kind: ComponentKind
    entrypoint_symbol: str
    implementation_symbols: tuple[str, ...]
    version: str
    consumes: tuple[str, ...]
    emits: tuple[str, ...]
    coupling: CouplingClass

    def __post_init__(self) -> None:
        require_catalog_id(self.id, "component")
        _require_enum(self.kind, ComponentKind, "ComponentDescriptor.kind")
        _require_text(self.entrypoint_symbol, "ComponentDescriptor.entrypoint_symbol")
        _require_unique(
            self.implementation_symbols, "ComponentDescriptor.implementation_symbols"
        )
        _require_text(self.version, "ComponentDescriptor.version")
        _require_unique(self.consumes, "ComponentDescriptor.consumes")
        _require_unique(self.emits, "ComponentDescriptor.emits", nonempty=True)
        _require_enum(self.coupling, CouplingClass, "ComponentDescriptor.coupling")


@dataclass(frozen=True)
class SurfaceRelation:
    id: str
    source_ids: tuple[str, ...]
    target_ids: tuple[str, ...]
    relation_kind: RelationKind
    origin_kind: OriginKind
    condition: Condition
    authority_refs: tuple[SourceLocator, ...]
    evidence_gate_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require_catalog_id(self.id, "relation")
        _require_unique(self.source_ids, "SurfaceRelation.source_ids", nonempty=True)
        _require_unique(self.target_ids, "SurfaceRelation.target_ids", nonempty=True)
        _require_enum(self.relation_kind, RelationKind, "SurfaceRelation.relation_kind")
        _require_enum(self.origin_kind, OriginKind, "SurfaceRelation.origin_kind")
        if type(self.condition) not in (Always, RelationPredicate, AllOf, AnyOf, Not):
            raise TypeError("SurfaceRelation.condition contains an unsupported node")
        if type(self.authority_refs) is not tuple or not self.authority_refs:
            raise ValueError("SurfaceRelation.authority_refs cannot be empty")
        if any(type(item) is not SourceLocator for item in self.authority_refs):
            raise TypeError("SurfaceRelation.authority_refs must contain SourceLocator")
        _require_unique(self.evidence_gate_ids, "SurfaceRelation.evidence_gate_ids")


@dataclass(frozen=True)
class TestDescriptor:
    id: str
    unittest_symbol: str
    rule_ids: tuple[str, ...]
    expected_policy: FallbackPolicy
    evidence_kind: TestEvidenceKind

    def __post_init__(self) -> None:
        require_catalog_id(self.id, "test")
        _require_text(self.unittest_symbol, "TestDescriptor.unittest_symbol")
        _require_unique(self.rule_ids, "TestDescriptor.rule_ids", nonempty=True)
        _require_enum(
            self.expected_policy, FallbackPolicy, "TestDescriptor.expected_policy"
        )
        _require_enum(
            self.evidence_kind, TestEvidenceKind, "TestDescriptor.evidence_kind"
        )


@dataclass(frozen=True)
class KernelGateDescriptor:
    id: str
    runner_symbol: str
    surface_ids: tuple[str, ...]
    rule_ids: tuple[str, ...]
    component_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        require_catalog_id(self.id, "gate")
        _require_text(self.runner_symbol, "KernelGateDescriptor.runner_symbol")
        _require_unique(
            self.surface_ids, "KernelGateDescriptor.surface_ids", nonempty=True
        )
        _require_unique(self.rule_ids, "KernelGateDescriptor.rule_ids")
        _require_unique(
            self.component_ids, "KernelGateDescriptor.component_ids", nonempty=True
        )


@dataclass(frozen=True)
class KernelCoverageDescriptor:
    id: str
    kernel_kind: str
    surface_ids: tuple[str, ...]
    relation_ids: tuple[str, ...]
    component_ids: tuple[str, ...]
    rule_ids: tuple[str, ...]
    gate_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        require_catalog_id(self.id, "coverage")
        _require_text(self.kernel_kind, "KernelCoverageDescriptor.kernel_kind")
        _require_unique(
            self.surface_ids, "KernelCoverageDescriptor.surface_ids", nonempty=True
        )
        _require_unique(
            self.relation_ids, "KernelCoverageDescriptor.relation_ids", nonempty=True
        )
        _require_unique(
            self.component_ids, "KernelCoverageDescriptor.component_ids", nonempty=True
        )
        _require_unique(
            self.rule_ids, "KernelCoverageDescriptor.rule_ids", nonempty=True
        )
        _require_unique(
            self.gate_ids, "KernelCoverageDescriptor.gate_ids", nonempty=True
        )


def condition_field_ids(condition: Condition) -> tuple[str, ...]:
    if type(condition) is RelationPredicate:
        return (condition.field_id,)
    if type(condition) in (AllOf, AnyOf):
        return tuple(
            field_id
            for item in condition.predicates
            for field_id in condition_field_ids(item)
        )
    if type(condition) is Not:
        return condition_field_ids(condition.predicate)
    return ()


__all__ = [
    "CATALOG_SCHEMA_VERSION",
    "AllOf",
    "Always",
    "AnyOf",
    "ArtifactInstructionSurface",
    "ArtifactLevel",
    "ComponentDescriptor",
    "ComponentKind",
    "Condition",
    "CouplingClass",
    "EvidenceStage",
    "FallbackPolicy",
    "FieldDescriptor",
    "FieldValueKind",
    "HardeningRule",
    "KernelCoverageDescriptor",
    "KernelGateDescriptor",
    "Not",
    "OriginKind",
    "PredicateOperator",
    "ProviderMode",
    "RelationKind",
    "RelationPredicate",
    "RuleFamily",
    "SelectorKind",
    "SelectorRef",
    "SourceLocator",
    "SurfaceRelation",
    "TestDescriptor",
    "TestEvidenceKind",
    "TileLangSurface",
    "condition_field_ids",
    "require_catalog_id",
]
