"""Pure tri-state evaluation for versioned catalog relation conditions."""

from __future__ import annotations

import re

from ..types import (
    CATALOG_SCHEMA_VERSION,
    AllOf,
    Always,
    AnyOf,
    Condition,
    FieldDescriptor,
    FieldValueKind,
    Not,
    PredicateOperator,
    RelationPredicate,
)
from .types import ConditionResult, FieldEvidence

_VERSION_PATTERN = re.compile(r"(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)")


class ConditionEvaluationError(ValueError):
    """The condition or bound field registry is structurally invalid."""


def _version(value: str, label: str) -> tuple[int, int]:
    if type(value) is not str:
        raise ConditionEvaluationError(f"{label} must be a schema version string")
    match = _VERSION_PATTERN.fullmatch(value)
    if match is None:
        raise ConditionEvaluationError(f"invalid {label} {value!r}")
    return int(match.group("major")), int(match.group("minor"))


def _field_python_type(kind: FieldValueKind) -> type[str | int | bool]:
    return {
        FieldValueKind.STRING: str,
        FieldValueKind.INTEGER: int,
        FieldValueKind.BOOLEAN: bool,
    }[kind]


def _validate_bound_version(catalog_schema_version: str) -> tuple[int, int]:
    bound = _version(catalog_schema_version, "catalog schema version")
    current = _version(CATALOG_SCHEMA_VERSION, "active catalog schema version")
    if bound[0] != current[0]:
        raise ConditionEvaluationError(
            f"unsupported catalog schema major {bound[0]}, expected {current[0]}"
        )
    if bound[1] > current[1]:
        raise ConditionEvaluationError(
            f"catalog schema {catalog_schema_version} is newer than supported "
            f"{CATALOG_SCHEMA_VERSION}"
        )
    return bound


def _index_fields(
    descriptors: tuple[FieldDescriptor, ...], bound: tuple[int, int]
) -> dict[str, FieldDescriptor]:
    if type(descriptors) is not tuple or any(
        type(item) is not FieldDescriptor for item in descriptors
    ):
        raise TypeError("field_descriptors must be a tuple of FieldDescriptor")
    result: dict[str, FieldDescriptor] = {}
    for descriptor in descriptors:
        if descriptor.id in result:
            raise ConditionEvaluationError(
                f"duplicate field descriptor {descriptor.id!r}"
            )
        if (
            _version(
                descriptor.added_in_catalog_schema,
                f"{descriptor.id} added_in_catalog_schema",
            )
            <= bound
        ):
            result[descriptor.id] = descriptor
    return result


def _index_evidence(
    evidence: tuple[FieldEvidence, ...],
) -> dict[tuple[str, str], FieldEvidence]:
    if type(evidence) is not tuple or any(
        type(item) is not FieldEvidence for item in evidence
    ):
        raise TypeError("field_evidence must be a tuple of FieldEvidence")
    result: dict[tuple[str, str], FieldEvidence] = {}
    for item in evidence:
        if item.identity in result:
            raise ConditionEvaluationError(
                "duplicate field evidence for "
                f"{item.field_id!r} at {item.evidence_stage.value!r}"
            )
        result[item.identity] = item
    return result


def _validate_predicate(
    predicate: RelationPredicate, descriptor: FieldDescriptor
) -> None:
    if predicate.operator not in descriptor.allowed_operators:
        raise ConditionEvaluationError(
            f"operator {predicate.operator.value!r} is not allowed for "
            f"{descriptor.id!r}"
        )
    if predicate.evidence_stage not in descriptor.evidence_stages:
        raise ConditionEvaluationError(
            f"evidence stage {predicate.evidence_stage.value!r} is not allowed "
            f"for {descriptor.id!r}"
        )
    if predicate.operator is PredicateOperator.EXISTS:
        return
    expected = _field_python_type(descriptor.value_kind)
    values = (
        predicate.value
        if predicate.operator is PredicateOperator.IN
        else (predicate.value,)
    )
    if any(type(value) is not expected for value in values):
        raise ConditionEvaluationError(
            f"predicate value type does not match {descriptor.value_kind.value!r} "
            f"field {descriptor.id!r}"
        )


def _evaluate(
    condition: Condition,
    fields: dict[str, FieldDescriptor],
    evidence: dict[tuple[str, str], FieldEvidence],
) -> ConditionResult:
    if type(condition) is Always:
        return ConditionResult.PROVED
    if type(condition) is RelationPredicate:
        descriptor = fields.get(condition.field_id)
        if descriptor is None:
            raise ConditionEvaluationError(
                f"condition field {condition.field_id!r} is not defined by the "
                "bound catalog schema"
            )
        _validate_predicate(condition, descriptor)
        item = evidence.get((condition.field_id, condition.evidence_stage.value))
        if item is None:
            return ConditionResult.UNRESOLVED
        expected = _field_python_type(descriptor.value_kind)
        if type(item.value) is not expected:
            raise ConditionEvaluationError(
                f"evidence value type does not match {descriptor.value_kind.value!r} "
                f"field {descriptor.id!r}"
            )
        if condition.operator is PredicateOperator.EXISTS:
            return ConditionResult.PROVED
        if condition.operator is PredicateOperator.EQ:
            matches = item.value == condition.value
        elif condition.operator is PredicateOperator.NE:
            matches = item.value != condition.value
        else:
            matches = item.value in condition.value
        return ConditionResult.PROVED if matches else ConditionResult.DISPROVED
    if type(condition) is Not:
        result = _evaluate(condition.predicate, fields, evidence)
        if result is ConditionResult.PROVED:
            return ConditionResult.DISPROVED
        if result is ConditionResult.DISPROVED:
            return ConditionResult.PROVED
        return ConditionResult.UNRESOLVED
    if type(condition) is AllOf:
        results = tuple(
            _evaluate(item, fields, evidence) for item in condition.predicates
        )
        if ConditionResult.DISPROVED in results:
            return ConditionResult.DISPROVED
        if all(item is ConditionResult.PROVED for item in results):
            return ConditionResult.PROVED
        return ConditionResult.UNRESOLVED
    if type(condition) is AnyOf:
        results = tuple(
            _evaluate(item, fields, evidence) for item in condition.predicates
        )
        if ConditionResult.PROVED in results:
            return ConditionResult.PROVED
        if all(item is ConditionResult.DISPROVED for item in results):
            return ConditionResult.DISPROVED
        return ConditionResult.UNRESOLVED
    raise TypeError(f"unsupported condition node {type(condition).__name__}")


def evaluate_condition(
    condition: Condition,
    field_descriptors: tuple[FieldDescriptor, ...],
    field_evidence: tuple[FieldEvidence, ...],
    *,
    catalog_schema_version: str = CATALOG_SCHEMA_VERSION,
) -> ConditionResult:
    """Evaluate one condition without guessing absent or dynamic evidence.

    An unknown field is a schema error.  A known field with no evidence at the
    requested stage is unresolved.  Composite nodes use strong Kleene logic.
    """

    if type(condition) not in (Always, RelationPredicate, AllOf, AnyOf, Not):
        raise TypeError(f"unsupported condition node {type(condition).__name__}")
    bound = _validate_bound_version(catalog_schema_version)
    fields = _index_fields(field_descriptors, bound)
    evidence = _index_evidence(field_evidence)
    return _evaluate(condition, fields, evidence)


__all__ = ["ConditionEvaluationError", "evaluate_condition"]
