"""Catalog reference, provider, and Stage-A baseline postconditions."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .facts import STAGE_A_FACT_KINDS, fact_kind_compatible
from .providers import resolve_python_symbol, selector_runtime_payload
from .registry import CatalogRegistry
from .types import (
    ArtifactInstructionSurface,
    FallbackPolicy,
    FieldValueKind,
    PredicateOperator,
    RelationPredicate,
    TestEvidenceKind,
    TileLangSurface,
    condition_field_ids,
)


@dataclass(frozen=True)
class CatalogIssue:
    code: str
    message: str
    object_id: str | None = None
    severity: str = "error"


@dataclass(frozen=True)
class CatalogValidationReport:
    issues: tuple[CatalogIssue, ...]

    @property
    def valid(self) -> bool:
        return not any(item.severity == "error" for item in self.issues)

    def require_valid(self) -> None:
        if not self.valid:
            summary = "; ".join(
                f"{item.code}[{item.object_id or '-'}]: {item.message}"
                for item in self.issues
                if item.severity == "error"
            )
            raise ValueError(f"invalid maintainability catalog: {summary}")


def _issue(code: str, message: str, object_id: str | None = None) -> CatalogIssue:
    return CatalogIssue(code, message, object_id)


def _predicate_nodes(condition: Any) -> tuple[RelationPredicate, ...]:
    if type(condition) is RelationPredicate:
        return (condition,)
    predicates = getattr(condition, "predicates", None)
    if type(predicates) is tuple:
        return tuple(item for child in predicates for item in _predicate_nodes(child))
    predicate = getattr(condition, "predicate", None)
    return () if predicate is None else _predicate_nodes(predicate)


def _value_matches_field(
    predicate: RelationPredicate, value_kind: FieldValueKind
) -> bool:
    values = (
        predicate.value
        if predicate.operator is PredicateOperator.IN
        else (predicate.value,)
    )
    if predicate.operator is PredicateOperator.EXISTS:
        return True
    expected_type = {
        FieldValueKind.STRING: str,
        FieldValueKind.INTEGER: int,
        FieldValueKind.BOOLEAN: bool,
    }[value_kind]
    return all(type(item) is expected_type for item in values)


def validate_catalog(registry: CatalogRegistry) -> CatalogValidationReport:
    issues: list[CatalogIssue] = []
    surface_ids = {item.id for item in registry.surfaces()}
    component_ids = {item.id for item in registry.components()}
    family_ids = {item.id for item in registry.rule_families()}
    rule_ids = {item.id for item in registry.rules()}
    gate_ids = {item.id for item in registry.gates()}
    relation_ids = {item.id for item in registry.relations()}
    selector_owners: dict[str, str] = {}
    provider_owners: dict[tuple[str, str, str], tuple[str, str]] = {}
    diagnostic_owners: dict[str, str] = {}

    for component in registry.components():
        for symbol in (component.entrypoint_symbol, *component.implementation_symbols):
            try:
                resolve_python_symbol(symbol)
            except (AttributeError, ImportError, ModuleNotFoundError) as error:
                issues.append(
                    _issue(
                        "CATALOG_COMPONENT_SYMBOL_UNRESOLVED",
                        f"cannot resolve {symbol!r}: {error}",
                        component.id,
                    )
                )
        for consumed in component.consumes:
            if consumed.startswith("TL.") and consumed not in surface_ids:
                issues.append(
                    _issue(
                        "CATALOG_COMPONENT_SURFACE_UNKNOWN",
                        f"component consumes unknown surface {consumed!r}",
                        component.id,
                    )
                )
        for fact_kind in (*component.consumes, *component.emits):
            if fact_kind.startswith("TL."):
                continue
            if fact_kind not in STAGE_A_FACT_KINDS:
                issues.append(
                    _issue(
                        "CATALOG_COMPONENT_FACT_KIND_UNKNOWN",
                        f"component uses unregistered fact kind {fact_kind!r}",
                        component.id,
                    )
                )

    for surface in registry.surfaces():
        component_refs = (
            surface.producer_component_ids
            if type(surface) is TileLangSurface
            else surface.extractor_component_ids
        )
        for component_id in component_refs:
            if component_id not in component_ids:
                issues.append(
                    _issue(
                        "CATALOG_SURFACE_COMPONENT_UNKNOWN",
                        f"surface references unknown component {component_id!r}",
                        surface.id,
                    )
                )
        available_outputs = {
            fact_kind
            for component_id in component_refs
            if component_id in component_ids
            for fact_kind in registry.get_component(component_id).emits
        }
        declared_outputs = (
            surface.emitted_fact_kinds
            if type(surface) is TileLangSurface
            else surface.emitted_physical_kinds
        )
        for fact_kind in declared_outputs:
            if fact_kind not in STAGE_A_FACT_KINDS:
                issues.append(
                    _issue(
                        "CATALOG_SURFACE_FACT_KIND_UNKNOWN",
                        f"surface declares unregistered fact kind {fact_kind!r}",
                        surface.id,
                    )
                )
            if fact_kind not in available_outputs:
                issues.append(
                    _issue(
                        "CATALOG_SURFACE_OUTPUT_UNPRODUCED",
                        f"surface output {fact_kind!r} is absent from provider emits",
                        surface.id,
                    )
                )
        if len(component_refs) == 1 and component_refs[0] in component_ids:
            provider = registry.get_component(component_refs[0])
            provider_surface_inputs = {
                item for item in provider.consumes if item.startswith("TL.")
            }
            if provider_surface_inputs == {surface.id}:
                for fact_kind in sorted(available_outputs - set(declared_outputs)):
                    issues.append(
                        _issue(
                            "CATALOG_SURFACE_OUTPUT_UNDECLARED",
                            f"exclusive provider output {fact_kind!r} is absent "
                            "from the surface declaration",
                            surface.id,
                        )
                    )
        for component_id in component_refs:
            if (
                component_id in component_ids
                and surface.id not in registry.get_component(component_id).consumes
            ):
                issues.append(
                    _issue(
                        "CATALOG_SURFACE_PROVIDER_BACKREF_MISSING",
                        f"provider {component_id!r} does not consume its surface",
                        surface.id,
                    )
                )
        if type(surface) is TileLangSurface and surface.fallback not in {
            FallbackPolicy.REJECT,
            FallbackPolicy.SEMANTIC_OPAQUE_PARTIAL,
        }:
            issues.append(
                _issue(
                    "CATALOG_SEMANTIC_FALLBACK_INVALID",
                    f"semantic surface cannot use {surface.fallback.value}",
                    surface.id,
                )
            )
        if type(surface) is ArtifactInstructionSurface and surface.fallback not in {
            FallbackPolicy.REJECT,
            FallbackPolicy.PHYSICAL_UNKNOWN_PARTIAL,
        }:
            issues.append(
                _issue(
                    "CATALOG_PHYSICAL_FALLBACK_INVALID",
                    f"artifact surface cannot use {surface.fallback.value}",
                    surface.id,
                )
            )
        for selector in surface.selectors:
            previous = selector_owners.get(selector.id)
            if previous is not None:
                issues.append(
                    _issue(
                        "CATALOG_SELECTOR_OWNER_DUPLICATE",
                        f"selector {selector.id!r} is declared more than once "
                        f"by {previous!r} and {surface.id!r}",
                        selector.id,
                    )
                )
            else:
                selector_owners[selector.id] = surface.id
            provider_key = (
                selector.provider_symbol,
                selector.provider_mode.value,
                selector.value
                if selector.provider_mode.value == "callable_membership"
                else "",
            )
            previous_provider_owner = provider_owners.get(provider_key)
            if previous_provider_owner is not None:
                issues.append(
                    _issue(
                        "CATALOG_SELECTOR_PROVIDER_OWNER_DUPLICATE",
                        "provider authority is declared more than once by "
                        f"{previous_provider_owner!r} and "
                        f"{(surface.id, selector.id)!r}",
                        selector.id,
                    )
                )
            else:
                provider_owners[provider_key] = (surface.id, selector.id)
            try:
                runtime_payload = selector_runtime_payload(selector)
            except (
                AttributeError,
                ImportError,
                LookupError,
                ModuleNotFoundError,
                TypeError,
            ) as error:
                issues.append(
                    _issue(
                        "CATALOG_SELECTOR_PROVIDER_INVALID",
                        str(error),
                        selector.id,
                    )
                )
                continue
            provider_object = runtime_payload.get("provider_object")
            if (
                type(provider_object) is dict
                and provider_object.get("object_kind") == "artifact_pattern_provider"
            ):
                expected = {
                    "surface_id": surface.id,
                    "fallback_policy": surface.fallback.value,
                    "fingerprint_families": surface.canonical_fingerprint_families,
                    "emitted_physical_kinds": surface.emitted_physical_kinds,
                }
                actual = {key: provider_object.get(key) for key in expected}
                if actual != expected:
                    issues.append(
                        _issue(
                            "CATALOG_SELECTOR_PROVIDER_METADATA_MISMATCH",
                            f"provider metadata {actual!r} disagrees with surface {expected!r}",
                            selector.id,
                        )
                    )

    fields = {item.id: item for item in registry.fields()}
    for relation in registry.relations():
        for endpoint in (*relation.source_ids, *relation.target_ids):
            if endpoint not in surface_ids:
                issues.append(
                    _issue(
                        "CATALOG_RELATION_ENDPOINT_UNKNOWN",
                        f"relation endpoint {endpoint!r} is not a surface",
                        relation.id,
                    )
                )
        for gate_id in relation.evidence_gate_ids:
            if gate_id not in gate_ids:
                issues.append(
                    _issue(
                        "CATALOG_RELATION_GATE_UNKNOWN",
                        f"relation references unknown gate {gate_id!r}",
                        relation.id,
                    )
                )
                continue
            gate_surfaces = set(registry.get_gate(gate_id).surface_ids)
            endpoints = set(relation.source_ids) | set(relation.target_ids)
            if missing := tuple(sorted(endpoints - gate_surfaces)):
                issues.append(
                    _issue(
                        "CATALOG_RELATION_GATE_ENDPOINT_MISSING",
                        f"evidence gate omits relation endpoints {missing!r}",
                        relation.id,
                    )
                )
        if len(condition_field_ids(relation.condition)) != len(
            set(condition_field_ids(relation.condition))
        ):
            issues.append(
                _issue(
                    "CATALOG_RELATION_FIELD_DUPLICATE",
                    "relation condition contains duplicate field references",
                    relation.id,
                )
            )
        for predicate in _predicate_nodes(relation.condition):
            descriptor = fields.get(predicate.field_id)
            if descriptor is None:
                issues.append(
                    _issue(
                        "CATALOG_RELATION_FIELD_UNKNOWN",
                        f"condition references unknown field {predicate.field_id!r}",
                        relation.id,
                    )
                )
                continue
            if predicate.operator not in descriptor.allowed_operators:
                issues.append(
                    _issue(
                        "CATALOG_RELATION_OPERATOR_INVALID",
                        f"operator {predicate.operator.value!r} is not allowed for {descriptor.id!r}",
                        relation.id,
                    )
                )
            if predicate.evidence_stage not in descriptor.evidence_stages:
                issues.append(
                    _issue(
                        "CATALOG_RELATION_STAGE_INVALID",
                        f"stage {predicate.evidence_stage.value!r} is not allowed for {descriptor.id!r}",
                        relation.id,
                    )
                )
            if not _value_matches_field(predicate, descriptor.value_kind):
                issues.append(
                    _issue(
                        "CATALOG_RELATION_VALUE_TYPE_INVALID",
                        f"predicate value does not match {descriptor.value_kind.value}",
                        relation.id,
                    )
                )

    tests_by_id = {item.id: item for item in registry.tests()}
    for family in registry.rule_families():
        if not any(item.family_id == family.id for item in registry.rules()):
            issues.append(
                _issue(
                    "CATALOG_RULE_FAMILY_EMPTY",
                    "rule family has no Stage-A rule owner",
                    family.id,
                )
            )
    for rule in registry.rules():
        if rule.family_id not in family_ids:
            issues.append(
                _issue(
                    "CATALOG_RULE_FAMILY_UNKNOWN",
                    f"rule references unknown family {rule.family_id!r}",
                    rule.id,
                )
            )
        for component_id in (
            *rule.producer_component_ids,
            *rule.projector_component_ids,
            *rule.validator_component_ids,
        ):
            if component_id not in component_ids:
                issues.append(
                    _issue(
                        "CATALOG_RULE_COMPONENT_UNKNOWN",
                        f"rule references unknown component {component_id!r}",
                        rule.id,
                    )
                )
        referenced_components = tuple(
            registry.get_component(component_id)
            for component_id in (
                *rule.producer_component_ids,
                *rule.projector_component_ids,
                *rule.validator_component_ids,
            )
            if component_id in component_ids
        )
        available_facts = {
            fact_kind
            for component in referenced_components
            for fact_kind in (*component.consumes, *component.emits)
            if not fact_kind.startswith("TL.")
        }
        for fact_kind in rule.authority_fact_kinds:
            if fact_kind not in STAGE_A_FACT_KINDS:
                issues.append(
                    _issue(
                        "CATALOG_RULE_FACT_KIND_UNKNOWN",
                        f"rule uses unregistered authority fact {fact_kind!r}",
                        rule.id,
                    )
                )
            elif not any(
                fact_kind_compatible(fact_kind, available)
                for available in available_facts
            ):
                issues.append(
                    _issue(
                        "CATALOG_RULE_AUTHORITY_UNBOUND",
                        f"authority fact {fact_kind!r} is absent from referenced components",
                        rule.id,
                    )
                )
        for surface_id in (*rule.tilelang_surface_ids, *rule.artifact_surface_ids):
            if surface_id not in surface_ids:
                issues.append(
                    _issue(
                        "CATALOG_RULE_SURFACE_UNKNOWN",
                        f"rule references unknown surface {surface_id!r}",
                        rule.id,
                    )
                )
        for diagnostic in rule.diagnostic_codes:
            previous = diagnostic_owners.setdefault(diagnostic, rule.id)
            if previous != rule.id:
                issues.append(
                    _issue(
                        "CATALOG_DIAGNOSTIC_OWNER_DUPLICATE",
                        f"diagnostic {diagnostic!r} belongs to {previous!r} and {rule.id!r}",
                        diagnostic,
                    )
                )
        for test_id in rule.test_ids:
            test = tests_by_id.get(test_id)
            if test is None:
                issues.append(
                    _issue(
                        "CATALOG_RULE_TEST_UNKNOWN",
                        f"rule references unknown test {test_id!r}",
                        rule.id,
                    )
                )
            elif rule.id not in test.rule_ids:
                issues.append(
                    _issue(
                        "CATALOG_RULE_TEST_BACKREF_MISMATCH",
                        f"test {test_id!r} does not reference rule",
                        rule.id,
                    )
                )
            elif test.expected_policy is not rule.failure_policy:
                issues.append(
                    _issue(
                        "CATALOG_RULE_TEST_POLICY_MISMATCH",
                        f"test expects {test.expected_policy.value}, rule uses {rule.failure_policy.value}",
                        rule.id,
                    )
                )
        negative_tests = tuple(
            tests_by_id[test_id]
            for test_id in rule.test_ids
            if test_id in tests_by_id
            and tests_by_id[test_id].evidence_kind
            is TestEvidenceKind.SYNTHETIC_NEGATIVE
            and tests_by_id[test_id].expected_policy is rule.failure_policy
        )
        if not negative_tests:
            issues.append(
                _issue(
                    "CATALOG_RULE_NEGATIVE_TEST_MISSING",
                    "reject/partial rule has no permanent synthetic negative test "
                    "with the matching failure policy",
                    rule.id,
                )
            )

    for test in registry.tests():
        for rule_id in test.rule_ids:
            rule = registry.get_rule(rule_id) if rule_id in rule_ids else None
            if rule is None:
                issues.append(
                    _issue(
                        "CATALOG_TEST_RULE_UNKNOWN",
                        f"test references unknown rule {rule_id!r}",
                        test.id,
                    )
                )
            elif test.id not in rule.test_ids:
                issues.append(
                    _issue(
                        "CATALOG_TEST_RULE_BACKREF_MISMATCH",
                        f"rule {rule_id!r} does not reference test",
                        test.id,
                    )
                )

    for gate in registry.gates():
        for surface_id in gate.surface_ids:
            if surface_id not in surface_ids:
                issues.append(
                    _issue("CATALOG_GATE_SURFACE_UNKNOWN", surface_id, gate.id)
                )
        for rule_id in gate.rule_ids:
            if rule_id not in rule_ids:
                issues.append(_issue("CATALOG_GATE_RULE_UNKNOWN", rule_id, gate.id))
        for component_id in gate.component_ids:
            if component_id not in component_ids:
                issues.append(
                    _issue("CATALOG_GATE_COMPONENT_UNKNOWN", component_id, gate.id)
                )
        required_components: set[str] = set()
        for surface_id in gate.surface_ids:
            surface = (
                registry.get_surface(surface_id) if surface_id in surface_ids else None
            )
            if type(surface) is TileLangSurface:
                required_components.update(surface.producer_component_ids)
            elif type(surface) is ArtifactInstructionSurface:
                required_components.update(surface.extractor_component_ids)
        if missing := tuple(sorted(required_components - set(gate.component_ids))):
            issues.append(
                _issue(
                    "CATALOG_GATE_PROVIDER_COMPONENT_MISSING",
                    f"gate omits surface provider components {missing!r}",
                    gate.id,
                )
            )

    for coverage in registry.coverages():
        reference_groups = (
            (coverage.surface_ids, surface_ids, "surface"),
            (coverage.relation_ids, relation_ids, "relation"),
            (coverage.component_ids, component_ids, "component"),
            (coverage.rule_ids, rule_ids, "rule"),
            (coverage.gate_ids, gate_ids, "gate"),
        )
        for values, known, label in reference_groups:
            for value in values:
                if value not in known:
                    issues.append(
                        _issue(
                            "CATALOG_COVERAGE_REFERENCE_UNKNOWN",
                            f"coverage references unknown {label} {value!r}",
                            coverage.id,
                        )
                    )
        coverage_surfaces = set(coverage.surface_ids)
        for relation_id in coverage.relation_ids:
            if relation_id not in relation_ids:
                continue
            relation = registry.get_relation(relation_id)
            endpoints = set(relation.source_ids) | set(relation.target_ids)
            if missing := tuple(sorted(endpoints - coverage_surfaces)):
                issues.append(
                    _issue(
                        "CATALOG_COVERAGE_RELATION_ENDPOINT_MISSING",
                        f"coverage omits relation endpoints {missing!r}",
                        coverage.id,
                    )
                )
        required_components: set[str] = set()
        for surface_id in coverage.surface_ids:
            if surface_id not in surface_ids:
                continue
            surface = registry.get_surface(surface_id)
            if type(surface) is TileLangSurface:
                required_components.update(surface.producer_component_ids)
            else:
                required_components.update(surface.extractor_component_ids)
        if missing := tuple(sorted(required_components - set(coverage.component_ids))):
            issues.append(
                _issue(
                    "CATALOG_COVERAGE_PROVIDER_COMPONENT_MISSING",
                    f"coverage omits surface provider components {missing!r}",
                    coverage.id,
                )
            )

    tested_rule_ids = {rule.id for rule in registry.rules() if rule.test_ids}
    covered_surface_ids = {
        surface_id for gate in registry.gates() for surface_id in gate.surface_ids
    }
    covered_surface_ids.update(
        surface_id
        for rule in registry.rules()
        if rule.id in tested_rule_ids
        for surface_id in (*rule.tilelang_surface_ids, *rule.artifact_surface_ids)
    )
    for surface_id in sorted(surface_ids - covered_surface_ids):
        issues.append(
            _issue(
                "CATALOG_SURFACE_TEST_OR_GATE_MISSING",
                "surface has neither a permanent tested rule nor a real-kernel gate",
                surface_id,
            )
        )

    return CatalogValidationReport(tuple(issues))


def validate_gate_runners(
    registry: CatalogRegistry, repository_root: str | Path
) -> CatalogValidationReport:
    """Validate repo-local runner paths and declared case names without executing GPU work."""

    root = Path(repository_root).resolve()
    issues: list[CatalogIssue] = []
    pattern = re.compile(r"(?P<path>[A-Za-z0-9_./-]+\.py)::case=(?P<case>[a-z0-9_]+)")
    for gate in registry.gates():
        match = pattern.fullmatch(gate.runner_symbol)
        if match is None or ".." in Path(match.group("path")).parts:
            issues.append(
                _issue(
                    "CATALOG_GATE_RUNNER_SYNTAX_INVALID",
                    f"invalid runner reference {gate.runner_symbol!r}",
                    gate.id,
                )
            )
            continue
        source = (root / match.group("path")).resolve()
        try:
            source.relative_to(root)
        except ValueError:
            issues.append(
                _issue(
                    "CATALOG_GATE_RUNNER_OUTSIDE_REPOSITORY",
                    str(source),
                    gate.id,
                )
            )
            continue
        if not source.is_file():
            issues.append(
                _issue(
                    "CATALOG_GATE_RUNNER_MISSING",
                    str(source),
                    gate.id,
                )
            )
            continue
        text = source.read_text(encoding="utf-8")
        if f'"{match.group("case")}"' not in text:
            issues.append(
                _issue(
                    "CATALOG_GATE_CASE_MISSING",
                    f"runner does not declare case {match.group('case')!r}",
                    gate.id,
                )
            )
    return CatalogValidationReport(tuple(issues))


def validate_stage_a_baseline(registry: CatalogRegistry) -> CatalogValidationReport:
    issues = list(validate_catalog(registry).issues)
    minimums = (
        ("surfaces", len(registry.surfaces()), 10),
        ("components", len(registry.components()), 5),
        ("rule_families", len(registry.rule_families()), 10),
        ("rules", len(registry.rules()), 5),
    )
    for label, actual, minimum in minimums:
        if actual < minimum:
            issues.append(
                _issue(
                    "CATALOG_STAGE_A_BASELINE_INCOMPLETE",
                    f"requires at least {minimum} {label}, found {actual}",
                    label,
                )
            )
    required_coverage = {"gemm", "persistent_attention"}
    present_coverage = {item.kernel_kind for item in registry.coverages()}
    if missing := tuple(sorted(required_coverage - present_coverage)):
        issues.append(
            _issue(
                "CATALOG_STAGE_A_KERNEL_COVERAGE_MISSING",
                f"missing coverage mappings {missing!r}",
            )
        )
    return CatalogValidationReport(tuple(issues))


__all__ = [
    "CatalogIssue",
    "CatalogValidationReport",
    "validate_catalog",
    "validate_gate_runners",
    "validate_stage_a_baseline",
]
