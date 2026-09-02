"""Immutable catalog snapshot and deterministic reverse indexes."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from ..contracts import content_digest
from ..serialization import to_jsonable
from .providers import selector_runtime_payload
from .types import (
    CATALOG_SCHEMA_VERSION,
    ArtifactInstructionSurface,
    ComponentDescriptor,
    FieldDescriptor,
    HardeningRule,
    KernelCoverageDescriptor,
    KernelGateDescriptor,
    RuleFamily,
    SurfaceRelation,
    TestDescriptor,
    TileLangSurface,
)

CatalogSurface = TileLangSurface | ArtifactInstructionSurface
CatalogObject = (
    CatalogSurface
    | ComponentDescriptor
    | FieldDescriptor
    | HardeningRule
    | KernelCoverageDescriptor
    | KernelGateDescriptor
    | RuleFamily
    | SurfaceRelation
    | TestDescriptor
)


@dataclass(frozen=True)
class CatalogImpact:
    seed_surface_ids: tuple[str, ...]
    surface_ids: tuple[str, ...]
    relation_ids: tuple[str, ...]
    component_ids: tuple[str, ...]
    rule_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    gate_ids: tuple[str, ...]
    coverage_ids: tuple[str, ...]


def _index_by_id(values: Iterable[Any], label: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for item in values:
        if item.id in result:
            raise ValueError(f"duplicate {label} ID {item.id!r}")
        result[item.id] = item
    return result


class CatalogBuilder:
    """Mutable construction boundary; analysis only consumes a frozen registry."""

    def __init__(self) -> None:
        self._objects: list[CatalogObject] = []

    def register(self, value: CatalogObject) -> CatalogObject:
        if type(value) not in (
            TileLangSurface,
            ArtifactInstructionSurface,
            ComponentDescriptor,
            FieldDescriptor,
            HardeningRule,
            KernelCoverageDescriptor,
            KernelGateDescriptor,
            RuleFamily,
            SurfaceRelation,
            TestDescriptor,
        ):
            raise TypeError(f"unsupported catalog object {type(value).__name__}")
        self._objects.append(value)
        return value

    def extend(self, values: Iterable[CatalogObject]) -> None:
        for value in values:
            self.register(value)

    def freeze(self) -> CatalogRegistry:
        return CatalogRegistry(tuple(self._objects))


class CatalogRegistry:
    """Frozen ID registry with deterministic forward and reverse queries."""

    def __init__(self, objects: tuple[CatalogObject, ...]) -> None:
        if type(objects) is not tuple:
            raise TypeError("CatalogRegistry objects must be a tuple")
        self._surfaces = _index_by_id(
            (
                item
                for item in objects
                if type(item) in (TileLangSurface, ArtifactInstructionSurface)
            ),
            "surface",
        )
        self._components = _index_by_id(
            (item for item in objects if type(item) is ComponentDescriptor), "component"
        )
        self._fields = _index_by_id(
            (item for item in objects if type(item) is FieldDescriptor), "field"
        )
        self._families = _index_by_id(
            (item for item in objects if type(item) is RuleFamily), "rule family"
        )
        self._rules = _index_by_id(
            (item for item in objects if type(item) is HardeningRule), "rule"
        )
        self._relations = _index_by_id(
            (item for item in objects if type(item) is SurfaceRelation), "relation"
        )
        self._tests = _index_by_id(
            (item for item in objects if type(item) is TestDescriptor), "test"
        )
        self._gates = _index_by_id(
            (item for item in objects if type(item) is KernelGateDescriptor), "gate"
        )
        self._coverages = _index_by_id(
            (item for item in objects if type(item) is KernelCoverageDescriptor),
            "coverage",
        )
        recognized = sum(
            len(index)
            for index in (
                self._surfaces,
                self._components,
                self._fields,
                self._families,
                self._rules,
                self._relations,
                self._tests,
                self._gates,
                self._coverages,
            )
        )
        if recognized != len(objects):
            raise TypeError("CatalogRegistry received an unclassified object")
        self.snapshot_digest = content_digest(self.snapshot_payload())

    @staticmethod
    def _ordered(index: dict[str, Any]) -> tuple[Any, ...]:
        return tuple(index[item_id] for item_id in sorted(index))

    def surfaces(self) -> tuple[CatalogSurface, ...]:
        return self._ordered(self._surfaces)

    def components(self) -> tuple[ComponentDescriptor, ...]:
        return self._ordered(self._components)

    def fields(self) -> tuple[FieldDescriptor, ...]:
        return self._ordered(self._fields)

    def rule_families(self) -> tuple[RuleFamily, ...]:
        return self._ordered(self._families)

    def rules(self) -> tuple[HardeningRule, ...]:
        return self._ordered(self._rules)

    def relations(self) -> tuple[SurfaceRelation, ...]:
        return self._ordered(self._relations)

    def tests(self) -> tuple[TestDescriptor, ...]:
        return self._ordered(self._tests)

    def gates(self) -> tuple[KernelGateDescriptor, ...]:
        return self._ordered(self._gates)

    def coverages(self) -> tuple[KernelCoverageDescriptor, ...]:
        return self._ordered(self._coverages)

    def get_surface(self, surface_id: str) -> CatalogSurface:
        return self._surfaces[surface_id]

    def get_component(self, component_id: str) -> ComponentDescriptor:
        return self._components[component_id]

    def get_field(self, field_id: str) -> FieldDescriptor:
        return self._fields[field_id]

    def get_rule(self, rule_id: str) -> HardeningRule:
        return self._rules[rule_id]

    def get_relation(self, relation_id: str) -> SurfaceRelation:
        return self._relations[relation_id]

    def get_test(self, test_id: str) -> TestDescriptor:
        return self._tests[test_id]

    def get_gate(self, gate_id: str) -> KernelGateDescriptor:
        return self._gates[gate_id]

    def relations_for_surface(
        self, surface_id: str, *, direction: str = "any"
    ) -> tuple[SurfaceRelation, ...]:
        if direction not in {"any", "incoming", "outgoing"}:
            raise ValueError("relation direction must be any/incoming/outgoing")
        self.get_surface(surface_id)
        return tuple(
            relation
            for relation in self.relations()
            if (direction in {"any", "outgoing"} and surface_id in relation.source_ids)
            or (direction in {"any", "incoming"} and surface_id in relation.target_ids)
        )

    def tests_for_rule(self, rule_id: str) -> tuple[TestDescriptor, ...]:
        self.get_rule(rule_id)
        return tuple(item for item in self.tests() if rule_id in item.rule_ids)

    def impact_for_call_surface(self, surface_id: str) -> Any:
        """Query the Stage-B surface→Work→component→calibration→test chain.

        Call semantics are versioned by their own reviewed registry because
        they are TIR expression surfaces rather than TileLang tile-op
        surfaces.  This central catalog method is the single maintenance query
        entry point; the returned chain is never consulted by production
        routing.
        """

        from ..call_semantics import DEFAULT_CALL_SEMANTIC_REGISTRY

        return DEFAULT_CALL_SEMANTIC_REGISTRY.impact_for_surface(surface_id)

    def impact_for_surface(self, surface_id: str) -> CatalogImpact:
        self.get_surface(surface_id)
        surfaces = {surface_id}
        relations: set[str] = set()
        changed = True
        while changed:
            changed = False
            for relation in self.relations():
                endpoints = set(relation.source_ids) | set(relation.target_ids)
                if surfaces & endpoints:
                    before = len(surfaces)
                    surfaces.update(endpoints)
                    relations.add(relation.id)
                    changed = changed or len(surfaces) != before
        matched_coverages = tuple(
            item
            for item in self.coverages()
            if surfaces & set(item.surface_ids) or relations & set(item.relation_ids)
        )
        components = {
            item.id for item in self.components() if surfaces & set(item.consumes)
        }
        components.update(
            component_id
            for coverage in matched_coverages
            for component_id in coverage.component_ids
        )
        for surface in (self._surfaces[item_id] for item_id in surfaces):
            if type(surface) is TileLangSurface:
                components.update(surface.producer_component_ids)
            else:
                components.update(surface.extractor_component_ids)
        rules = {
            item.id
            for item in self.rules()
            if surfaces
            & (set(item.tilelang_surface_ids) | set(item.artifact_surface_ids))
            or components
            & (
                set(item.producer_component_ids)
                | set(item.projector_component_ids)
                | set(item.validator_component_ids)
            )
        }
        rules.update(
            rule_id for coverage in matched_coverages for rule_id in coverage.rule_ids
        )
        tests = {item.id for item in self.tests() if rules & set(item.rule_ids)}
        gates = {
            item.id
            for item in self.gates()
            if surfaces & set(item.surface_ids)
            or rules & set(item.rule_ids)
            or components & set(item.component_ids)
        }
        gates.update(
            gate_id for coverage in matched_coverages for gate_id in coverage.gate_ids
        )
        coverage = {
            item.id
            for item in self.coverages()
            if surfaces & set(item.surface_ids)
            or relations & set(item.relation_ids)
            or rules & set(item.rule_ids)
            or components & set(item.component_ids)
            or gates & set(item.gate_ids)
        }
        return CatalogImpact(
            (surface_id,),
            tuple(sorted(surfaces)),
            tuple(sorted(relations)),
            tuple(sorted(components)),
            tuple(sorted(rules)),
            tuple(sorted(tests)),
            tuple(sorted(gates)),
            tuple(sorted(coverage)),
        )

    def snapshot_payload(self) -> dict[str, Any]:
        selector_payloads = tuple(
            selector_runtime_payload(selector)
            for surface in self.surfaces()
            for selector in sorted(surface.selectors, key=lambda item: item.id)
        )
        return {
            "catalog_schema_version": CATALOG_SCHEMA_VERSION,
            "surfaces": to_jsonable(self.surfaces()),
            "components": to_jsonable(self.components()),
            "fields": to_jsonable(self.fields()),
            "rule_families": to_jsonable(self.rule_families()),
            "rules": to_jsonable(self.rules()),
            "relations": to_jsonable(self.relations()),
            "tests": to_jsonable(self.tests()),
            "gates": to_jsonable(self.gates()),
            "coverages": to_jsonable(self.coverages()),
            "selector_runtime_payloads": to_jsonable(selector_payloads),
        }


__all__ = [
    "CatalogBuilder",
    "CatalogImpact",
    "CatalogObject",
    "CatalogRegistry",
    "CatalogSurface",
]
