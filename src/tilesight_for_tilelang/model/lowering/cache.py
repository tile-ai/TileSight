"""Stable adapter contracts for TileSight passive-cache modeling.

The official TileSight ``CacheProblem`` is deliberately an opaque execution
object here.  Everything needed to audit or rebuild it is adapter-owned and
canonical-JSON serializable; the foreign object itself never enters a public
report or digest.
"""

from __future__ import annotations

from tilesight_for_tilelang.contracts.cache.evidence import (CacheAccessBinding, AccessCostOwnership, MemoryResourceCostOwnership, CacheProjectionReport, MemoryTrafficEvidence, AccessCacheEvidence, MemoryHierarchyEvidence)
from tilesight_for_tilelang.contracts.cache.inputs import (CacheArchitectureSnapshot, MemoryServiceCapacitySnapshot, CacheModelConfigSnapshot, CacheModelAssumptionSnapshot, CacheProjectionPolicy, CacheTraversalSnapshot, CachePhaseAccessWork)
from tilesight_for_tilelang.contracts.cache.common import (_text, _positive_int, _nonnegative_float, _positive_float, _digest, _unique)
from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Literal

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.core import Diagnostic
from tilesight_for_tilelang.model.queries.phases import PhaseFactIndex
from tilesight_for_tilelang.vnext_schema import AnalysisPlanBundle
from tilesight_for_tilelang.contracts.work import MultiplicityLedger




























@dataclass(frozen=True)
class CacheProjectionRequest:
    schema_version: str
    bundle: AnalysisPlanBundle = field(repr=False, compare=False)
    modeling_region_id: str
    architecture: CacheArchitectureSnapshot
    model_config: CacheModelConfigSnapshot
    policy: CacheProjectionPolicy = CacheProjectionPolicy()
    multiplicity: MultiplicityLedger | None = None
    phase_access_work: tuple[CachePhaseAccessWork, ...] | None = None
    request_digest: str = field(init=False)

    def __post_init__(self) -> None:
        _text("cache request schema_version", self.schema_version)
        if type(self.bundle) is not AnalysisPlanBundle:
            raise TypeError("cache request requires an exact AnalysisPlanBundle")
        if (
            self.multiplicity is not None
            and type(self.multiplicity) is not MultiplicityLedger
        ):
            raise TypeError("cache request multiplicity must be a MultiplicityLedger")
        PhaseFactIndex.build(self.bundle)
        if self.phase_access_work is not None:
            if self.multiplicity is None:
                raise ValueError("phase access Work requires its multiplicity ledger")
            if type(self.phase_access_work) is not tuple or any(
                type(item) is not CachePhaseAccessWork for item in self.phase_access_work
            ):
                raise TypeError("phase access Work must contain CachePhaseAccessWork records")
            _unique("phase access Work IDs", tuple(item.access_id for item in self.phase_access_work))
            operations = {item.id: item for item in self.bundle.semantic.operations}
            index = PhaseFactIndex.build(self.bundle)
            for item in self.phase_access_work:
                operation = operations.get(item.operation_id)
                if operation is None or item.access_id not in operation.access_ids:
                    raise ValueError("phase access Work has an invalid semantic owner")
                if index.direct_phase_ids_for_semantic_fact(item.access_id) != (item.phase_id,):
                    raise ValueError("phase access Work disagrees with direct phase ownership")
        _text("cache modeling_region_id", self.modeling_region_id)
        graph = self.bundle.resolved_schedule
        assert graph is not None
        regions = {item.id: item for item in graph.execution_regions}
        if self.modeling_region_id not in regions:
            raise ValueError(
                "cache modeling region does not exist in resolved schedule"
            )
        owned_phases: list[str] = []

        def visit(region_id: str) -> None:
            region = regions[region_id]
            owned_phases.extend(region.phase_ids)
            for child_id in region.child_ids:
                visit(child_id)

        visit(self.modeling_region_id)
        if not owned_phases:
            raise ValueError("cache modeling region does not own any phase")
        object.__setattr__(
            self,
            "request_digest",
            content_digest(
                {
                    "schema_version": self.schema_version,
                    "facts_digest": self.bundle.facts_digest,
                    "modeling_region_id": self.modeling_region_id,
                    "architecture": self.architecture,
                    "model_config": self.model_config,
                    "policy": self.policy,
                    "multiplicity": self.multiplicity,
                    **({"phase_access_work": self.phase_access_work}
                       if self.phase_access_work is not None else {}),
                }
            ),
        )

    def phase_fact_index(self) -> PhaseFactIndex:
        """Build the sole non-owning index internally from the request bundle."""

        return PhaseFactIndex.build(self.bundle)










@dataclass(frozen=True)
class CacheProjectionResult:
    request_digest: str
    problem: Any = field(repr=False, compare=False)
    model_assumptions: CacheModelAssumptionSnapshot | None
    bindings: tuple[CacheAccessBinding, ...]
    cost_ownership: tuple[AccessCostOwnership, ...]
    resource_cost_ownership: tuple[MemoryResourceCostOwnership, ...]
    report: CacheProjectionReport

    def __post_init__(self) -> None:
        _digest("cache request digest", self.request_digest)
        usable = self.report.status in {"complete", "approximate"}
        if usable != (self.problem is not None) or usable != (
            self.model_assumptions is not None
        ):
            raise ValueError(
                "cache problem/assumptions disagree with projection status"
            )
        names = tuple(item.cache_access_name for item in self.bindings)
        _unique("cache binding names", names)
        binding_pairs = tuple(
            (access_id, item.phase_id)
            for item in self.bindings
            for access_id in item.semantic_access_ids
        )
        if len(binding_pairs) != len(set(binding_pairs)):
            raise ValueError("one semantic cache event has multiple phase bindings")
        owner_pairs = tuple(
            (item.semantic_access_id, item.phase_id) for item in self.cost_ownership
        )
        if len(owner_pairs) != len(set(owner_pairs)):
            raise ValueError(
                "semantic access/phase pair must have exactly one cost owner"
            )
        resource_keys = tuple(
            (item.phase_id, item.semantic_access_id, item.resource)
            for item in self.resource_cost_ownership
        )
        if len(resource_keys) != len(set(resource_keys)):
            raise ValueError("memory resource key must have exactly one numeric owner")
        covered = set(self.report.covered_access_ids)
        uncovered = set(self.report.uncovered_access_ids)
        if covered != {access_id for access_id, _phase_id in binding_pairs}:
            raise ValueError("covered access IDs must equal cache bindings")
        if covered | uncovered != {
            item.semantic_access_id for item in self.cost_ownership
        }:
            raise ValueError("covered/uncovered access conservation failed")
        cache_owned = {
            (item.semantic_access_id, item.phase_id)
            for item in self.cost_ownership
            if item.owner == "cache_hierarchy"
        }
        if cache_owned != set(binding_pairs):
            raise ValueError("cache bindings must equal cache-hierarchy cost ownership")
        if any(
            item.owner == "cache_hierarchy"
            and (item.semantic_access_id, item.phase_id) not in cache_owned
            for item in self.resource_cost_ownership
        ):
            raise ValueError("cache resource ownership lacks access-level ownership")

    def public_payload(self) -> dict[str, Any]:
        """Return canonical adapter data without the foreign TileSight object."""

        return {
            "request_digest": self.request_digest,
            "model_assumptions": self.model_assumptions,
            "bindings": self.bindings,
            "cost_ownership": self.cost_ownership,
            "resource_cost_ownership": self.resource_cost_ownership,
            "report": self.report,
        }








__all__ = [
    "AccessCacheEvidence",
    "AccessCostOwnership",
    "CacheAccessBinding",
    "CacheArchitectureSnapshot",
    "CacheModelAssumptionSnapshot",
    "CacheModelConfigSnapshot",
    "CacheProjectionPolicy",
    "CacheProjectionReport",
    "CacheProjectionRequest",
    "CacheProjectionResult",
    "CacheTraversalSnapshot",
    "MemoryHierarchyEvidence",
    "MemoryResourceCostOwnership",
    "MemoryServiceCapacitySnapshot",
    "MemoryTrafficEvidence",
]
