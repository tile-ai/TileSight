"""Explicit evidence projection for the supported, frozen v1 offline report.

This is not the current model's evidence digest protocol. Internal evidence keeps
coordinate bindings; v1 cannot represent them and rejects lossy conversion.
"""
from __future__ import annotations

from dataclasses import fields
from typing import TYPE_CHECKING

from .evidence import AccessCacheEvidence, MemoryHierarchyEvidence, MemoryTrafficEvidence
from .shared import CacheModelAssumptionFields, CacheTraversal

if TYPE_CHECKING:
    from ..results.memory import CacheHierarchyReport


def legacy_cache_evidence_payload(
    evidence: MemoryHierarchyEvidence | CacheHierarchyReport,
) -> dict[str, object]:
    """Return v1 digest content using canonical evidence fields and explicit aliases."""
    if evidence.schema_version != "memory-hierarchy-evidence/v1":
        raise ValueError("unsupported legacy cache evidence schema")
    if getattr(evidence.traversal_provenance, "coordinate_bindings", ()):
        raise ValueError("v1 cache report cannot represent coordinate_bindings")
    internal = isinstance(evidence, MemoryHierarchyEvidence)
    aliases = {} if internal else {"per_access": "accesses", "total_traffic": "traffic"}
    payload = {
        item.name: getattr(evidence, aliases.get(item.name, item.name))
        for item in fields(MemoryHierarchyEvidence)
    }
    access_aliases = {} if internal else {
        "cache_access_name": "access_name", "phase_id": "resolved_phase_id"
    }
    traffic_fields = {item.name for item in fields(MemoryTrafficEvidence)}
    payload["per_access"] = tuple(
        {
            item.name: getattr(
                access.traffic if not internal and item.name in traffic_fields else access,
                access_aliases.get(item.name, item.name),
            )
            for item in fields(AccessCacheEvidence)
        }
        for access in payload["per_access"]
    )
    for key, contract in (
        ("total_traffic", MemoryTrafficEvidence),
        ("model_assumptions", CacheModelAssumptionFields),
        ("traversal_provenance", CacheTraversal),
    ):
        value = payload[key]
        payload[key] = {item.name: getattr(value, item.name) for item in fields(contract)}
    return payload
