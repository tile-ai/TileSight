"""Detached launch allocation facts; sizes are not execution work quantities."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ResourceAllocation:
    allocation_id: str
    storage_ref: str
    storage_kind: str
    ownership_basis: str
    elements: int | None
    element_bytes: float
    owners: int | None
    bytes_per_cta: float | None
    status: str
    reason: str | None
    origin: str


@dataclass(frozen=True)
class LaunchResources:
    allocations: tuple[ResourceAllocation, ...]
    declared_shared_bytes: float | None
    declared_tmem_bytes: float | None
    declared_register_bytes_proxy: float | None
    lowered_dynamic_shared_bytes: int | None
    threads_per_cta: int | None
    cluster_dims: tuple | None
    completeness_by_resource: tuple
    assumptions: tuple = ()


def from_payload(value):
    if value is None:
        return None
    return LaunchResources(**{**value,
        'allocations': tuple(ResourceAllocation(**a) for a in value['allocations']),
        'cluster_dims': tuple(value['cluster_dims']) if value['cluster_dims'] is not None else None,
        'completeness_by_resource': tuple(tuple(x) for x in value['completeness_by_resource']),
        'assumptions': tuple(value.get('assumptions', ()))})
