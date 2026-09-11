"""Serializable TileSight cache input and policy snapshots."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Literal
from .. import content_digest
from ..core import Diagnostic
from .common import _text, _positive_int, _nonnegative_float, _positive_float, _digest, _unique


@dataclass(frozen=True)
class CacheArchitectureSnapshot:
    architecture_id: str
    source_revision: str
    sm_count: int
    l2_capacity_bytes: int
    l1_5_group_size: int | None
    l1_5_capacity_per_group_bytes: int | None
    l1_5_associativity: int | None
    l1_5_cacheline_bytes: int | None
    smem_capacity_per_sm_bytes: int

    def __post_init__(self) -> None:
        _text("cache architecture_id", self.architecture_id)
        _text("cache source_revision", self.source_revision)
        _positive_int("cache sm_count", self.sm_count)
        _positive_int("cache l2_capacity_bytes", self.l2_capacity_bytes)
        _positive_int(
            "cache smem_capacity_per_sm_bytes", self.smem_capacity_per_sm_bytes
        )
        optional = (
            self.l1_5_group_size,
            self.l1_5_capacity_per_group_bytes,
            self.l1_5_associativity,
            self.l1_5_cacheline_bytes,
        )
        if any(item is None for item in optional) != all(
            item is None for item in optional
        ):
            raise ValueError(
                "L1.5 architecture fields must be all present or all absent"
            )
        for label, value in zip(
            (
                "l1_5_group_size",
                "l1_5_capacity_per_group_bytes",
                "l1_5_associativity",
                "l1_5_cacheline_bytes",
            ),
            optional,
        ):
            if value is not None:
                _positive_int(label, value)


@dataclass(frozen=True)
class MemoryServiceCapacitySnapshot:
    tilesight_revision: str
    architecture_profile: Literal["H200_SXM.set_to_microbench"]
    architecture_payload_digest: str
    clock_policy: str
    ddr_effective_bytes_per_s: float
    l2_effective_bytes_per_s: float
    l1_5_effective_bytes_per_s: float | None
    smem_effective_bytes_per_s: float
    resource_sources: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _text("capacity tilesight_revision", self.tilesight_revision)
        if self.architecture_profile != "H200_SXM.set_to_microbench":
            raise ValueError("unsupported memory-service architecture profile")
        _digest("architecture_payload_digest", self.architecture_payload_digest)
        _text("capacity clock_policy", self.clock_policy)
        for label, value in (
            ("DDR capacity", self.ddr_effective_bytes_per_s),
            ("L2 capacity", self.l2_effective_bytes_per_s),
            ("SMEM capacity", self.smem_effective_bytes_per_s),
        ):
            _positive_float(label, value)
        if self.l1_5_effective_bytes_per_s is not None:
            _positive_float("L1.5 capacity", self.l1_5_effective_bytes_per_s)
        names = tuple(item[0] for item in self.resource_sources)
        _unique("capacity resource source names", names, nonempty=True)
        if any(len(item) != 2 or not item[1] for item in self.resource_sources):
            raise ValueError(
                "capacity resource sources must contain (resource, derivation)"
            )


@dataclass(frozen=True)
class CacheModelConfigSnapshot:
    model_revision: str
    backend: Literal["tile_reuse_distance"]
    distance_unit: Literal["tile_allocation"]
    reuse_unit_policy: Literal["minimum_enabled_allocation"]
    l2_associativity: int
    l2_cacheline_bytes: int
    field_sources: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _text("cache model_revision", self.model_revision)
        if self.backend != "tile_reuse_distance":
            raise ValueError("cache backend must be tile_reuse_distance")
        if self.distance_unit != "tile_allocation":
            raise ValueError("cache distance unit must be tile_allocation")
        if self.reuse_unit_policy != "minimum_enabled_allocation":
            raise ValueError("unsupported cache reuse-unit policy")
        _positive_int("L2 associativity", self.l2_associativity)
        _positive_int("L2 cache-line bytes", self.l2_cacheline_bytes)
        _unique(
            "cache-model field names",
            tuple(item[0] for item in self.field_sources),
            nonempty=True,
        )
        if any(len(item) != 2 or not item[1] for item in self.field_sources):
            raise ValueError("cache-model field sources must contain (field, source)")


@dataclass(frozen=True)
class CacheModelAssumptionSnapshot:
    model_revision: str
    backend: Literal["tile_reuse_distance"]
    distance_unit: Literal["tile_allocation"]
    reuse_unit_bytes: float
    reuse_unit_policy: Literal["minimum_enabled_allocation"]
    l2_associativity: int
    l2_cacheline_bytes: int
    field_sources: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        CacheModelConfigSnapshot(
            self.model_revision,
            self.backend,
            self.distance_unit,
            self.reuse_unit_policy,
            self.l2_associativity,
            self.l2_cacheline_bytes,
            self.field_sources,
        )
        _positive_float("cache reuse_unit_bytes", self.reuse_unit_bytes)


@dataclass(frozen=True)
class CacheProjectionPolicy:
    sample_budget: int | None = 512
    seed: int = 0
    reduction_mode: Literal["auto", "stable_shadow_cohort", "anonymous_inner"] = "auto"
    unknown_traversal: Literal["reject", "row_major_if_proved"] = "reject"
    transaction_policy: Literal["ideal_aligned", "payload_only"] = "ideal_aligned"

    def __post_init__(self) -> None:
        if self.sample_budget is not None:
            _positive_int("cache sample_budget", self.sample_budget)
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("cache seed must be a non-negative integer")
        if self.reduction_mode not in {
            "auto",
            "stable_shadow_cohort",
            "anonymous_inner",
        }:
            raise ValueError("unknown cache reduction mode")
        if self.unknown_traversal not in {"reject", "row_major_if_proved"}:
            raise ValueError("unknown cache traversal policy")
        if self.transaction_policy not in {"ideal_aligned", "payload_only"}:
            raise ValueError("unknown cache transaction policy")


@dataclass(frozen=True)
class CacheTraversalSnapshot:
    kind: Literal["panel_row", "row_major"]
    source: Literal[
        "semantic_threadblock_swizzle",
        "semantic_default_launch_order",
        "policy_row_major_if_proved",
    ]
    sm_count: int
    row_panel: int | None = None
    wave_size: int | None = None
    # Cache-coordinate order, not runtime CTA execution order. RowMajorTraversal
    # varies the last coordinate fastest; retain the source binding explicitly.
    coordinate_bindings: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _positive_int("cache traversal sm_count", self.sm_count)
        if self.kind == "panel_row":
            if self.row_panel is None or self.wave_size is not None:
                raise ValueError("panel traversal requires only row_panel")
            _positive_int("cache traversal row_panel", self.row_panel)
        elif self.kind == "row_major":
            if self.wave_size is None or self.row_panel is not None:
                raise ValueError("row-major traversal requires only wave_size")
            _positive_int("cache traversal wave_size", self.wave_size)
        else:
            raise ValueError("unknown cache traversal kind")


@dataclass(frozen=True)
class CachePhaseAccessWork:
    """Logical bytes for one phase occurrence, supplied by semantic Work."""

    access_id: str
    operation_id: str
    phase_id: str
    bytes_per_phase_occurrence: int | None

    def __post_init__(self) -> None:
        for name in ("access_id", "operation_id", "phase_id"):
            _text(name, getattr(self, name))
        value = self.bytes_per_phase_occurrence
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError("phase access bytes must be nonnegative integers or unknown")

