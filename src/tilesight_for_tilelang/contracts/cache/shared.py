"""Shared cache evidence fields; no model or presentation dependencies."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class CacheModelAssumptionFields:
    """Common measured/configured fields; boundary-specific validation stays local."""

    model_revision: str
    backend: Literal["tile_reuse_distance"]
    distance_unit: Literal["tile_allocation"]
    reuse_unit_bytes: float
    reuse_unit_policy: Literal["minimum_enabled_allocation"]
    l2_associativity: int
    l2_cacheline_bytes: int
    field_sources: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class CacheTraversal:
    """Traversal identity common to internal evidence and frozen v1 reports."""

    kind: Literal["panel_row", "row_major"]
    source: str
    sm_count: int
    row_panel: int | None = None
    wave_size: int | None = None

    def __post_init__(self) -> None:
        if not self.source or type(self.sm_count) is not int or self.sm_count <= 0:
            raise ValueError("cache traversal provenance requires stable identity")
        if self.kind == "panel_row":
            if (
                type(self.row_panel) is not int
                or self.row_panel <= 0
                or self.wave_size is not None
            ):
                raise ValueError("panel traversal provenance is invalid")
        elif self.kind == "row_major":
            if (
                type(self.wave_size) is not int
                or self.wave_size <= 0
                or self.row_panel is not None
            ):
                raise ValueError("row-major traversal provenance is invalid")
        else:
            raise ValueError("unknown cache traversal provenance")
