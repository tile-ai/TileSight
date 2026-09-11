"""Canonical contracts semantics surface definitions."""
from __future__ import annotations

from dataclasses import dataclass
from tilesight_for_tilelang.contracts.schema.semantic import CallEffect
from tilesight_for_tilelang.contracts.semantics.effects import canonical_effect_set


@dataclass(frozen=True)
class CallSurface:
    surface_id: str
    operator: str
    external_callee: str | None
    effect_set: tuple[CallEffect, ...]
    semantic_opcode: str | None = None
    semantic_kind: str | None = None
    work_kind: str | None = None
    operation_category: str | None = None
    result_semantics_id: str | None = None
    schema_version: str = "v1"
    synchronization_protocol: str = "synchronous"

    def __post_init__(self) -> None:
        if not self.surface_id or not self.operator:
            raise ValueError("call surface identity/operator must not be empty")
        if self.effect_set != canonical_effect_set(*self.effect_set):
            raise ValueError("call surface effects must be canonical")
        if "opaque" in self.effect_set:
            raise ValueError("registered call surfaces cannot carry opaque effects")

    @property
    def key(self) -> tuple[str, str | None, str]:
        return self.operator, self.external_callee, self.schema_version

    @property
    def legacy_side_effect_status(self) -> str:
        """Project exact effects for the transitional SemanticOperationFact field."""

        effects = set(self.effect_set)
        if effects <= {"pure_arithmetic", "conversion", "sfu", "control", "sync"}:
            return "pure"
        if "memory_write" in effects or "atomic" in effects:
            return "read_write" if "memory_read" in effects else "write"
        if "memory_read" in effects:
            return "read"
        return "unknown"
