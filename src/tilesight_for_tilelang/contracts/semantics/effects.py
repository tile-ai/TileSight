"""Canonical contracts semantics effects definitions."""
from __future__ import annotations

from tilesight_for_tilelang.contracts.schema.semantic import CallEffect


_EFFECT_RANK = {
    "pure_arithmetic": 0,
    "conversion": 1,
    "sfu": 2,
    "memory_read": 3,
    "memory_write": 4,
    "atomic": 5,
    "control": 6,
    "sync": 7,
    "opaque": 8,
}


def canonical_effect_set(*effects: CallEffect) -> tuple[CallEffect, ...]:
    if not effects:
        raise ValueError("a call surface requires at least one semantic effect")
    return tuple(sorted(set(effects), key=_EFFECT_RANK.__getitem__))  # type: ignore[return-value]
