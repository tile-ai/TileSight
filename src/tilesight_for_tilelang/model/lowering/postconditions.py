"""Static postconditions applied to private official-IR assembly."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def validate_production_phases(
    *, phases: Iterable[Any], expected_phase_ids: tuple[str, ...]
) -> tuple[str, ...]:
    """Reject static Timing and phase coverage drift.

    This function intentionally uses the tiny official ``Phase`` surface
    (``name`` and ``timing``) without importing TileSight.  The private
    assembler will call it after constructing official objects.
    """

    phases = tuple(phases)
    errors: list[str] = []
    names = tuple(getattr(phase, "name", None) for phase in phases)
    if any(type(name) is not str or not name for name in names):
        errors.append("assembled phase lacks a normalized name")
    if len(names) != len(set(names)):
        errors.append("assembled phase names contain duplicates")
    if set(names) != set(expected_phase_ids) or len(names) != len(expected_phase_ids):
        errors.append("assembled phases do not exactly cover expected phase IDs")
    static = tuple(
        name
        for name, phase in zip(names, phases)
        if getattr(phase, "timing", object()) is not None
    )
    if static:
        errors.append(f"production phases carry forbidden static Timing: {static}")
    return tuple(errors)


__all__ = ["validate_production_phases"]
