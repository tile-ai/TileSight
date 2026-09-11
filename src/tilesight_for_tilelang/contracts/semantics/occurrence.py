"""Canonical contracts semantics occurrence definitions."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from dataclasses import dataclass
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.identity.kernel import CompiledKernelKey
from tilesight_for_tilelang.contracts.semantics.common import _require_text
from tilesight_for_tilelang.contracts.semantics.common import _wire
from typing import Any


@dataclass(frozen=True)
class CallGuardStep:
    control_fact_id: str
    arm_region_id: str
    predicate_outcome: str

    def __post_init__(self) -> None:
        _require_text("control_fact_id", self.control_fact_id)
        _require_text("arm_region_id", self.arm_region_id)
        if self.predicate_outcome not in {"true", "false", "case"}:
            raise ValueError("call guard predicate outcome is invalid")


@dataclass(frozen=True)
class CallAlternativeKey:
    kernel: CompiledKernelKey
    owner_fact_id: str
    owner_kind: str
    guard_path: tuple[CallGuardStep, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.kernel, CompiledKernelKey):
            raise TypeError("call alternative requires a compiled kernel")
        _require_text("owner_fact_id", self.owner_fact_id)
        if self.owner_kind not in {"operation", "control", "call_local"}:
            raise ValueError("call alternative owner kind is invalid")
        if any(not isinstance(item, CallGuardStep) for item in self.guard_path):
            raise TypeError("call alternative guard path is not typed")
        control_ids = tuple(item.control_fact_id for item in self.guard_path)
        if len(control_ids) != len(set(control_ids)):
            raise ValueError("call alternative repeats a control guard")

    @property
    def digest(self) -> str:
        return content_digest(_wire(asdict(self)))


@dataclass(frozen=True)
class GuardedCallOccurrenceKey:
    kernel: CompiledKernelKey
    semantic_call_id: str
    alternative_key: CallAlternativeKey

    def __post_init__(self) -> None:
        if not isinstance(self.kernel, CompiledKernelKey):
            raise TypeError("guarded call requires a compiled kernel")
        if self.alternative_key.kernel != self.kernel:
            raise ValueError("guarded call and alternative owners disagree")
        _require_text("semantic_call_id", self.semantic_call_id)

    @property
    def digest(self) -> str:
        return content_digest(_wire(asdict(self)))


def canonical_call_identity_payload(call: Mapping[str, Any]) -> dict[str, Any]:
    """Project a full or compact semantic call to the frozen occurrence shape."""

    required = {
        "id",
        "occurrence_ids",
        "call_surface_id",
        "operator_identity",
        "callee_identity",
        "effect_set",
        "resolution",
    }
    missing = required - set(call)
    if missing:
        raise ValueError(
            f"call occurrence is missing identity fields: {sorted(missing)}"
        )
    return {
        "id": call["id"],
        "occurrence_ids": list(call["occurrence_ids"]),
        "call_surface_id": call["call_surface_id"],
        "operator_identity": call["operator_identity"],
        "callee_identity": call["callee_identity"],
        "effect_set": list(call["effect_set"]),
        "resolution": call["resolution"],
    }
