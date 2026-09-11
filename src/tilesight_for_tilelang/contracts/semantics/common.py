"""Canonical contracts semantics common definitions."""
from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Any
import json


CALL_SEMANTIC_REGISTRY_SCHEMA_VERSION = "tilelang-call-semantics/v1"


CALL_MATCHER_ID = "tilesight_for_tilelang.call_semantics.exact_identity"


CALL_MATCHER_VERSION = "1"


CALL_EFFECT_PROJECTOR_ID = "tilesight_for_tilelang.call_semantics.effects"


CALL_EFFECT_PROJECTOR_VERSION = "1"


CALL_HISTOGRAM_PROJECTOR_ID = "tilesight_for_tilelang.call_semantics.histogram"


CALL_HISTOGRAM_PROJECTOR_VERSION = "1"


CALL_RESULT_PROJECTOR_ID = "tilesight_for_tilelang.call_semantics.result"


CALL_RESULT_PROJECTOR_VERSION = "1"


def _require_text(label: str, value: Any) -> None:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{label} must be a normalized non-empty string")


def _canonical_json(value: Mapping[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _require_digest(label: str, value: Any) -> None:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")


def _require_unique_text(label: str, values: tuple[str, ...]) -> None:
    if not values or len(values) != len(set(values)):
        raise ValueError(f"{label} must be non-empty and unique")
    for value in values:
        _require_text(label, value)


def _wire(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _wire(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_wire(item) for item in value]
    return value
