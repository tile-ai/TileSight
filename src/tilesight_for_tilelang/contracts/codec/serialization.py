"""JSON conversion helpers for adapter-owned data structures."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any


def to_jsonable(value: Any) -> Any:
    """Convert adapter data to deterministic JSON-compatible objects."""

    adapter_projection = getattr(value, "__adapter_json__", None)
    if callable(adapter_projection):
        return to_jsonable(adapter_projection())
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(value[key]) for key in value}
    if is_dataclass(value):
        # ``dataclasses.asdict`` deep-copies every non-dataclass leaf.  TVM FFI
        # scalar/container values can appear as inspectable plan metadata, and
        # deepcopying them may double-release the underlying handle.  Walk
        # fields directly and stringify only at the final unsupported leaf.
        return {
            field.name: to_jsonable(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (tuple, list, set, frozenset)):
        return [to_jsonable(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def dumps(value: Any, *, indent: int = 2) -> str:
    return json.dumps(
        to_jsonable(value),
        ensure_ascii=False,
        indent=indent,
        sort_keys=True,
        allow_nan=False,
    )


def dump(value: Any, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(dumps(value) + "\n", encoding="utf-8")
