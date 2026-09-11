"""Canonical contracts schema common definitions."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import fields
from dataclasses import is_dataclass
from dataclasses import replace
from enum import Enum
from functools import cache
from math import isfinite
from tilesight_for_tilelang.contracts.core import Diagnostic
from tilesight_for_tilelang.contracts.core import _FrozenJsonMap
from tilesight_for_tilelang.contracts.core import _mapping_items
from types import UnionType
from typing import Any
from typing import Literal
from typing import Union
from typing import get_args
from typing import get_origin
from typing import get_type_hints


VNEXT_SCHEMA_VERSION = "1.36"


@cache
def _resolved_type_hints(value_type: type[Any]) -> dict[str, Any]:
    """Resolve immutable schema annotations once per dataclass type."""

    return get_type_hints(value_type)


CoverageState = Literal["complete", "partial", "failed"]


PhysicalTransportKind = Literal[
    "tma", "cp_async", "vector_ldst", "scalar_ldst", "unknown"
]


def _require_choice(label: str, value: str, allowed: set[str]) -> None:
    if value not in allowed:
        raise ValueError(
            f"{label} must be one of {tuple(sorted(allowed))}; got {value!r}"
        )


def _deep_immutable(value: Any) -> Any:
    """Clone nested contract data and make every collection immutable."""

    if isinstance(value, Mapping):
        items = _mapping_items("vNext contract mapping", value)
        if any(type(key) is not str for key, _item in items):
            raise TypeError("vNext contract mapping keys must be exact strings")
        return _FrozenJsonMap(
            tuple((key, _deep_immutable(item)) for key, item in items)
        )
    if type(value) in {tuple, list}:
        return tuple(_deep_immutable(item) for item in value)
    if isinstance(value, Sequence) and type(value) not in {str, bytes, bytearray}:
        raise TypeError("vNext sequences must use a plain trusted list or tuple")
    if type(value) in {set, frozenset}:
        return frozenset(_deep_immutable(item) for item in value)
    if isinstance(value, (set, frozenset)):
        raise TypeError("vNext sets must use a plain trusted set or frozenset")
    if is_dataclass(value):
        updates = {
            item.name: _deep_immutable(getattr(value, item.name))
            for item in fields(value)
            if item.init
        }
        return replace(value, **updates)
    return value


def _require_instance_tuple(
    label: str, value: tuple[Any, ...], expected: type[Any]
) -> None:
    invalid = tuple(type(item).__name__ for item in value if type(item) is not expected)
    if invalid:
        raise TypeError(f"{label} contains invalid member types: {invalid}")


def _require_json_mapping(label: str, value: Mapping[str, Any]) -> None:
    def valid(item: Any) -> bool:
        if isinstance(item, Enum):
            return False
        if type(item) is float and not isfinite(item):
            return False
        if item is None or type(item) in {str, int, float, bool}:
            return True
        if type(item) in {tuple, list}:
            return all(valid(child) for child in item)
        if isinstance(item, Mapping):
            try:
                items = _mapping_items(label, item)
            except TypeError:
                return False
            return all(type(key) is str and valid(child) for key, child in items)
        return False

    if not isinstance(value, Mapping) or not valid(value):
        raise TypeError(f"{label} must contain only JSON-like values")


def _collect_type_errors(
    value: Any,
    annotation: Any,
    path: str,
) -> list[str]:
    """Recursively enforce dataclass field annotations at the public boundary."""

    if annotation is Any:
        return []
    origin = get_origin(annotation)
    arguments = get_args(annotation)
    if origin is Literal:
        return (
            []
            if any(type(value) is type(item) and value == item for item in arguments)
            else [path]
        )
    if origin in {Union, UnionType}:
        return (
            []
            if any(not _collect_type_errors(value, item, path) for item in arguments)
            else [path]
        )
    if origin is tuple:
        if type(value) is not tuple:
            return [path]
        if len(arguments) == 2 and arguments[1] is Ellipsis:
            return [
                error
                for index, item in enumerate(value)
                for error in _collect_type_errors(
                    item, arguments[0], f"{path}[{index}]"
                )
            ]
        if len(value) != len(arguments):
            return [path]
        return [
            error
            for index, (item, item_type) in enumerate(
                zip(value, arguments, strict=True)
            )
            for error in _collect_type_errors(item, item_type, f"{path}[{index}]")
        ]
    if origin in {dict, Mapping}:
        if type(value) not in {dict, _FrozenJsonMap}:
            return [path]
        key_type, item_type = arguments or (Any, Any)
        return [
            error
            for key, item in value.items()
            for error in (
                *_collect_type_errors(key, key_type, f"{path}.<key>"),
                *_collect_type_errors(item, item_type, f"{path}[{key!r}]"),
            )
        ]
    if isinstance(annotation, type):
        if is_dataclass(annotation) or annotation in {str, int, float, bool}:
            if type(value) is not annotation:
                return [path]
        elif not isinstance(value, annotation):
            return [path]
        if is_dataclass(value):
            hints = _resolved_type_hints(type(value))
            return [
                error
                for item in fields(value)
                for error in _collect_type_errors(
                    getattr(value, item.name),
                    hints.get(item.name, Any),
                    f"{path}.{item.name}",
                )
            ]
        return []
    return []


@dataclass(frozen=True)
class PostconditionReport:
    valid: bool
    diagnostics: tuple[Diagnostic, ...]
    effective_coverage_state: CoverageState


def _error(code: str, message: str, **details: Any) -> Diagnostic:
    return Diagnostic(
        code,
        "error",
        message,
        details=details,
        stage="schema_validation",
        boundary="adapter.vnext.postcondition",
    )


def _duplicate_ids(values: tuple[str, ...]) -> tuple[str, ...]:
    counts = Counter(values)
    return tuple(sorted(value for value, count in counts.items() if count > 1))


def _invalid_identity_paths(value: Any, path: str) -> tuple[str, ...]:
    """Find empty or whitespace-padded identities throughout a public contract."""

    invalid: list[str] = []
    if not is_dataclass(value):
        return ()
    for item in fields(value):
        child = getattr(value, item.name)
        child_path = f"{path}.{item.name}"
        identity_field = item.name == "id" or item.name.endswith(("_id", "_ids"))
        if identity_field:
            candidates = child if isinstance(child, tuple) else (child,)
            for index, candidate in enumerate(candidates):
                if candidate is None:
                    continue
                if type(candidate) is str and (
                    not candidate or candidate != candidate.strip()
                ):
                    suffix = f"[{index}]" if isinstance(child, tuple) else ""
                    invalid.append(f"{child_path}{suffix}")
        if is_dataclass(child):
            invalid.extend(_invalid_identity_paths(child, child_path))
        elif isinstance(child, tuple):
            for index, entry in enumerate(child):
                if is_dataclass(entry):
                    invalid.extend(
                        _invalid_identity_paths(entry, f"{child_path}[{index}]")
                    )
    return tuple(invalid)
