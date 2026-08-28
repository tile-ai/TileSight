"""Strict tagged JSON codec for the frozen vNext analysis-plan contract."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from math import isfinite
from typing import Any

from . import vnext_schema
from .models import Diagnostic, FactSource, _FrozenJsonMap
from .vnext_schema import AnalysisPlanBundle, require_valid_vnext_bundle

TYPE_TAG = "$type"
MAP_TAG = "$map"


def _type_registry() -> dict[str, type[Any]]:
    result: dict[str, type[Any]] = {
        "Diagnostic": Diagnostic,
        "FactSource": FactSource,
    }
    for name in vnext_schema.__all__:
        value = getattr(vnext_schema, name, None)
        if isinstance(value, type) and is_dataclass(value):
            result[name] = value
    return result


def _encode(value: Any) -> Any:
    if type(value) is float and not isfinite(value):
        raise ValueError("vNext JSON floats must be finite")
    if is_dataclass(value):
        return {
            TYPE_TAG: type(value).__name__,
            **{item.name: _encode(getattr(value, item.name)) for item in fields(value)},
        }
    if type(value) in {dict, _FrozenJsonMap}:
        if any(type(key) is not str for key in value):
            raise TypeError("vNext JSON mapping keys must be exact strings")
        return {
            MAP_TAG: [
                [key, _encode(item)]
                for key, item in sorted(value.items(), key=lambda item: item[0])
            ]
        }
    if type(value) in {tuple, list}:
        return [_encode(item) for item in value]
    if type(value) in {set, frozenset}:
        return [_encode(item) for item in sorted(value, key=repr)]
    if value is None or type(value) in {str, int, float, bool}:
        return value
    raise TypeError(f"vNext codec does not support {type(value).__name__}")


def encode_analysis_plan_bundle(bundle: AnalysisPlanBundle) -> dict[str, Any]:
    """Validate and encode a bundle with explicit type tags and facts digest."""

    if type(bundle) is not AnalysisPlanBundle:
        raise TypeError("vNext JSON root must be exactly AnalysisPlanBundle")
    require_valid_vnext_bundle(bundle)
    encoded = _encode(bundle)
    if not isinstance(encoded, dict):  # pragma: no cover - root contract guard
        raise TypeError("analysis plan bundle did not encode to an object")
    return encoded


def _decode(value: Any, registry: Mapping[str, type[Any]]) -> Any:
    if type(value) is list:
        return tuple(_decode(item, registry) for item in value)
    if type(value) is float and not isfinite(value):
        raise ValueError("vNext JSON floats must be finite")
    if type(value) is not dict:
        if value is None or type(value) in {str, int, float, bool}:
            return value
        raise TypeError(f"invalid vNext JSON leaf: {type(value).__name__}")
    if any(type(key) is not str for key in value):
        raise TypeError("vNext JSON object keys must be exact strings")
    type_name = value.get(TYPE_TAG)
    if type_name is None and set(value) == {MAP_TAG}:
        entries = value[MAP_TAG]
        if type(entries) is not list:
            raise TypeError("vNext encoded map entries must be an array")
        result: dict[str, Any] = {}
        for entry in entries:
            if (
                type(entry) is not list
                or len(entry) != 2
                or type(entry[0]) is not str
            ):
                raise TypeError("vNext encoded map entry must be [string, value]")
            if entry[0] in result:
                raise ValueError(f"duplicate vNext encoded map key: {entry[0]!r}")
            result[entry[0]] = _decode(entry[1], registry)
        return result
    if type_name is None:
        raise ValueError("untagged object is not valid vNext codec data")
    if type(type_name) is not str or type_name not in registry:
        raise ValueError(f"unknown vNext codec type: {type_name!r}")
    contract = registry[type_name]
    contract_fields = fields(contract)
    expected = {TYPE_TAG, *(item.name for item in contract_fields)}
    actual = set(value)
    if actual != expected:
        raise ValueError(
            f"{type_name} fields mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    arguments = {
        item.name: _decode(value[item.name], registry)
        for item in contract_fields
        if item.init
    }
    instance = contract(**arguments)
    for item in contract_fields:
        if item.init:
            continue
        encoded_value = _decode(value[item.name], registry)
        if getattr(instance, item.name) != encoded_value:
            raise ValueError(
                f"{type_name}.{item.name} does not match recomputed contract value"
            )
    return instance


def decode_analysis_plan_bundle(
    payload: Mapping[str, Any],
    *,
    validate: bool = True,
) -> AnalysisPlanBundle:
    """Decode tagged JSON and enforce all Phase 0 postconditions by default."""

    if type(payload) is not dict:
        raise TypeError("vNext JSON payload must be a plain dict")
    bundle = _decode(payload, _type_registry())
    if type(bundle) is not AnalysisPlanBundle:
        raise TypeError("vNext JSON root must be exactly AnalysisPlanBundle")
    if validate:
        require_valid_vnext_bundle(bundle)
    return bundle


__all__ = ["decode_analysis_plan_bundle", "encode_analysis_plan_bundle"]
