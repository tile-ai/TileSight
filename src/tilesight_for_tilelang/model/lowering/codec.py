"""Strict JSON codec for public lowering contracts.

Private structural projections, assembled TileSight IR, probe oracles, probe
numeric results, and calibration payloads are intentionally absent from the
registry and fail closed if passed to this codec.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from math import isfinite
from typing import Any

import tilesight_for_tilelang.coverage_contracts as coverage_contracts
from tilesight_for_tilelang.contracts.core import Diagnostic
import tilesight_for_tilelang.model.lowering.capability as capability
import tilesight_for_tilelang.model.lowering.components as components
import tilesight_for_tilelang.contracts.work as contracts

TYPE_TAG = "$type"
MAP_TAG = "$map"
ENUM_TAG = "$enum"
SET_TAG = "$set"


def _registry() -> dict[str, type[Any]]:
    result: dict[str, type[Any]] = {"Diagnostic": Diagnostic}
    for module, names in (
        (contracts, contracts.__all__),
        (components, components.__all__),
        (capability, capability.__all__),
        (coverage_contracts, coverage_contracts.__all__),
    ):
        for name in names:
            value = getattr(module, name, None)
            if isinstance(value, type) and is_dataclass(value):
                result[name] = value
    return result


def _enum_registry() -> dict[str, type[Enum]]:
    result: dict[str, type[Enum]] = {}
    for name in coverage_contracts.__all__:
        value = getattr(coverage_contracts, name, None)
        if isinstance(value, type) and issubclass(value, Enum):
            result[name] = value
    return result


_ROOT_TYPES = (
    contracts.SemanticAnalysisReport,
    contracts.TileSightReadinessReport,
    contracts.TileSightReadinessSuite,
    contracts.LoweringRequestTemplate,
    contracts.LoweringRequest,
    contracts.ResultDecision,
    capability.CapabilityAssessment,
    capability.PreflightDecisionV2,
    capability.ReadinessReportEnvelopeV2,
    capability.ResultDecisionV2,
    capability.ResultObservationsV2,
)


def _encode(value: Any, registry: Mapping[str, type[Any]]) -> Any:
    if type(value) is float and not isfinite(value):
        raise ValueError("lowering JSON floats must be finite")
    if isinstance(value, Enum):
        enum_registry = _enum_registry()
        name = type(value).__name__
        if name not in enum_registry or enum_registry[name] is not type(value):
            raise TypeError(f"{type(value).__module__}.{name} is outside the codec")
        return {ENUM_TAG: name, "value": value.value}
    if is_dataclass(value):
        name = type(value).__name__
        if name not in registry or registry[name] is not type(value):
            raise TypeError(
                f"{type(value).__module__}.{name} is outside the public lowering codec"
            )
        return {
            TYPE_TAG: name,
            **{
                item.name: _encode(getattr(value, item.name), registry)
                for item in fields(value)
            },
        }
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise TypeError("lowering JSON map keys must be exact strings")
        return {
            MAP_TAG: [
                [key, _encode(child, registry)]
                for key, child in sorted(value.items(), key=lambda item: item[0])
            ]
        }
    if type(value) in {set, frozenset}:
        encoded = [_encode(item, registry) for item in value]
        return {SET_TAG: sorted(encoded, key=repr)}
    if type(value) in {tuple, list}:
        return [_encode(item, registry) for item in value]
    if value is None or type(value) in {str, int, float, bool}:
        return value
    raise TypeError(f"lowering codec does not support {type(value).__name__}")


def encode_lowering_contract(value: Any) -> dict[str, Any]:
    if type(value) not in _ROOT_TYPES:
        raise TypeError(
            "lowering codec root must be an auditable report, request, or decision"
        )
    encoded = _encode(value, _registry())
    if type(encoded) is not dict:  # pragma: no cover
        raise TypeError("lowering contract did not encode to an object")
    return encoded


def _decode(value: Any, registry: Mapping[str, type[Any]]) -> Any:
    if type(value) is list:
        return tuple(_decode(item, registry) for item in value)
    if value is None or type(value) in {str, int, bool}:
        return value
    if type(value) is float:
        if not isfinite(value):
            raise ValueError("lowering JSON floats must be finite")
        return value
    if type(value) is not dict:
        raise TypeError(f"invalid lowering JSON value: {type(value).__name__}")
    if any(type(key) is not str for key in value):
        raise TypeError("lowering JSON object keys must be exact strings")
    if set(value) == {MAP_TAG}:
        entries = value[MAP_TAG]
        if type(entries) is not list:
            raise TypeError("encoded lowering map must be an array")
        result: dict[str, Any] = {}
        for entry in entries:
            if type(entry) is not list or len(entry) != 2 or type(entry[0]) is not str:
                raise TypeError("encoded lowering map entries must be [string, value]")
            if entry[0] in result:
                raise ValueError(f"duplicate encoded lowering key: {entry[0]!r}")
            result[entry[0]] = _decode(entry[1], registry)
        return result
    if set(value) == {ENUM_TAG, "value"}:
        name = value[ENUM_TAG]
        if type(name) is not str or name not in _enum_registry():
            raise ValueError(f"unknown lowering codec enum: {name!r}")
        return _enum_registry()[name](value["value"])
    if set(value) == {SET_TAG}:
        entries = value[SET_TAG]
        if type(entries) is not list:
            raise TypeError("encoded lowering set must be an array")
        return frozenset(_decode(item, registry) for item in entries)
    name = value.get(TYPE_TAG)
    if type(name) is not str or name not in registry:
        raise ValueError(f"unknown lowering codec type: {name!r}")
    owner = registry[name]
    declared = fields(owner)
    expected = {TYPE_TAG, *(item.name for item in declared)}
    if set(value) != expected:
        raise ValueError(
            f"{name} fields mismatch: missing={sorted(expected - set(value))}, "
            f"extra={sorted(set(value) - expected)}"
        )
    return owner(
        **{
            item.name: _decode(value[item.name], registry)
            for item in declared
            if item.init
        }
    )


def decode_lowering_contract(payload: Mapping[str, Any]) -> Any:
    if type(payload) is not dict:
        raise TypeError("lowering JSON root must be a plain dict")
    decoded = _decode(payload, _registry())
    if type(decoded) not in _ROOT_TYPES:
        raise TypeError("decoded lowering root is not a public contract")
    return decoded


__all__ = ["decode_lowering_contract", "encode_lowering_contract"]
