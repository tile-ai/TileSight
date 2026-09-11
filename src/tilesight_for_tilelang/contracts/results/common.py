"""Canonical common result contracts."""
from __future__ import annotations

from collections.abc import Mapping

from dataclasses import dataclass, field, fields, is_dataclass

from math import isfinite

from typing import Any, Literal

from .. import content_digest

from ..core import (
    AnalysisProvenance,
    CensusReport,
    CompilationArtifact,
    DeviceInfo,
    Diagnostic,
    EntryArtifact,
    StageResult,
    _freeze_json_mapping,
)



REPORT_SCHEMA_VERSION = "tilesight-for-tilelang-profile/1.4"


MODEL_REPORT_SCHEMA_VERSION = "tilesight-for-tilelang-model-performance/2"


def _identifier(name: str, value: str) -> str:
    if type(value) is not str or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _digest(name: str, value: str) -> str:
    _identifier(name, value)
    if len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _unique(name: str, values: tuple[str, ...], *, nonempty: bool = False) -> None:
    if nonempty and not values:
        raise ValueError(f"{name} must be non-empty")
    if any(type(item) is not str or not item for item in values):
        raise ValueError(f"{name} must contain non-empty strings")
    if len(values) != len(set(values)):
        raise ValueError(f"{name} must be unique")


def _rate(name: str, value: float) -> float:
    result = float(value)
    if not isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be finite and lie in [0, 1]")
    return result


def _nonnegative(name: str, value: float) -> float:
    result = float(value)
    if not isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result

