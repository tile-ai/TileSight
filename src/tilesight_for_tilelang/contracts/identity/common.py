"""Canonical contracts identity common definitions."""
from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Any
import re


COVERAGE_IDENTITY_SCHEMA_VERSION = "tileops-coverage-identity/v2"


_DIGEST_PATTERN = re.compile(r"(?:sha256:)?[0-9a-f]{64}")


def _require_text(name: str, value: str) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a non-empty exact string")


def _require_digest(name: str, value: str) -> None:
    if type(value) is not str or _DIGEST_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


def _wire_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _wire_value(item) for key, item in value.items()}
    if type(value) in {list, tuple}:
        return [_wire_value(item) for item in value]
    return value
