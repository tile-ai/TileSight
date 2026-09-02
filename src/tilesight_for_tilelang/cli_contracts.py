"""Private versioned contracts between the CLI controller and worker."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import FALLBACK_ERROR_CODES

WORKER_PROTOCOL_VERSION = "2.0"
WORKER_FAILURE_SCHEMA = "tilesight-for-tilelang-worker-failure/1.0"

_PROFILE_KEYS = frozenset(
    {
        "file",
        "function",
        "factory_args",
        "specialization",
        "prim_func",
        "gpu",
        "target",
        "ir_only",
        "device",
        "calibration",
        "source_root",
        "cache_dir",
        "artifact_dir",
        "compile_options",
        "cache_l2_hit_rate_threshold",
    }
)


def canonical_json(value: Any) -> str:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def atomic_write_json(path: str | Path, value: Any) -> None:
    atomic_write_bytes(path, canonical_json(value).encode("utf-8"))


def atomic_write_bytes(path: str | Path, value: bytes) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=str(destination.parent),
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_json_object(path: str | Path) -> dict[str, Any]:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON number {value!r} is not allowed")

    payload = json.loads(
        Path(path).read_text(encoding="utf-8"),
        parse_constant=reject_constant,
    )
    if not isinstance(payload, dict):
        raise ValueError("JSON payload must be an object")
    return payload


@dataclass(frozen=True)
class CliProfileRequest:
    profile_kwargs: dict[str, Any]
    protocol_version: str = WORKER_PROTOCOL_VERSION

    def __post_init__(self) -> None:
        if self.protocol_version != WORKER_PROTOCOL_VERSION:
            raise ValueError(
                f"unsupported worker protocol {self.protocol_version!r}; "
                f"expected {WORKER_PROTOCOL_VERSION!r}"
            )
        unknown = set(self.profile_kwargs) - _PROFILE_KEYS
        if unknown:
            raise ValueError(f"unsupported worker profile fields: {sorted(unknown)}")
        missing = {"file", "function", "gpu"} - set(self.profile_kwargs)
        if missing:
            raise ValueError(f"worker request is missing fields: {sorted(missing)}")
        for name in ("file", "function", "gpu"):
            if (
                not isinstance(self.profile_kwargs[name], str)
                or not self.profile_kwargs[name]
            ):
                raise ValueError(
                    f"worker request field {name!r} must be a non-empty string"
                )
        for name in ("factory_args", "specialization", "compile_options"):
            value = self.profile_kwargs.get(name)
            if value is not None and not isinstance(value, dict):
                raise ValueError(f"worker request field {name!r} must be an object")
        threshold = self.profile_kwargs.get("cache_l2_hit_rate_threshold", 0.5)
        if (
            type(threshold) not in {int, float}
            or not math.isfinite(float(threshold))
            or not 0.0 <= float(threshold) <= 1.0
        ):
            raise ValueError(
                "worker request cache_l2_hit_rate_threshold must lie in [0, 1]"
            )
        canonical_json(self.to_payload())

    def to_payload(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "profile_kwargs": dict(self.profile_kwargs),
        }

    @classmethod
    def from_payload(cls, value: Any) -> CliProfileRequest:
        if not isinstance(value, Mapping):
            raise ValueError("worker request must be a JSON object")
        if set(value) != {"protocol_version", "profile_kwargs"}:
            raise ValueError("worker request has unexpected top-level fields")
        kwargs = value.get("profile_kwargs")
        if not isinstance(kwargs, Mapping):
            raise ValueError("worker profile_kwargs must be a JSON object")
        return cls(
            protocol_version=str(value.get("protocol_version")),
            profile_kwargs=dict(kwargs),
        )


def worker_failure_payload(
    *,
    code: str,
    boundary: str,
    exception_type: str,
    exception_message: str,
) -> dict[str, Any]:
    if code not in FALLBACK_ERROR_CODES:
        raise ValueError(f"worker failure code is not adapter-owned: {code!r}")
    return {
        "schema": WORKER_FAILURE_SCHEMA,
        "code": code,
        "boundary": boundary,
        "exception_type": exception_type,
        "exception_message": exception_message,
    }


def require_valid_worker_failure(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("worker failure payload must be an object")
    payload = dict(value)
    if payload.get("schema") != WORKER_FAILURE_SCHEMA:
        raise ValueError("worker failure schema is unsupported")
    if payload.get("code") not in FALLBACK_ERROR_CODES:
        raise ValueError("worker failure code is not adapter-owned")
    for name in ("boundary", "exception_type", "exception_message"):
        if not isinstance(payload.get(name), str):
            raise ValueError(f"worker failure field {name!r} must be a string")
    return payload


__all__ = [
    "WORKER_FAILURE_SCHEMA",
    "WORKER_PROTOCOL_VERSION",
    "CliProfileRequest",
    "atomic_write_bytes",
    "atomic_write_json",
    "canonical_json",
    "load_json_object",
    "require_valid_worker_failure",
    "worker_failure_payload",
]
