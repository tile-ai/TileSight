"""Small deterministic helpers shared by public-entry contracts."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Any


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        items = tuple(value.items())
        if any(type(key) is not str for key, _item in items):
            raise TypeError("canonical JSON mapping keys must be exact strings")
        return {
            key: _json_value(item)
            for key, item in sorted(items, key=lambda pair: pair[0])
        }
    if is_dataclass(value):
        return _json_value(asdict(value))
    if type(value) in {list, tuple}:
        return [_json_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or type(value) in {bool, int, str}:
        return value
    if type(value) is float:
        if not isfinite(value):
            raise TypeError("canonical JSON floats must be finite")
        return value
    raise TypeError(f"value of type {type(value).__name__} is not canonical-JSON serializable")


def canonical_json(value: Any) -> str:
    """Return one stable JSON representation for cache/provenance identities."""

    return json.dumps(
        _json_value(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def content_digest(value: Any) -> str:
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def byte_digest(value: bytes) -> str:
    return sha256(value).hexdigest()


def text_digest(value: str) -> str:
    return byte_digest(value.encode("utf-8"))


def normalize_compile_options(options: Mapping[str, Any] | None) -> tuple[tuple[str, Any], ...]:
    """Normalize options before they enter ``CompilationCacheKey``.

    Values must remain JSON data.  Runtime compiler objects are deliberately
    rejected because their repr is neither portable nor stable.
    """

    normalized = _json_value(dict(options or {}))
    return tuple((key, normalized[key]) for key in sorted(normalized))


def normalize_target_arch(value: str) -> str:
    text = value.strip().lower().replace("-", "_")
    match = re.fullmatch(r"sm_?(\d+)(a?)", text)
    return f"sm_{match.group(1)}{match.group(2)}" if match is not None else text


def git_source_commit(module_file: str | None) -> str | None:
    """Best-effort source identity for editable/dev installations."""

    if module_file is None:
        return None
    try:
        completed = subprocess.run(
            ["git", "-C", str(Path(module_file).resolve().parent), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    candidate = completed.stdout.strip()
    return candidate.lower() if completed.returncode == 0 and re.fullmatch(r"[0-9a-fA-F]{40}", candidate) else None
