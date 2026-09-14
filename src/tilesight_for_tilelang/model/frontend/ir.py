"""Small compatibility helpers for TileLang's TVM/TIRX Python objects."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from typing import Any


def _plain_string(value: Any) -> str:
    """Normalize TVM-FFI string subclasses to an exact built-in string."""

    return str(value).encode("utf-8").decode("utf-8")


def ir_value(value: Any) -> Any:
    """Convert common TVM scalar/container values without parsing IR text."""

    if value is None or type(value) in {str, int, float, bool}:
        return value
    type_name = type(value).__name__
    if type_name == "String":
        return _plain_string(value)
    if type_name == "IntImm":
        raw = int(value.value)
        if str(getattr(value, "dtype", "")) == "bool":
            return bool(raw)
        return raw
    if type_name == "FloatImm":
        return float(value.value)
    if type_name == "StringImm":
        return _plain_string(value.value)
    if isinstance(value, Mapping) or hasattr(value, "items"):
        try:
            return {_plain_string(key): ir_value(item) for key, item in value.items()}
        except TypeError:
            pass
    if isinstance(value, (tuple, list)) or type_name in {"Array", "ShapeTuple"}:
        return [ir_value(item) for item in value]
    return _plain_string(value)


def expr_value(value: Any) -> int | str:
    converted = ir_value(value)
    return converted if type(converted) is int else _plain_string(value)


def dtype_bytes(dtype: str) -> int | float:
    """Return scalar byte width for the dtype forms used by TileLang buffers."""

    text = str(dtype)
    if text == "bool":
        return 1
    if text in {"float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz"}:
        # Encoding suffixes are not bit widths (e5m2 must not become 2 bits).
        return 1
    match = re.search(r"(\d+)$", text)
    if not match:
        raise ValueError(f"Cannot determine byte width for dtype {dtype!r}")
    return int(match.group(1)) / 8


def structural_hash(prim_func: Any, script: str) -> str:
    try:
        import tvm

        # TVM exposes the structural hash through a signed int64 Python value.
        # Preserve the underlying 64 bits so the serialized identifier is a
        # canonical hexadecimal token rather than a platform-shaped "-..."
        # string.
        value = int(tvm.ir.structural_hash(prim_func)) & ((1 << 64) - 1)
        return f"{value:016x}"
    except Exception:
        return hashlib.sha256(script.encode("utf-8")).hexdigest()
