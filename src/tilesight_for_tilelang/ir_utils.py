"""Small compatibility helpers for TileLang's TVM/TIRX Python objects."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from typing import Any


def ir_value(value: Any) -> Any:
    """Convert common TVM scalar/container values without parsing IR text."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    type_name = type(value).__name__
    if type_name == "IntImm":
        raw = int(value.value)
        if str(getattr(value, "dtype", "")) == "bool":
            return bool(raw)
        return raw
    if type_name == "FloatImm":
        return float(value.value)
    if type_name == "StringImm":
        return str(value.value)
    if isinstance(value, Mapping) or hasattr(value, "items"):
        try:
            return {str(key): ir_value(item) for key, item in value.items()}
        except TypeError:
            pass
    if isinstance(value, (tuple, list)) or type_name in {"Array", "ShapeTuple"}:
        return [ir_value(item) for item in value]
    return str(value)


def expr_value(value: Any) -> int | str:
    converted = ir_value(value)
    return converted if isinstance(converted, int) else str(value)


def dtype_bytes(dtype: str) -> int | float:
    """Return scalar byte width for the dtype forms used by TileLang buffers."""

    text = str(dtype)
    if text == "bool":
        return 1
    match = re.search(r"(\d+)$", text)
    if not match:
        raise ValueError(f"Cannot determine byte width for dtype {dtype!r}")
    return int(match.group(1)) / 8


def structural_hash(prim_func: Any, script: str) -> str:
    try:
        import tvm

        return f"{int(tvm.ir.structural_hash(prim_func)):016x}"
    except Exception:
        return hashlib.sha256(script.encode("utf-8")).hexdigest()
