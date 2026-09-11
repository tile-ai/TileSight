"""Bit-exact floating literal construction and projection.

The semantic schema stores floating-point values as bits rather than JSON
numbers.  This keeps signed zero, infinities, and NaN payloads stable across
report/manifest round trips while allowing legacy consumers to request a
Python value explicitly during migration.
"""

from __future__ import annotations

import math
import struct

from tilesight_for_tilelang.contracts.schema.semantic import FloatLiteralFact


class LossyLiteralProjectionError(ValueError):
    """Raised when an exact consumer attempts to project a lossy literal."""


_FORMATS = {
    "float16": (">e", 16),
    "float32": (">f", 32),
    "float64": (">d", 64),
}


def _float8_e4m3fn_decode(bits: int) -> float:
    if not 0 <= bits <= 0xFF:
        raise ValueError("float8_e4m3fn payload must fit one byte")
    sign = -1.0 if bits & 0x80 else 1.0
    exponent = (bits >> 3) & 0xF
    mantissa = bits & 0x7
    if exponent == 0xF and mantissa == 0x7:
        return math.copysign(math.nan, sign)
    if exponent == 0:
        value = mantissa * (2.0**-9)
    else:
        value = (1.0 + mantissa / 8.0) * (2.0 ** (exponent - 7))
    return math.copysign(value, sign)


def _float8_e4m3fn_bits(value: float) -> int:
    if math.isnan(value):
        return 0xFF if math.copysign(1.0, value) < 0 else 0x7F
    if math.isinf(value):
        raise ValueError("float8_e4m3fn has no infinity encoding")
    if value == 0.0:
        return 0x80 if math.copysign(1.0, value) < 0 else 0
    negative = value < 0
    magnitude = abs(value)
    candidates = tuple(
        (bits, _float8_e4m3fn_decode(bits))
        for bits in range(0x7F)
        if not math.isnan(_float8_e4m3fn_decode(bits))
    )
    selected, _decoded = min(
        candidates,
        key=lambda item: (abs(item[1] - magnitude), item[0] & 1, item[0]),
    )
    return selected | (0x80 if negative else 0)


def _normalize_dtype(dtype: str) -> str:
    normalized = dtype.strip().lower()
    aliases = {"half": "float16", "float": "float32", "double": "float64"}
    return aliases.get(normalized, normalized)


def _category(value: float) -> str:
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return (
            "negative_infinity"
            if math.copysign(1.0, value) < 0
            else "positive_infinity"
        )
    return "finite"


def float_literal_from_raw_bits(
    dtype: str,
    raw_bits_hex: str,
    *,
    display_value: str | None = None,
    literal_fidelity: str = "exact",
) -> FloatLiteralFact:
    """Build and validate a literal from authoritative target-format bits."""

    normalized = _normalize_dtype(dtype)
    bits = raw_bits_hex.strip().lower().removeprefix("0x")
    # Derive the category by decoding the raw payload once. The schema then
    # independently validates that category against the same bit layout.
    value = literal_runtime_value_unchecked(normalized, bits)
    return FloatLiteralFact(
        normalized,
        _category(value),  # type: ignore[arg-type]
        bits,
        display_value if display_value is not None else repr(value),
        literal_fidelity,  # type: ignore[arg-type]
    )


def _bfloat16_bits(value: float) -> int:
    bits32 = int.from_bytes(struct.pack(">f", value), "big")
    # Round to nearest, ties to even. NaNs retain a non-zero payload even when
    # the host double did not expose the original source payload.
    rounded = bits32 + 0x7FFF + ((bits32 >> 16) & 1)
    result = (rounded >> 16) & 0xFFFF
    if math.isnan(value) and result & 0x7FFF == 0x7F80:
        result |= 1
    return result


def float_literal_from_value(
    value: float,
    dtype: str,
    *,
    source_bits_exact: bool = True,
) -> FloatLiteralFact:
    """Encode one Python float into a target-format semantic literal."""

    if type(value) is not float:
        raise TypeError("floating literal source must be an exact Python float")
    normalized = _normalize_dtype(dtype)
    if normalized == "bfloat16":
        raw = _bfloat16_bits(value).to_bytes(2, "big")
    elif normalized == "float8_e4m3fn":
        raw = _float8_e4m3fn_bits(value).to_bytes(1, "big")
    else:
        try:
            format_code, _width = _FORMATS[normalized]
        except KeyError as error:
            raise ValueError(
                f"unsupported floating literal dtype: {dtype!r}"
            ) from error
        raw = struct.pack(format_code, value)
    fidelity = "exact" if source_bits_exact and not math.isnan(value) else "lossy"
    return FloatLiteralFact(
        normalized,
        _category(value),  # type: ignore[arg-type]
        raw.hex(),
        repr(value),
        fidelity,
    )


def literal_runtime_value_unchecked(dtype: str, raw_bits_hex: str) -> float:
    normalized = _normalize_dtype(dtype)
    raw = bytes.fromhex(raw_bits_hex)
    if normalized == "float8_e4m3fn":
        if len(raw) != 1:
            raise ValueError("float8_e4m3fn literal requires one byte")
        return _float8_e4m3fn_decode(raw[0])
    if normalized == "bfloat16":
        if len(raw) != 2:
            raise ValueError("bfloat16 literal requires two bytes")
        return struct.unpack(">f", raw + b"\x00\x00")[0]
    try:
        format_code, width = _FORMATS[normalized]
    except KeyError as error:
        raise ValueError(f"unsupported floating literal dtype: {dtype!r}") from error
    if len(raw) != width // 8:
        raise ValueError(f"{normalized} literal has the wrong byte width")
    return float(struct.unpack(format_code, raw)[0])


def literal_runtime_value(value: object, *, require_exact: bool = True) -> object:
    """Project a semantic literal, rejecting lossy facts for exact consumers."""

    if isinstance(value, FloatLiteralFact):
        if require_exact and value.literal_fidelity != "exact":
            raise LossyLiteralProjectionError(
                f"{value.dtype} {value.category} literal has no exact source payload"
            )
        return literal_runtime_value_unchecked(value.dtype, value.raw_bits_hex)
    return value


__all__ = [
    "LossyLiteralProjectionError",
    "float_literal_from_raw_bits",
    "float_literal_from_value",
    "literal_runtime_value",
]
