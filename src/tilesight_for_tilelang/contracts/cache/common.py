"""Pure cache record validation helpers."""
from math import isfinite


def _text(label: str, value: str) -> None:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{label} must be normalized non-empty text")


def _positive_int(label: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")


def _nonnegative_float(label: str, value: float) -> None:
    if type(value) not in {int, float} or not isfinite(float(value)) or value < 0:
        raise ValueError(f"{label} must be finite and non-negative")


def _positive_float(label: str, value: float) -> None:
    _nonnegative_float(label, value)
    if value <= 0:
        raise ValueError(f"{label} must be positive")


def _digest(label: str, value: str) -> None:
    if type(value) is not str or len(value) != 64:
        raise ValueError(f"{label} must be a SHA-256 digest")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{label} must be lowercase hexadecimal") from error
    if value != value.lower():
        raise ValueError(f"{label} must be lowercase hexadecimal")


def _unique(label: str, values: tuple[str, ...], *, nonempty: bool = False) -> None:
    if nonempty and not values:
        raise ValueError(f"{label} must not be empty")
    if any(type(item) is not str or not item for item in values):
        raise ValueError(f"{label} must contain non-empty strings")
    if len(values) != len(set(values)):
        raise ValueError(f"{label} must be unique")

