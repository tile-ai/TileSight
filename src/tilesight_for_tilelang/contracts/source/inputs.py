"""Concrete entry values, bounded quantities and their serializable failures."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Literal


class SourceValueError(ValueError):
    """Stable public failure with machine-readable missing-input provenance."""

    def __init__(self, code: str, message: str, **details: Any):
        super().__init__(message)
        self.code = code
        self.boundary = "source.workload_values"
        self.details = details

    def payload(self) -> dict[str, Any]:
        return dict(
            code=self.code,
            boundary=self.boundary,
            exception_type=type(self).__name__,
            message=str(self),
            details=self.details,
        )


@dataclass(frozen=True)
class QuantityValue:
    """Interval plus provenance; missing endpoints are genuinely unknown."""

    lower: int | float | None = None
    upper: int | float | None = None
    facts: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    reason: str | None = None

    @property
    def exact(self) -> int | float | None:
        return (
            self.lower if self.lower is not None and self.lower == self.upper else None
        )

    @classmethod
    def constant(cls, value: int | float | bool, *facts: str) -> QuantityValue:
        return cls(
            int(value) if type(value) is bool else value,
            int(value) if type(value) is bool else value,
            tuple(facts),
        )


@dataclass(frozen=True)
class ConcreteTensorValue:
    shape: tuple[int, ...]
    values: tuple[int | float | bool, ...]
    uniform: bool = False

    def lookup(
        self, indices: tuple[QuantityValue, ...], input_id: str
    ) -> QuantityValue:
        if len(indices) != len(self.shape):
            return QuantityValue(inputs=(input_id,), reason="input_index_rank_mismatch")
        if any(
            v.exact is not None and (type(v.exact) is not int or not 0 <= v.exact < n)
            for v, n in zip(indices, self.shape)
        ):
            return QuantityValue(inputs=(input_id,), reason="input_index_out_of_bounds")
        if not self.values:
            return QuantityValue(inputs=(input_id,), reason="empty_input_read")
        if self.uniform:
            return QuantityValue(self.values[0], self.values[0], inputs=(input_id,))
        if all(type(v.exact) is int for v in indices):
            position = 0
            for value, size in zip(indices, self.shape):
                position = position * size + value.exact
            result = self.values[position]
            return QuantityValue(result, result, inputs=(input_id,))
        # This is a range over the supplied entry contents, not a guessed value.
        return QuantityValue(min(self.values), max(self.values), inputs=(input_id,))

