"""Typed progress boundary for independently durable numeric requests.

The profile report remains the public result.  This observer exists so a
long-running multi-request analysis can durably publish a request only after
that request has crossed the same public validation boundary as the report.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .public_contracts import NumericRequestResult


def _digest(label: str, value: str) -> None:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be SHA-256")


@dataclass(frozen=True)
class NumericRequestPlanItem:
    """Stable identity of one request before its numeric solver starts."""

    request_id: str
    request_scope: str
    request_digest: str

    def __post_init__(self) -> None:
        if type(self.request_id) is not str or not self.request_id:
            raise ValueError("numeric request plan ID must be non-empty")
        if self.request_scope not in {"periodic_dag", "full_native"}:
            raise ValueError("numeric request plan scope is unsupported")
        _digest("numeric request plan digest", self.request_digest)


class NumericProgressObserver(Protocol):
    """Observer called at the plan boundary and after each validated request."""

    def begin(self, requests: tuple[NumericRequestPlanItem, ...]) -> None: ...

    def complete(
        self,
        request: NumericRequestPlanItem,
        result: NumericRequestResult,
    ) -> None: ...


__all__ = ["NumericProgressObserver", "NumericRequestPlanItem"]
