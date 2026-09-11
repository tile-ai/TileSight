"""The narrow data boundary a future runtime implementation must satisfy."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..contracts.runtime.requests import RuntimeRequest
from ..contracts.runtime.results import RuntimeResult


@runtime_checkable
class Runtime(Protocol):
    def run(self, request: RuntimeRequest) -> RuntimeResult:
        """Return an observation or an explicit reason no observation exists."""
        ...


__all__ = ["Runtime"]
