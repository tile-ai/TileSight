"""Read-only identity of semantic handler registrations."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SemanticHandlerRegistration:
    """Read-only identity of one live semantic handler registration."""

    call_identity: str
    implementation_symbol: str

    def __post_init__(self) -> None:
        for name in ("call_identity", "implementation_symbol"):
            value = getattr(self, name)
            if type(value) is not str or not value or value.strip() != value:
                raise ValueError(
                    f"SemanticHandlerRegistration.{name} must be normalized text"
                )
