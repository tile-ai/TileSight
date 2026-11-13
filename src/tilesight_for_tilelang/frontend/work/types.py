"""S5 results retain formulas and domains; no downstream scheduling identity."""
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Integral:
    state: str
    value: Any = None
    reason: str | None = None
    stats: dict = field(default_factory=dict)
