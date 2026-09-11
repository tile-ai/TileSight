"""Existing full-kernel comparison record shared by reports and tools."""
from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class ModelCuptiComparison:
    """One like-for-like full-kernel timing comparison."""

    kernel_class: str
    test_id: str
    model_s: float
    measured_s: float
    signed_relative_error: float
    absolute_relative_error: float
    within_25_percent: bool
