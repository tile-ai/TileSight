"""Canonical trace-derived CUPTI statistics; no capture behavior."""
from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class CuptiKernelStatistics:
    """CUPTI Activity durations for one exact captured kernel name."""

    kernel_name: str
    instances: int
    mean_s: float
    median_s: float
    p10_s: float
    p90_s: float
    minimum_s: float
    maximum_s: float
    standard_deviation_s: float
    durations_s: tuple[float, ...]
    launch_signature: tuple[tuple[str, str], ...]
