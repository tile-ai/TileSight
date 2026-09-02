"""Stable public facade for TileSight for TileLang v0.3."""

from .api import profile, profile_primfunc, profile_tilelang_kernel
from .models import Diagnostic, KernelEntry
from .public_contracts import (
    AdapterProfileReport,
    NumericRequestResult,
    RequestMemoryAnalysis,
)

__all__ = [
    "AdapterProfileReport",
    "Diagnostic",
    "KernelEntry",
    "NumericRequestResult",
    "RequestMemoryAnalysis",
    "profile",
    "profile_primfunc",
    "profile_tilelang_kernel",
]

__version__ = "0.3.0"
