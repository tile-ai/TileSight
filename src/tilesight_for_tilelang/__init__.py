"""Stable public facade for TileSight for TileLang v0.3."""

from .api import (
    SourceTileSightProfile,
    build_report_view_model,
    profile,
    profile_primfunc,
    profile_source_file,
    profile_source_primfunc,
    profile_tilelang_kernel,
    render_report_html,
    render_report_tables,
)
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
    "SourceTileSightProfile",
    "build_report_view_model",
    "profile",
    "profile_primfunc",
    "profile_source_file",
    "profile_source_primfunc",
    "profile_tilelang_kernel",
    "render_report_html",
    "render_report_tables",
]

__version__ = "0.3.0"
