"""Public v0.3 API over the audited Semantic Fact IR lowering path."""

from .report_renderers import render_report_html, render_report_tables
from .report_view import build_report_view_model
from .vnext_api import (
    analyze_semantic_primfunc_vnext,
    profile,
    profile_primfunc,
    profile_tilelang_kernel,
)

__all__ = [
    "analyze_semantic_primfunc_vnext",
    "build_report_view_model",
    "profile",
    "profile_primfunc",
    "profile_tilelang_kernel",
    "render_report_html",
    "render_report_tables",
]
