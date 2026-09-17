"""Data-only tables, HTML and CSV; pass profile.payload(), not a live model."""
from .view import build_report_view_model
from .renderers import ReportRenderError, render_report_html, render_report_tables
from .perfetto import build_perfetto_trace, render_report_perfetto
from .bundle import render_report_bundle
from .analysis import build_analysis
__all__ = ["build_report_view_model", "ReportRenderError", "render_report_html", "render_report_tables",
           "build_perfetto_trace", "render_report_perfetto", "render_report_bundle", "build_analysis"]
