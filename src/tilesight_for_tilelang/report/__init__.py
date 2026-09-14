"""Data-only tables, HTML and CSV; pass profile.payload(), not a live model."""
from .view import build_report_view_model
from .renderers import ReportRenderError, render_report_html, render_report_tables
from .perfetto import build_perfetto_trace, render_report_perfetto
__all__ = ["build_report_view_model", "ReportRenderError", "render_report_html", "render_report_tables",
           "build_perfetto_trace", "render_report_perfetto"]
