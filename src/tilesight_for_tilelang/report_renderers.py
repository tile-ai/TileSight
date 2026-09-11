"""Legacy object/strict-artifact inputs, delegating all rendering to report."""
from pathlib import Path
from typing import Any
from .report import renderers as _renderers
from .report.renderers import ReportRenderError

def render_report_tables(value: Any, directory: str | Path, *, overwrite: bool = False) -> Path:
    from .report_view import _validated_payload
    return _renderers.render_report_tables(_validated_payload(value), directory, overwrite=overwrite)

def render_report_html(value: Any, path: str | Path, *, overwrite: bool = False) -> Path:
    from .report_view import _validated_payload
    return _renderers.render_report_html(_validated_payload(value), path, overwrite=overwrite)

def __getattr__(name):
    return getattr(_renderers, name)

__all__ = _renderers.__all__
