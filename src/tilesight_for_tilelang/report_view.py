"""Legacy input compatibility over the data-only report package."""
from typing import Any
from .contracts.results.profile import AdapterProfileReport
from .model.validation.profile import require_valid_report, require_valid_report_payload
from .report import view as _view
from .report.view import ReportTable, ReportViewModel, TimelineEntry, TimelineResourceLane

def _validated_payload(value: Any) -> dict[str, Any]:
    from .source_profile import SourceTileSightProfile
    from .source_report_view import validate_source_report_payload

    if isinstance(value, SourceTileSightProfile):
        value = value.payload()
    if isinstance(value, dict) and value.get('schema_version') == 'tilesight-tilelang-source-profile/v1':
        return validate_source_report_payload(value)
    if type(value) is AdapterProfileReport:
        return require_valid_report(value)
    return require_valid_report_payload(value)


def build_report_view_model(value: Any) -> ReportViewModel:
    return _view.build_report_view_model(_validated_payload(value))

def __getattr__(name):
    return getattr(_view, name)

__all__ = _view.__all__
