"""Explicit adapters of solved WS products; no source-semantic inference."""
from .finite import build_finite_mapping
from .reporting import mapping_report
from .stage import WSProjectionStage, project_ws_pipeline

__all__=['build_finite_mapping','mapping_report','WSProjectionStage','project_ws_pipeline']
