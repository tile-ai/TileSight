"""Explicit adapters of solved WS products; no source-semantic inference."""
from .finite import build_finite_mapping
from .reporting import mapping_report

__all__=['build_finite_mapping','mapping_report']
