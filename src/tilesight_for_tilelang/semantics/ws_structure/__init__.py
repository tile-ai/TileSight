"""Canonical WS structure facts, independent of workload and scheduling."""
from .recognition import annotate_ws
from .reporting import ws_report

__all__ = ['annotate_ws', 'ws_report']
