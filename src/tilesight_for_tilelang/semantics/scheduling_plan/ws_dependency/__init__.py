"""WS event dependencies from the prepared P1 contract."""
from .analysis import analyze_ws_scope
from .reporting import ws_dependency_report

__all__ = ['analyze_ws_scope', 'ws_dependency_report']
