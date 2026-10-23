"""Independent dependency-stage API (inventory scaffold; inference pending)."""
from .entry import analyze_dependencies
from .reporting import dependency_report

__all__ = ['analyze_dependencies', 'dependency_report']
