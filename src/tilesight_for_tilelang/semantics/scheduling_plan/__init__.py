"""Consumer-aligned structural planning, independent of timing and inference."""
from .execution_structure import normalize_execution_structure
from .reporting import execution_structure_report

__all__ = ['normalize_execution_structure', 'execution_structure_report']
