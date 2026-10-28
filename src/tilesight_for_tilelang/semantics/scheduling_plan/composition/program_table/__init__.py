"""Closed P3 output, independent of the backend implementation."""
from .contracts import ProgramTable
from .structure import finalize_structure

__all__ = ['ProgramTable', 'finalize_structure']
