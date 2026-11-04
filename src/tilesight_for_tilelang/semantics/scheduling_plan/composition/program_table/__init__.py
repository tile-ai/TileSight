"""Closed P3 output, independent of the backend implementation."""
from .contracts import ProgramTable, ProgramDraftTable, AnalyzableProgramTable
from .structure import finalize_structure
from .normalize import normalize_program, NormalizationResult

__all__ = ['ProgramTable', 'ProgramDraftTable', 'AnalyzableProgramTable',
           'NormalizationResult', 'normalize_program', 'finalize_structure']
