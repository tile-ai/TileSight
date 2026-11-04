"""Compatibility orchestration over the production post-P3 binding passes."""
from dataclasses import dataclass

from .contracts import AnalyzableProgramTable, ProgramTable


@dataclass(frozen=True)
class NormalizationResult:
    draft: ProgramTable
    table: AnalyzableProgramTable | None
    requirements: tuple = ()
    assumptions: tuple = ()


def normalize_program(table):
    """Normalize the operation graph, bind tile work, then close the table."""
    if not isinstance(table, ProgramTable):
        raise TypeError('program normalization requires ProgramDraftTable')
    from ..operation_graph import normalize_operation_graph
    prepared, _ = normalize_operation_graph(table)
    from ..tile_work_binding import bind_tile_work
    binding = bind_tile_work(prepared)
    from ..tile_work_binding.closure import close_program
    result = close_program(prepared, binding)
    if isinstance(result, AnalyzableProgramTable):
        return NormalizationResult(prepared, result, (), binding.assumptions)
    return NormalizationResult(result, None, result.requirements, result.assumptions)
