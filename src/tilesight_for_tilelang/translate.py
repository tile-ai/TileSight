"""Public planned-IR translation entry; one interpreter and normalizer."""

from typing import Any, Mapping
from .capture import Capture
from .semantics.contracts import Buf, CtaTrips, LoopN, Op, Program, Slice, Tensor
from .semantics.analyze import (_tvm, _tirx, _affine, _Region, _Walker, _tile_cover, _disjoint, _broadcasts, _merge_ring)
from .semantics.program import (_ring_offset, _reads, _writes, _offsets, _by_name, _signature, _reroll, _reroll_impl, _actor_names, _tag, _rename_axis, _structure, _pair_barriers, _offsets_into_windows, _operation_accesses, _incoming_accesses, _mark_carried, _ssa, _apply_splits, prepare_program)


def translate(capture: Capture, bindings: Mapping[str, Any], *, progress=None) -> Program:
    if progress is not None:
        progress.enter("source_initialization")
    walker = _Walker(capture.planned, capture, bindings, progress=progress)
    initial_context = walker.env.fork()
    if progress is not None:
        progress.enter("source_collection")
    try:
        walked = walker.walk()
    finally:
        if progress is not None:
            progress.collect(walker)
    from .semantics.dependencies.queue_input import interpret_queues
    from .semantics.dependencies.source_input import source_input
    from .semantics.dependencies.ordinary_input import interpret_ordinary
    if progress is not None:
        progress.enter("source_interpretation")
    source = source_input(walker.structure, initial_context, walker._events())
    if progress is not None:
        progress.interpretation("source", source)
        progress.enter("queue_interpretation")
    queues = interpret_queues(walker.structure, initial_context, walker._events(), source=source)
    if progress is not None:
        progress.interpretation("queues", queues)
        progress.enter("ordinary_interpretation")
    ordinary = interpret_ordinary(source)
    if progress is not None:
        progress.interpretation("ordinary", ordinary)
        progress.enter("neutral_normalization")
    program = prepare_program(capture, walker, walked)
    program.queue_interpretation = queues
    program.ordinary_interpretation = ordinary
    return program
