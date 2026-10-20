"""Public planned-IR translation entry; one interpreter and normalizer."""

from typing import Any, Mapping
from .capture import Capture
from .semantics.contracts import Buf, CtaTrips, LoopN, Op, Program, Slice, Tensor
from .semantics.analyze import (_tvm, _tirx, _affine, _Region, _Walker, _tile_cover, _disjoint, _broadcasts, _merge_ring)
from .semantics.program import (_ring_offset, _reads, _writes, _offsets, _by_name, _signature, _reroll, _reroll_impl, _actor_names, _tag, _rename_axis, _structure, _pair_barriers, _offsets_into_windows, _operation_accesses, _incoming_accesses, _mark_carried, _ssa, _apply_splits, prepare_program)


def translate(capture: Capture, bindings: Mapping[str, Any]) -> Program:
    walker = _Walker(capture.planned, capture, bindings)
    initial_context = walker.env.fork()
    walked = walker.walk()
    from .semantics.dependencies.queue_input import interpret_queues
    from .semantics.dependencies.source_input import source_input
    from .semantics.dependencies.ordinary_input import interpret_ordinary
    source = source_input(walker.structure, initial_context, walker._events())
    queues = interpret_queues(walker.structure, initial_context, walker._events(), source=source)
    ordinary = interpret_ordinary(source)
    program = prepare_program(capture, walker, walked)
    program.queue_interpretation = queues
    program.ordinary_interpretation = ordinary
    return program
