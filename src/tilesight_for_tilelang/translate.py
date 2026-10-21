"""Public planned-IR translation entry; one interpreter and normalizer."""

from typing import Any, Mapping, Optional
from .capture import Capture
from .semantics.contracts import Program
from .semantics.analyze import _Walker


def translate(capture: Capture, bindings: Mapping[str, Any], *, progress=None) -> Optional[Program]:
    if progress is not None:
        progress.enter("source_initialization")
    walker = _Walker(capture.planned, capture, bindings, progress=progress)
    initial_context = walker.env.fork()
    from .semantics.vocabulary_adapter import VocabularyAdapter
    from .semantics.recursive_program import lower_program
    from .semantics.dependencies.source_input import collect_source
    from .semantics.dependencies.ordinary_input import aggregate_element_work, interpret_ordinary
    from .semantics.dependencies.queue_input import interpret_queues
    adapter = VocabularyAdapter(walker)
    if progress is not None:
        progress.enter("source_collection")
    try:
        source = collect_source(walker.structure, initial_context, walker._events(),
            adapter.leaf, classify_loop=adapter.classify_loop, scope=adapter.scope,
            binding=adapter.binding,
            checkpoint=None if progress is None else progress.source_occurrence)
    finally:
        if progress is not None:
            progress.collect(walker)
    if progress is not None:
        progress.enter("source_interpretation")
    if progress is not None:
        progress.interpretation("source", source)
        progress.enter("queue_interpretation")
    queues = interpret_queues(source)
    if progress is not None:
        progress.interpretation("queues", queues)
        progress.enter("ordinary_interpretation")
    ordinary = interpret_ordinary(source)
    if progress is not None:
        progress.interpretation("ordinary", ordinary)
        progress.enter("neutral_normalization")
    lowered = lower_program(source, aggregate_element_work(source), adapter)
    if progress is not None:
        progress.projection(lowered)
    program = lowered.prepare(capture, adapter)
    if program is None:
        return None
    program.queue_interpretation = queues
    program.ordinary_interpretation = ordinary
    return program
