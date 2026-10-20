"""Consume interpreted structure into neutral operations, without reinterpreting TIR.

This migration consumer is internal. It returns partial facts and explicit
unconsumed obligations; it does not select a public parser or claim latency.
"""
from dataclasses import dataclass

from .contracts import LoopN, LoopOccurrence
from .dependencies.domains import domain_gaps
from .dependencies.participation import ELEMENT_KINDS
from .dependencies.regions import _same
from .source_loops import source_loop


@dataclass(frozen=True)
class StructuralEventConsumption:
    event_id: int
    basis: str


@dataclass(frozen=True)
class RecursiveProgramInput:
    walked: tuple
    product_keys: tuple
    events: tuple
    loop_occurrences: tuple
    grid: tuple
    grid_tags: tuple
    thread_axis: object
    gaps: tuple

    def prepare(self, capture, adapter):
        """One normalization handoff; never substitute a narrowed leaf launch."""
        if self.gaps:
            raise ValueError("recursive input still has unconsumed obligations")
        from .program import prepare_program
        vocabulary = adapter.vocabulary
        vocabulary.grid = list(self.grid)
        vocabulary.grid_tags = dict(self.grid_tags)
        vocabulary.thread_var = self.thread_axis.variable
        vocabulary.thread_extent = self.thread_axis.extent
        vocabulary.loop_occurrences = list(self.loop_occurrences)
        return prepare_program(capture, vocabulary, list(self.walked))


def lower_ordinary(source, ordinary, adapter):
    """Select live products by exact invocation identity in original tree order.

    Element counting is consumed only using aggregation records. Temporal
    iteration remains a loop. Unhandled choices/effects are retained as gaps,
    not flattened into an apparently complete sequence.
    """
    collector = adapter.vocabulary._events()
    gaps = list(source.reasons) + list(ordinary.gaps)
    events = {e.event_id: e for group in source.events.values() for e in group}
    if len(events) != sum(map(len, source.events.values())):
        gaps.append("recursive_duplicate_event_identity")
    if set(events) != {event.event_id for event in collector.events}:
        gaps.append("recursive_collector_event_inventory_mismatch")
    for event_id, event in events.items():
        if event_id >= len(collector.events) or collector.events[event_id] is not event:
            gaps.append("recursive_collector_event_identity_mismatch")
        expected = {(event_id, i) for i in range(len(event.products))}
        if {key for key in source.originals if key[0] == event_id} != expected:
            gaps.append("recursive_event_product_inventory_mismatch")
    aggregates = {p.key: p for p in ordinary.products}
    if len(aggregates) != len(ordinary.products):
        gaps.append("recursive_duplicate_aggregate_identity")
    consumed, seen_events, ledger, loops, live_ids = [], set(), [], [], set()
    wrappers = {"block_realize", "block", "attribute", "sequence", "identity"}

    def same_axes(left, right):
        return len(left) == len(right) and all(
            a.source == b.source and _same(a.variable, b.variable)
            and (a.start, a.extent, a.execution) == (b.start, b.extent, b.execution)
            for a, b in zip(left, right))

    def visit(node, element_axes=()):
        gaps.extend(node.gaps + domain_gaps(node.domain))
        if node.interpretation_status != "interpreted":
            gaps.append("recursive_node_not_interpreted:" + node.source.node_id)
        for event_id in node.event_ids:
            event = events.get(event_id)
            if event is None or event.source != node.source or event_id in seen_events:
                gaps.append("recursive_event_binding_not_exact")
                continue
            seen_events.add(event_id)
            if event.effects:
                gaps.append("recursive_effect_not_consumed:" + str(event_id))
            elif not event.products:
                if node.kind in wrappers | {"loop"}:
                    ledger.append(StructuralEventConsumption(event_id, "interpreted_no_work_structure"))
                else:
                    gaps.append("recursive_zero_product_semantics_not_consumed:" + str(event_id))

        if node.kind not in wrappers | {"loop", "store", "evaluate"}:
            gaps.append("recursive_structure_not_consumed:" + node.kind)
        axis = node.introduced_axis if node.kind == "loop" else None
        counted = element_axes + (axis,) if axis is not None and axis.execution in ELEMENT_KINDS else element_axes
        items = []
        for original in node.products:
            key = source.products.get(id(original))
            record = aggregates.get(key)
            if (key is None or source.originals.get(key) is not original
                    or key[0] not in node.event_ids or record is None
                    or record.original is not original or record.source != node.source):
                gaps.append("recursive_product_binding_not_exact")
                continue
            if key in consumed:
                gaps.append("recursive_product_consumed_twice")
                continue
            if not same_axes(counted, record.consumed_axes):
                gaps.append("recursive_element_counting_not_exact")
                continue
            try:
                live = collector.live_product(*key)
            except KeyError:
                gaps.append("recursive_live_product_missing")
                continue
            snapshots = collector.original_products.get(key[0], ())
            if key[1] >= len(snapshots) or snapshots[key[1]] is not original:
                gaps.append("recursive_collector_identity_mismatch")
                continue
            if id(live) in live_ids:
                gaps.append("recursive_live_product_consumed_twice")
                continue
            if live.actor is not None:
                gaps.append("recursive_role_not_consumed")
                continue
            consumed.append(key)
            live_ids.add(id(live))
            items.append((None, live))
        for _, child in node.children:
            items.extend(visit(child, counted))
        if axis is not None and axis.execution not in ELEMENT_KINDS:
            if axis.execution != "temporal" or node.selection is not None or node.syntax is None:
                gaps.append("recursive_loop_execution_not_consumed")
            else:
                original_loop = source_loop(node.syntax, axis.start, axis.extent)
                if original_loop.pipeline_schedule is not None:
                    gaps.append("recursive_pipeline_not_consumed")
                loop = LoopN(adapter.axis_names[axis.variable], axis.extent, None,
                             body=[item for _, item in items], sources=(node.source,))
                loop._start = axis.start
                loops.append(LoopOccurrence(original_loop, loop))
                return [(None, loop)]
        return items

    walked = tuple(visit(source.root))
    if set(consumed) != set(source.originals):
        gaps.append("recursive_product_inventory_not_consumed")
    if seen_events != set(events):
        gaps.append("recursive_event_inventory_not_consumed")
    axes = adapter.launch_axes
    thread = axes.get("threadIdx.x")
    if thread is None:
        gaps.append("recursive_launch_thread_missing")
    grid = tuple((a.variable, adapter.axis_names[a.variable], a.extent)
                 for tag, a in sorted(axes.items()) if tag.startswith("blockIdx."))
    tags = tuple((a.variable, tag) for tag, a in axes.items() if tag.startswith("blockIdx."))
    if not grid:
        gaps.append("recursive_launch_grid_missing")
    return RecursiveProgramInput(walked, tuple(consumed), tuple(ledger), tuple(loops),
                                 grid, tags, thread, tuple(dict.fromkeys(gaps)))
