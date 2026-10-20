"""Bind actual vocabulary products to the recursive queue interpretation.

This is a transitional source bridge, not a second tile vocabulary. Work still
comes from the existing vocabulary. No data-transfer completeness is claimed.
"""
from ..contracts import QueueInterpretation
from .recursive import interpret, root_domain
from .participants import summarize_participants
from .sync_facts import collect_sync_facts
from .queue_streams import rank_queue_streams
from .queue_completion import resolve_queue_completions
from .queue_owners import join_queue_owners


def interpret_queues(tree, context, collector):
    events, products, classes, reasons = {}, {}, {}, []
    for event in collector.events:
        events.setdefault(event.source, []).append(event)
        for axis in event.owning_loops:
            classes[axis.source] = axis.execution
        for ordinal, product in enumerate(collector.original_products.get(event.event_id, ())):
            products[id(product)] = (event.event_id, ordinal)

    def leaf(node, domain):
        matches = events.get(node.source, ())
        if len(matches) > 1:
            reasons.append('queue_source_has_multiple_vocabularies:' + node.source.node_id)
            return ()
        return () if not matches else collector.original_products.get(matches[0].event_id, ())

    def classify(node):
        value = classes.get(node.source)
        if value in ('temporal', 'serial_element', 'parallel_element', 'thread'):
            return value
        from tilelang import tvm
        return 'parallel_element' if node.attribute('kind') == tvm.tirx.ForKind.PARALLEL else 'temporal'

    root = interpret(tree, leaf, domain=root_domain(context), classify_loop=classify)
    participants = summarize_participants(root)
    inventory = collect_sync_facts(participants)
    requirements = join_queue_owners(resolve_queue_completions(rank_queue_streams(inventory, participants)))
    bindings = tuple((owner.owner_id, *products[id(owner.product)]) for owner in participants.owners)
    return QueueInterpretation(requirements, bindings, tuple(dict.fromkeys(reasons)))
