"""One source-identity bridge from vocabulary products to recursive structure."""
from dataclasses import dataclass

from .recursive import interpret, root_domain
from .regions import _same


@dataclass(frozen=True)
class SourceInput:
    root: object
    events: dict
    products: dict
    reasons: tuple


def loop_execution(node, axes):
    names = {'element_serial': 'serial_element', 'element_parallel': 'parallel_element'}
    if axes and any(not _same(a.variable, node.attribute('loop_var')) for a in axes):
        return 'unclassified'
    values = {names.get(a.execution, a.execution) for a in axes}
    if len(values) == 1:
        value, = values
        # A selected slot is recognized by the existing recursive selector
        # pass, not constructed by this vocabulary bridge.
        if value == 'selected_slot':
            return 'temporal'
        if value in ('temporal', 'serial_element', 'parallel_element', 'thread'):
            return value
    if axes:
        return 'unclassified'
    from tilelang import tvm
    return 'parallel_element' if node.attribute('kind') == tvm.tirx.ForKind.PARALLEL else 'temporal'


def source_input(tree, context, collector):
    events, products, classes, reasons = {}, {}, {}, []
    for event in collector.events:
        events.setdefault(event.source, []).append(event)
        for axis in event.owning_loops:
            classes.setdefault(axis.source, []).append(axis)
        for ordinal, product in enumerate(collector.original_products.get(event.event_id, ())):
            products[id(product)] = (event.event_id, ordinal)

    def leaf(node, domain):
        matches = events.get(node.source, ())
        if len(matches) > 1:
            reasons.append('source_has_multiple_vocabularies:' + node.source.node_id)
            return ()
        return () if not matches else collector.original_products.get(matches[0].event_id, ())

    def classify(node):
        return loop_execution(node, classes.get(node.source, ()))

    root = interpret(tree, leaf, domain=root_domain(context), classify_loop=classify)
    return SourceInput(root, events, products, tuple(dict.fromkeys(reasons)))
