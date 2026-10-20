"""One source-identity bridge from vocabulary products to recursive structure."""
from dataclasses import dataclass, field, replace

from .recursive import interpret, root_domain
from .domains import fork
from .regions import _same


@dataclass(frozen=True)
class SourceInvocation:
    """An actual recursive callback, including effects-only/zero-work leaves."""
    event_id: int
    domain: object = field(compare=False)


@dataclass(frozen=True)
class SourceInput:
    root: object
    events: dict
    products: dict
    reasons: tuple
    originals: dict = field(default_factory=dict, compare=False)
    invocations: tuple = ()

    def event_for(self, source, product):
        """Resolve the actual product binding, never the first same-source event."""
        key = self.products.get(id(product))
        if key is None or self.originals.get(key) is not product:
            return None
        matches = [event for event in self.events.get(source, ()) if event.event_id == key[0]]
        return matches[0] if len(matches) == 1 else None


def _source_index(collector):
    events, products, originals = {}, {}, {}
    seen = set()
    for event in collector.events:
        if event.event_id in seen:
            raise RuntimeError("duplicate source event identity")
        seen.add(event.event_id)
        events.setdefault(event.source, []).append(event)
        for ordinal, product in enumerate(collector.original_products.get(event.event_id, ())):
            if id(product) in products:
                raise RuntimeError("source product belongs to multiple events")
            key = (event.event_id, ordinal)
            products[id(product)] = key
            originals[key] = product
    return events, products, originals


def collect_source(tree, context, collector, vocabulary, *, classify_loop=None):
    """Interpret structure once, then populate its actual vocabulary leaves.

    vocabulary(syntax, scratch_domain, ancestors) returns a finalized event ID.
    Loop classification is supplied up front, or uses interpret's defaults.
    This seam does not replace the public Walker until its hooks are migrated.
    """
    root = interpret(tree, lambda node, domain: (), domain=root_domain(context),
                     classify_loop=classify_loop)
    return hydrate_source(root, collector, vocabulary)


def hydrate_source(root, collector, vocabulary):
    """Populate an interpreted tree without repeating any semantic transitions.

    Ancestors are root-to-parent snapshots, without children or products.
    Their domains and the leaf scratch domain are private to the invocation.
    The syntax, axes and selection identities themselves remain unchanged.
    """
    def check_empty(node):
        if node.products:
            raise RuntimeError("source tree already has vocabulary products")
        for _, child in node.children:
            check_empty(child)

    check_empty(root)
    if collector.events or collector.original_products:
        raise RuntimeError("source hydration requires an empty event collector")
    invocations, used = [], set()

    def leaf(node, ancestors):
        captured_domain = fork(node.domain)
        scopes = tuple(replace(parent, domain=fork(parent.domain), children=(), products=())
                       for parent in ancestors)
        first_new = len(collector.events)
        event_id = vocabulary(node.syntax, fork(node.domain), scopes)
        if type(event_id) is not int or not first_new <= event_id < len(collector.events):
            raise RuntimeError("vocabulary must return a newly registered source event ID")
        event = collector.events[event_id]
        if event_id in used or event.event_id != event_id or event.source != node.source:
            raise RuntimeError("vocabulary event identity or source mismatch")
        if event_id not in collector.original_products:
            raise RuntimeError("vocabulary event has not been finalized")
        used.add(event_id)
        invocations.append(SourceInvocation(event_id, captured_domain))
        return collector.original_products[event_id]

    def populate(node, ancestors):
        products = ()
        if node.kind in ("store", "evaluate") and node.measure is not None and not node.domain.empty:
            products = tuple(leaf(node, ancestors))
        children = tuple((role, populate(child, ancestors + (node,)))
                         for role, child in node.children)
        return replace(node, products=products, children=children)

    root = populate(root, ())
    events, products, originals = _source_index(collector)
    return SourceInput(root, events, products, (), originals, tuple(invocations))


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
    events, products, originals = _source_index(collector)
    classes, reasons, invocations = {}, [], []
    for event in collector.events:
        for axis in event.owning_loops:
            classes.setdefault(axis.source, []).append(axis)

    def leaf(node, domain):
        matches = events.get(node.source, ())
        if len(matches) > 1:
            reasons.append('source_has_multiple_vocabularies:' + node.source.node_id)
            return ()
        if not matches:
            return ()
        event_id = matches[0].event_id
        invocations.append(SourceInvocation(event_id, fork(domain)))
        return collector.original_products.get(event_id, ())

    def classify(node):
        return loop_execution(node, classes.get(node.source, ()))

    root = interpret(tree, leaf, domain=root_domain(context), classify_loop=classify)
    return SourceInput(root, events, products, tuple(dict.fromkeys(reasons)), originals, tuple(invocations))
