"""One source-identity bridge from vocabulary products to recursive structure."""
from dataclasses import dataclass, field, replace
from contextlib import contextmanager

from .recursive import interpret, root_domain
from .domains import fork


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


def collect_source(tree, context, collector, vocabulary, *, classify_loop=None, scope=None,
                   binding=None, checkpoint=None):
    """Extract vocabulary inside the one recursive semantic visit.

    vocabulary(node_snapshot, scratch_domain, ancestors) returns a finalized event ID.
    Loop classification is supplied up front, or uses interpret's defaults.
    checkpoint(node, occurrence, state) records only actual entry/completion;
    syntax inventory is retained separately, without pre-interpreting successors.
    """
    publication = _SourcePublication(collector, vocabulary, scope, binding)
    root = interpret(tree, domain=root_domain(context), classify_loop=classify_loop,
                     lifecycle=publication.invocation, checkpoint=checkpoint)
    events, products, originals = _source_index(collector)
    return SourceInput(root, events, products, (), originals, tuple(publication.invocations))


@dataclass(frozen=True)
class InvocationPublication:
    products: tuple = ()
    event_ids: tuple = ()


class _SourcePublication:
    """Registration only: never visits children or derives successor contexts."""

    def __init__(self, collector, vocabulary, scope, binding):
        if collector.events or collector.original_products:
            raise RuntimeError("source collection requires an empty event collector")
        self.collector, self.vocabulary = collector, vocabulary
        self.scope, self.binding = scope, binding
        self.invocations, self.used = [], set()

    @staticmethod
    def snapshots(ancestors):
        return tuple(replace(parent, domain=fork(parent.domain), children=(), products=())
                     for parent in ancestors)

    def bind_event(self, event_id, node, domain, first_new, *, effects_only=False):
        collector = self.collector
        if type(event_id) is not int or not first_new <= event_id < len(collector.events):
            raise RuntimeError("vocabulary must return a newly registered source event ID")
        event = collector.events[event_id]
        if event_id in self.used or event.event_id != event_id or event.source != node.source:
            raise RuntimeError("vocabulary event identity or source mismatch")
        if event_id not in collector.original_products:
            raise RuntimeError("vocabulary event has not been finalized")
        if effects_only and collector.original_products[event_id]:
            raise RuntimeError("scope hook must not produce operation work")
        self.used.add(event_id)
        self.invocations.append(SourceInvocation(event_id, fork(domain)))
        return collector.original_products[event_id]

    def leaf(self, node, ancestors, callback):
        collector = self.collector
        captured_domain = fork(node.domain)
        first_new = len(collector.events)
        event_id = callback(self.snapshots((node,))[0], fork(node.domain), self.snapshots(ancestors))
        if node.kind == "binding" and self.binding is not None:
            if len(collector.events) != first_new + 1 or collector.events[first_new].kind != "binding":
                raise RuntimeError("binding callback must own exactly one binding event")
        products = self.bind_event(event_id, node, captured_domain, first_new)
        return InvocationPublication(tuple(products), (event_id,))

    @contextmanager
    def invocation(self, node, ancestors):
        collector = self.collector
        if node.interpretation_status != "interpreted":
            yield InvocationPublication()
            return
        owns_event = (node.kind in ("store", "evaluate") or
                      node.kind == "binding" and self.binding is not None)
        if owns_event:
            if node.measure is None or node.domain.empty:
                raise RuntimeError("interpreted source leaf has inconsistent execution metadata")
            yield self.leaf(node, ancestors, self.binding if node.kind == "binding" else self.vocabulary)
            return
        if self.scope is None or node.kind == "identity" or node.syntax is None:
            yield InvocationPublication()
            return
        first_new, before_exit, completed = len(collector.events), None, False
        try:
            with self.scope(self.snapshots((node,))[0], fork(node.domain), self.snapshots(ancestors)):
                try:
                    for event_id in range(first_new, len(collector.events)):
                        self.bind_event(event_id, node, node.domain, first_new, effects_only=True)
                    scope_events = tuple(range(first_new, len(collector.events)))
                    yield InvocationPublication(event_ids=scope_events)
                    completed = True
                finally:
                    before_exit = len(collector.events)
        finally:
            if before_exit is not None and len(collector.events) != before_exit:
                raise RuntimeError("scope exit must not create source events")
        if not completed:
            raise RuntimeError("scope hook suppressed a population failure")
