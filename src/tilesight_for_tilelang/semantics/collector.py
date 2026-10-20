"""Evidence collection alongside the semantic visitor; no protocol inference."""

from dataclasses import fields, is_dataclass, replace

from .contracts import LoopN, Op, Slice, SemanticSnapshot, SourceEvent, SourceProductBinding


def freeze(value):
    """Detach every mutable adapter container, retaining immutable TVM objects."""
    if isinstance(value, (tuple, list)):
        return tuple(freeze(item) for item in value)
    if isinstance(value, dict):
        return tuple((freeze(key), freeze(item)) for key, item in value.items())
    if isinstance(value, (set, frozenset)):
        return frozenset(freeze(item) for item in value)
    if is_dataclass(value):
        return SemanticSnapshot(type(value).__name__, tuple((field.name, freeze(getattr(value, field.name)))
                                                           for field in fields(value)))
    # CtaTrips is a mutable adapter wrapper, unlike its immutable TIR expression.
    if type(value).__name__ == 'CtaTrips':
        return SemanticSnapshot('CtaTrips', (('expr', value.expr),))
    return value


def occurrences(items, path=()):
    for index, item in enumerate(items):
        location = path + (index,)
        yield location, item
        if isinstance(item, LoopN):
            for section in ('prologue', 'body', 'epilogue'):
                yield from occurrences(getattr(item, section), location + (section,))


class EventCollector:
    """Reserve in visitor order; deferred element products finalize the same slot."""

    def __init__(self):
        self.events = []
        self.declarations = []
        self._products = {}
        self.original_products = {}
        self.barrier_storage_ids = {}

    def reserve(self, source, kind, participation, loops, call=None):
        index = len(self.events)
        self.events.append(SourceEvent(index, source, kind, participation, tuple(loops), call))
        return index

    def effects(self, index, records):
        event = self.events[index]
        roots = tuple(len(event.effects) + i for i, record in enumerate(records)
                      if record.occurrence == 'statement_root')
        self.events[index] = replace(event, effects=event.effects + tuple(records),
                                    root_effect_indices=event.root_effect_indices + roots)

    def finish(self, index, products):
        event = self.events[index]
        if index in self._products:
            raise RuntimeError('source event products finalized twice')
        products = tuple(item[1] if isinstance(item, tuple) and len(item) == 2 else item for item in products)
        products = tuple(item for item in products if isinstance(item, Op))
        self._products[index] = products
        # Normalization mutates the live products. The recursive source consumer
        # needs the original vocabulary output, not renamed/windowed products.
        self.original_products[index] = tuple(replace(item,
            src=replace(item.src) if isinstance(item.src, Slice) else item.src,
            dst=replace(item.dst) if isinstance(item.dst, Slice) else item.dst)
            for item in products)
        self.events[index] = replace(event, products=tuple(freeze(item) for item in products))

    def bindings(self, items):
        """No names, suffixes or SourceRef union are used for this identity map."""
        locations = {}
        for path, item in occurrences(items):
            locations.setdefault(id(item), []).append(path)
        return tuple(SourceProductBinding(event_id, index, path)
                     for event_id, products in sorted(self._products.items()) for index, item in enumerate(products)
                     for path in locations.get(id(item), ()))

    def live_product(self, event_id, ordinal):
        """Exact finalized product for normalization; never return a snapshot."""
        if type(event_id) is not int or type(ordinal) is not int:
            raise KeyError((event_id, ordinal))
        products = self._products.get(event_id, ())
        if ordinal < 0 or ordinal >= len(products):
            raise KeyError((event_id, ordinal))
        return products[ordinal]

    def source_products(self, items):
        owners = {}
        for event_id, products in self._products.items():
            for product_index, product in enumerate(products):
                owners.setdefault(id(product), []).append((event_id, product_index))
        return tuple((path, event_id, product_index) for path, item in occurrences(items)
                     for event_id, product_index in owners.get(id(item), ()))
