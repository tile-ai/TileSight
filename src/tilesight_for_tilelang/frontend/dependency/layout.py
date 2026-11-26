"""Pure common Region layout: the single authority for event repetitions."""
from dataclasses import dataclass


def integer(fact):
    if getattr(fact, 'state', None) != 'known':
        return None
    value = fact.value
    return int(value) if type(value) is int or type(value).__name__ == 'IntImm' else None


@dataclass(frozen=True)
class Layout:
    event_regions: dict
    enclosing_axes: dict


def index_layout(placement, regions):
    owners, axes = {}, {}
    def walk(node, enclosing=()):
        kind = node['kind']
        if kind == 'region':
            region = regions[node['region_ref']]
            if node.get('items'):
                raise ValueError('common region placement must be a leaf: ' + region.region_id)
            axis = region.axis if region.kind == 'pipeline' else None
            if axis is not None and integer(axis['extent']) == 0:
                return
            if region.kind not in ('pipeline', 'segment'):
                return
            retained = enclosing + ((axis,) if axis else ())
            for eid in region.events:
                if eid in owners:
                    raise ValueError('event belongs to multiple regions: ' + eid)
                owners[eid], axes[eid] = region.region_id, retained
            return
        if kind == 'deferred_ws' or kind == 'branch' and len(node.get('items', ())) > 1:
            return
        if kind == 'serial_loop':
            axis = node.get('axis')
            if axis and integer(axis['extent']) == 0:
                return
            enclosing += (axis,) if axis else ()
        for child in node.get('items', ()):
            walk(child, enclosing)
    walk(placement)
    return Layout(owners, axes)
