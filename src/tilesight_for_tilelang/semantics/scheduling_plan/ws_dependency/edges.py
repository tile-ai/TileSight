"""Deduplicate finite edge identities without graph traversal or domain widening."""
from .contracts import Validity, GuardedEdge, BoundaryEdge
from ..pipeline_state import EventEdge


class EdgeTable:
    def __init__(self, endpoints):
        self.endpoints = {e.endpoint_id: e for e in endpoints}
        self.edges, self.boundaries = {}, {}

    def add(self, source, target, *, kind, source_event='done', target_event='start',
            distance=0, evidence='', interpretation='precise', decision=None):
        if source_event not in ('start', 'done') or target_event != 'start' or distance < 0:
            raise ValueError('invalid WS event relation')
        if source == target and distance == 0:
            raise ValueError('WS same-instance zero-distance self dependency')
        a, b = self.endpoints[source], self.endpoints[target]
        if source_event == 'start' and issue_blocks(a):
            source_event = 'done'
        if len(a.loop_refs) > 1 or len(b.loop_refs) > 1:
            raise ValueError('unresolved nested endpoint cannot receive an event edge')
        left = a.loop_refs[0] if a.loop_refs else None
        right = b.loop_refs[0] if b.loop_refs else None
        if decision is not None:
            if decision.disposition != 'emit':
                raise ValueError('non-emitting WS decision')
            interpretation = decision.interpretation
        reasons = (kind, interpretation, evidence)
        boundary = left != right
        if boundary and distance:
            raise ValueError('role-loop alignment requires protocol round mapping')
        domain = Validity(left, right,
            ('last_active' if left else 'once') if boundary else ('each' if left else 'once'),
            ('first_active' if right else 'once') if boundary else ('each' if right else 'once'),
            source, target)
        key = (source, source_event, target, target_event, distance)
        target_table = self.boundaries if boundary else self.edges
        domains, why, decisions = target_table.setdefault(key, (set(), set(), set()))
        domains.add(domain)
        why.add(reasons)
        if decision is not None:
            decisions.add(decision)

    def snapshot(self):
        ordinary = tuple(GuardedEdge(EventEdge(*key, tuple(sorted(why)),
            tuple(sorted(decisions, key=repr))), tuple(sorted(domains, key=repr)))
            for key, (domains, why, decisions) in self.edges.items())
        finite = tuple(BoundaryEdge(*key[:4], tuple(sorted(domains, key=repr)),
            tuple(sorted(why))) for key, (domains, why, _) in self.boundaries.items())
        return ordinary, finite


def blocking(name):
    return name.split('.')[-1] in ('mbarrier_wait_parity','ptx_wait_barrier',
        'wait_wgmma','tvm_storage_sync','set_max_nreg')


def issue_blocks(event):
    return blocking(event.operation.site.name) or getattr(event, 'source', event).issue_completion
