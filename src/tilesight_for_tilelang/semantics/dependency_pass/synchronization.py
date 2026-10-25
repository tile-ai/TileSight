"""Explicit ordinary synchronization, independent of WS and workload inference.

Sequence paths describe structural order, not inventory traversal order. The
first slice matches rendezvous instances within the same symbolic loop frame.
It never treats a CTA rendezvous as an asynchronous-operation completion.
"""
from dataclasses import dataclass

from ...progress import fact
from ..call_descriptions import CALL_DESCRIPTIONS
from ..operations import _SYNC_CALLS
from .contracts import DependencyRelation
from .regional import OrderingBasis


def is_synchronization(site):
    description = CALL_DESCRIPTIONS.get(site.name)
    return site.name in _SYNC_CALLS or description is not None and description.category == 'synchronization'


def synchronous_memory_effect(endpoint):
    """Completion guaranteed by ordinary thread memory synchronization.

    Generic tile copy is intentionally not classified from its name: lowering
    may select asynchronous transport. Required data completion is a different
    concept and must not be used as this classifier.
    """
    return endpoint.site.kind in ('load', 'store') or endpoint.site.name == 'tl.tileop.fill'


def _true(predicate):
    value = predicate.value
    return predicate.status == 'constant' and (
        type(value) in (int, bool) or type(value).__name__ == 'IntImm') and int(value) == 1


def _contained(member, domain):
    return (member.frame == domain.frame and member.box is not None and domain.box is not None
            and len(member.box.bounds) == len(domain.box.bounds)
            and not member.box.empty and all(a <= c and d <= b
                for (a, b), (c, d) in zip(domain.box.bounds, member.box.bounds)))


@dataclass(frozen=True)
class SynchronizationFact:
    endpoint: str
    mechanism: str
    participants: object
    frame: tuple
    status: str
    reason: str


class SynchronizationIndex:
    """Pair-specific witnesses; no summary-wide all-participants ordering flag."""

    def __init__(self, structure, endpoints, participation, activations):
        self.endpoints = {e.endpoint_id: e for e in endpoints}
        self.participation = participation
        self.paths, self.frames, self.live = {}, {}, set()
        self.facts, self.records = {}, {}
        by_node = {}
        for endpoint in endpoints:
            by_node.setdefault(endpoint.node.occurrence, []).append(endpoint)

        def visit(node, path=(), frame=(), active=True):
            active = active and node.status != 'inactive' and not node.context.empty
            if node.loop is not None:
                active = active and node.loop.numeric_extent != 0
                frame = (*frame, node.occurrence)
            for endpoint in by_node.get(node.occurrence, ()):
                identity = endpoint.endpoint_id
                self.paths[identity], self.frames[identity] = path, frame
                if active and getattr(activations.get(identity), 'state', None) != 'inactive':
                    self.live.add(identity)
            for position, (_, child) in enumerate(node.children):
                child_path = (*path, (node.occurrence, position)) if node.kind == 'sequence' else path
                visit(child, child_path, frame, active)

        visit(structure.normalized_root)
        for endpoint in endpoints:
            site, node = endpoint.site, endpoint.node
            identity = endpoint.endpoint_id
            if identity not in self.live or not is_synchronization(site):
                continue
            args = tuple(getattr(site.expression, 'args', ()))
            domain = participation(node)
            reason = 'synchronization_mechanism_pending'
            mechanism = 'uninterpreted'
            if site.name == 'tirx.tvm_storage_sync':
                mechanism = 'cta_rendezvous' if len(args) == 1 else 'counted_rendezvous'
                if len(args) == 1 and getattr(args[0], 'value', None) in ('shared', 'shared.dyn'):
                    reason = ('synchronization_activation_pending' if site.guards or
                              not all(_true(p) for p in node.context.predicates) else
                              'synchronization_participants_pending' if domain.box is None or domain.box.empty or
                              endpoint.issuer_status != 'bound' or node.status == 'unknown_context' else '')
            elif site.name in ('tirx.ptx_wait_group', 'tirx.ptx_commit_group'):
                mechanism = 'async_group'
            record = SynchronizationFact(identity, mechanism, domain, self.frames[identity],
                                         'interpreted' if not reason else 'pending', reason)
            self.facts[identity] = record
            self.records[identity] = dict(endpoint=identity, name=site.name, expression=fact(site.expression),
                scope=node.source.node_id, projection=record.status, reason=reason,
                mechanism=mechanism, participants=fact(domain), symbolic_frame=fact(record.frame),
                arrival_point='start', release_point='completion', boundary_gaps=[])

    def before(self, source, target):
        right = dict(self.paths[target])
        for scope, position in self.paths[source]:
            if scope in right and position != right[scope]:
                return position < right[scope]
        return False

    def covers(self, endpoint, sync):
        return (endpoint in self.live and self.frames[endpoint] == sync.frame and
                _contained(self.participation(self.endpoints[endpoint].node), sync.participants))

    def witness(self, source, target):
        a, b = source.event.endpoint, target.event.endpoint
        if not synchronous_memory_effect(self.endpoints[a]):
            return None
        for sync in self.facts.values():
            if (sync.status == 'interpreted' and self.covers(a, sync) and self.covers(b, sync)
                    and _contained(source.participants, sync.participants)
                    and _contained(target.participants, sync.participants)
                    and self.before(a, sync.endpoint) and self.before(sync.endpoint, b)):
                return OrderingBasis('all_participants', 'explicit_cta_rendezvous', sync.endpoint)
        return None

    def relations(self):
        output = []
        for sync in self.facts.values():
            if sync.status != 'interpreted':
                continue
            for identity, endpoint in self.endpoints.items():
                if identity not in self.live or identity == sync.endpoint:
                    continue
                prior, subsequent = self.before(identity, sync.endpoint), self.before(sync.endpoint, identity)
                if not (prior or subsequent):
                    continue
                if not self.covers(identity, sync):
                    if self.frames[identity] != sync.frame:
                        self.records[sync.endpoint]['boundary_gaps'].append(identity)
                    continue
                conditions = (dict(synchronization_endpoint=sync.endpoint,
                    participants=fact(sync.participants), symbolic_frame=fact(sync.frame),
                    operation_predicates=fact(endpoint.node.context.predicates),
                    operation_guards=fact(endpoint.site.guards)),)

                def emit(source, target, source_point, target_point, basis):
                    output.append(DependencyRelation('sync:' + str(len(output)), source, target,
                        source_point, target_point, 'synchronization', 'same_execution',
                        'conservative', basis, conditions=conditions))

                if prior:
                    emit(identity, sync.endpoint, 'issue', 'start', 'cta_sync_arrival_order')
                    if endpoint.site.accesses and synchronous_memory_effect(endpoint):
                        emit(identity, sync.endpoint, 'completion', 'completion', 'cta_sync_memory_release')
                else:
                    emit(sync.endpoint, identity, 'completion', 'issue', 'cta_sync_release_order')
        return tuple(output)
