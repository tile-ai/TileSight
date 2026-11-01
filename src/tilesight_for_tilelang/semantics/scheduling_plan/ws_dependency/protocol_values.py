"""Value-only protocol helpers shared with independent queue/data solvers."""
from .contracts import MappedRelation
from .domains import DomainPending
from .series import select


def scalar(protocol, suffix):
    found = [s.value for s in protocol.scalars if s.path[-len(suffix):] == suffix]
    if len(found) != 1 or found[0] is None:
        raise DomainPending('protocol_scalar_unresolved:' + '/'.join(suffix))
    return found[0]


def mapped(source, target, matched, reason, source_event='done', target_event='done'):
    a,b = matched
    return MappedRelation(source.event.event_id, source_event, target.event.event_id,
        target_event, source.loop, target.loop, select(source.coordinates,a),
        select(target.coordinates,b), reason)
