"""Deferred no-increment arrivals; commit boundaries never block issue."""
from .domains import occurrences, DomainPending
from .data_domains import data_occurrences
from .series import Series, equal_values, successors
from .protocol_values import mapped


def _following(source, target, order):
    if source.loop == target.loop and source.loop is not None:
        if order[source.event.event_id] < order[target.event.event_id]:
            same = equal_values(source.coordinates, target.coordinates)
            if same:
                yield same
        yield from successors(source.coordinates, target.coordinates)
    elif order[source.event.event_id] < order[target.event.event_id]:
        # A finite prefix/suffix is referenced, never repeated as work.
        yield (Series(0, 1, source.coordinates.count),
               Series(0, 0, source.coordinates.count))


def solve(events, rounds):
    arrivals = [e for e in events if e.disposition == 'active' and
                e.operation.site.name.split('.')[-1] == 'ptx_cp_async_barrier_noinc']
    order = {e.event_id:i for i,e in enumerate(events)}
    relations, findings, assumptions = [], [], []
    for target in arrivals:
        try:
            targets = occurrences(target, rounds)
            for source in events:
                if source.disposition != 'active':
                    continue
                a,b = source.participants,target.participants
                if a.frame != b.frame or not all(max(x,u)<min(y,v)
                        for (x,y),(u,v) in zip(a.box.bounds,b.box.bounds)):
                    continue
                name = source.operation.site.name.split('.')[-1]
                async_source = name in ('ptx_cp_async', 'cp_async', 'ptx_cp_async_barrier_noinc')
                shared_write = name != 'tma_copy' and any(
                    'write' in access.mode and access.buffer.scope().startswith('shared')
                    for access in source.operation.site.accesses)
                if not async_source and not shared_write:
                    continue
                for s in data_occurrences(source, rounds, assumptions):
                    for t in targets:
                        for pair in _following(s,t,order):
                            relations.append(mapped(s,t,pair,'cp_async_deferred_arrival_completion'))
                if shared_write and not async_source:
                    assumptions.append((source.event_id,target.event_id,
                        'prior_shared_write_completion_coverage; not_async_reclassification'))
        except DomainPending as exc:
            findings.append((target.event_id,str(exc)))
    return tuple(dict.fromkeys(relations)),tuple(findings),tuple(dict.fromkeys(assumptions))
