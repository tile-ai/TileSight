"""Relative-round closure of S6 regional state, not a graph traversal.

Each residual is solved against symbolic distance families. Absence of a writer
is an external-memory fact, not an exhausted distance search. Actor ordering is
supplied by the caller; this solver never derives it from address overlap.
"""
from .solve import require
from .distances import minimum_possible


def close_memory(facts, region, memory, edges, extent, *, piece_budget=4096):
    geometry = facts.regions
    terminal, domains, decisions = [], {}, []
    budget = piece_budget

    def terminal_piece(kind, piece, status, reason=''):
        terminal.append(dict(kind=kind, access=piece, status=status, reason=reason))

    def emit(source, target, kind, distance, assumptions=()):
        ordering = memory.ordering(source, target, distance)
        if ordering.disposition == 'absent':
            return None
        if ordering.disposition != 'emit':
            require(region, 'cross_actor_order_unresolved', target.event_ref,
                    source_access=source.access_id, target_access=target.access_id,
                    source_event=source.event_ref, target_event=target.event_ref,
                    relation=kind, distance=distance, missing_evidence='actor_or_protocol_order')
            return False
        assumptions = tuple(sorted(set((*assumptions, *ordering.assumptions))))
        edges.add(source.event_ref, target.event_ref, kind, distance=distance, assumptions=assumptions)
        domains[(source.access_id, target.access_id, kind, distance, assumptions)] = dict(source=source.event_ref, target=target.event_ref, kind=kind,
            distance=distance, source_iteration_range=(0, extent-distance),
            source_access=source.access_id, target_access=target.access_id, assumptions=assumptions)
        return True

    def resolve(anchor, others, kind, future=False):
        nonlocal budget
        pending = [anchor]
        while pending:
            piece = pending.pop()
            if budget <= 0:
                require(region, 'recurrence_piece_budget', piece.event_ref)
                for rest in (piece, *pending):
                    terminal_piece(kind, rest, 'unresolved', 'recurrence_piece_budget')
                return
            budget -= 1
            candidates, uncertain_results = [], []
            for other in others:
                source, target = (piece, other) if future else (other, piece)
                result = geometry.candidates(source, target, region.events, region.axis, extent)
                def disjoint(distance):
                    shifted = geometry.shifted(other, region.events, region.axis, distance if future else -distance)
                    return (geometry.intersect(piece, shifted, region.events).status == 'empty'
                            or facts.compare(source, target, region.events, axis=region.axis, distance=distance)[0] == 'disjoint')
                selected = minimum_possible(result, extent, disjoint, budget=piece_budget)
                decisions.append(dict(source_access=source.access_id, target_access=target.access_id,
                    relation=kind, selection=selected, family=result.family, reasons=result.reasons))
                if selected.status == 'budget_exhausted':
                    require(region, 'memory_distance_proof_budget', target.event_ref,
                            source_access=source.access_id, target_access=target.access_id, relation=kind)
                    uncertain_results.append('unresolved')
                    continue
                if selected.status == 'selected':
                    candidates.append((selected.distance, other, result))
            candidates.sort(key=lambda row: row[0])
            remaining = (piece,)
            progressed = False
            for distance in dict.fromkeys(row[0] for row in candidates):
                covers = []
                for _, other, result in (row for row in candidates if row[0] == distance):
                    shifted = geometry.shifted(other, region.events, region.axis, distance if future else -distance)
                    for part in remaining:
                        overlap = geometry.intersect(part, shifted, region.events)
                        if overlap.status == 'empty':
                            continue
                        assumptions = (('minimum_possible_distance', 'possible_address_overlap', *result.reasons)
                                       if overlap.status == 'unknown' or result.status != 'exact' else ())
                        source, target = (part, other) if future else (other, part)
                        emitted = emit(source, target, kind, distance, assumptions)
                        if emitted is None:
                            continue
                        if not emitted:
                            uncertain_results.append('unresolved')
                            continue
                        if assumptions:
                            uncertain_results.append('assumed')
                        elif memory.can_cover(other, part, source, target, distance):
                            covers.append(shifted)
                before = remaining
                for cover in covers:
                    remaining = tuple(rest for part in remaining for rest in geometry.subtract(part, cover, region.events))
                # Compare mathematical regions, never overloaded native IR ==.
                if tuple(geometry.project(p, region.events[p.event_ref]) for p in before) != tuple(
                        geometry.project(p, region.events[p.event_ref]) for p in remaining):
                    pending.extend(remaining)
                    progressed = True
                    break
            if not progressed:
                status = ('unresolved' if 'unresolved' in uncertain_results else 'assumed' if 'assumed' in uncertain_results
                          else 'no_candidate' if not candidates else 'uncovered')
                for part in remaining:
                    terminal_piece(kind, part, status)

    for access in memory.incoming:
        resolve(access, memory.writes, 'RAW')
    for access in memory.first_writes:
        resolve(access, memory.writes, 'WAW')
    for access in memory.reads:
        resolve(access, memory.first_writes, 'WAR', future=True)
    region.boundary['cross_round'] = dict(iteration_domains=tuple(domains.values()), remaining=tuple(terminal),
        distance_decisions=tuple(decisions), piece_budget=piece_budget, pieces_examined=piece_budget-budget)
