"""Normalize finite protocol generations, without interpreting loop indices."""
from dataclasses import dataclass, replace

from ..scheduling_plan.ws_dependency.series import Series, select


@dataclass(frozen=True)
class FiniteBoundaries:
    relations: tuple
    flips: tuple
    placements: dict
    audit: tuple = ()
    issues: tuple = ()


def normalize_finite_boundaries(relations, flips, placements, minimum, count,
                                external=(), limit=4096):
    flip_by_id = {f.event_id: f for f in flips}
    kinds = {identity: set() for identity in flip_by_id}
    for r in relations:
        if r.kind == 'empty':
            continue
        for identity, d in ((r.source, r.source_domain), (r.target, r.target_domain)):
            if identity in kinds and d is not None:
                kinds[identity].add(d.kind)
    finite = {i for i, values in kinds.items() if 'finite' in values}
    issues = [(i, 'finite_generation_mixed_axis_kinds') for i in finite if kinds[i] != {'finite'}]
    if issues:
        return FiniteBoundaries(tuple(relations), tuple(flips), dict(placements), issues=tuple(issues))
    aliases, rows, audit = {}, [], []
    budget = limit
    for r in relations:
        touched = r.source in finite or r.target in finite
        if r.kind == 'empty' or not touched:
            rows.append(r)
            continue
        a, b = r.source_domain, r.target_domain
        if a is None or b is None or a.coordinates.count != b.coordinates.count:
            issues.append((r.relation_ref, 'finite_generation_pairing_unresolved'))
            continue
        n = a.coordinates.count
        varying = any(identity in finite and d.coordinates.step != 0
                      for identity, d in ((r.source, a), (r.target, b)))
        budget -= n if varying else 1
        if budget < 0:
            issues.append((r.relation_ref, 'finite_generation_partition_budget'))
            continue
        pieces = (Series(i, 1, 1) for i in range(n)) if varying else (Series(0, 1, n),)
        for index, piece in enumerate(pieces):
            facts = []
            def endpoint(identity, domain):
                coords = select(domain.coordinates, piece)
                if identity not in finite:
                    return identity, replace(domain, coordinates=coords)
                generation = coords.first
                key = aliases.setdefault((identity, generation), identity+':generation:'+str(generation))
                facts.append((identity, generation, domain.source_axis, domain.phase))
                return key, replace(domain, source_axis=None, coordinate_system_id=None,
                    unit='one_time_event', kind='one_time', coordinates=Series(0, 0, piece.count))
            source, da = endpoint(r.source, a)
            target, db = endpoint(r.target, b)
            ref = r.relation_ref+':finite:'+str(index)
            rows.append(replace(r, relation_ref=ref, source=source, target=target,
                source_domain=da, target_domain=db, kind='boundary', distance=None,
                provenance=(*r.provenance, ('finite_generation_projection', r.relation_ref, tuple(facts)))))
            audit.append(('finite_generation_relation', r.relation_ref, ref, piece, tuple(facts)))
    result_places = dict(placements)
    incoming = {alias: [] for alias in aliases.values()}
    for r in rows:
        if r.target in incoming and r.source != r.target:
            incoming[r.target].append(r)
    pending = set(incoming)
    while pending:
        progress = False
        for identity in sorted(pending):
            parts = set()
            for r in incoming[identity]:
                d = r.source_domain
                if r.source in external:
                    parts.add('pre')
                elif d is None:
                    parts.add(None)
                elif d.kind == 'one_time':
                    parts.add(result_places.get(r.source))
                elif d.kind == 'recurrent':
                    s = d.coordinates
                    parts.add('pre' if s.last < minimum else 'post' if s.first >= minimum+count
                              else 'body' if s.first >= minimum and s.last < minimum+count else None)
                else:
                    parts.add(None)
            # A post contribution may wait on completion of the last body
            # iteration. Peer waits never choose a contribution's placement.
            part = ('pre' if parts == {'pre'} else
                    'post' if parts and parts <= {'body', 'post'} and 'post' in parts else None)
            if part is not None:
                result_places[identity] = part
                audit.append(('finite_generation_placement', identity, part, tuple(sorted(parts))))
                pending.remove(identity)
                progress = True
        if not progress:
            issues.extend((i, 'finite_generation_placement_unresolved') for i in sorted(pending))
            break
    normalized = tuple(f for f in flips if f.event_id not in finite) + tuple(
        replace(flip_by_id[original], event_id=alias) for (original, _), alias in aliases.items())
    return FiniteBoundaries(tuple(rows), normalized, result_places, tuple(audit), tuple(issues))
