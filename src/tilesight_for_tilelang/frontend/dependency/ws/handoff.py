"""Recover sparse waits from a proved ready/free handshake.

The dense ledger remains the source of generation facts. A candidate release
cursor is usable only when the reverse channel gates every ready publication,
and this waiter's releases follow the corresponding ready completion, directly
or through an independently solved named rendezvous.
No task or instruction is expanded here.
"""
from .normalize import Pending
from .progress import publication_cursors
from .series import intersection
from .strands import sections, ranked


def _same(a, b):
    return (a['event_ref'] == b['event_ref'] and a['loop_ref'] == b['loop_ref']
            and a.get('inner_bindings', ()) == b.get('inner_bindings', ()))


def _at(row, values, point):
    return values['first'] + (point-row['first'])//row['step']*values['step']


def _covers(required, candidates):
    """Exact AP coverage, accepting duplicate proofs but not overlapping counts."""
    hits = []
    for candidate in candidates:
        hit = intersection(required, candidate)
        if hit is None:
            continue
        if hit['count'] == required['count']:
            return True
        if hit not in hits:
            hits.append(hit)
    if any(intersection(a, b) for i, a in enumerate(hits) for b in hits[i+1:]):
        return False
    return sum(h['count'] for h in hits) == required['count']


def _gated(publications, waits, shift, prepared):
    """Every publication g is preceded by a proved wait for g + shift.

The publication cursor at that wait must be g, so the wait is after the
previous publication and before this one. Merely matching parity is not proof.
"""
    if not publications or not waits:
        return False
    cursors = publication_cursors([r for r, _ in publications], [r for r, _ in waits], prepared)
    gates = []
    for cursor in cursors:
        coord, values = cursor['coordinates'], cursor['publications_before']
        for wait, generation in waits:
            if not _same(cursor, wait):
                continue
            hit = intersection(coord, wait)
            if hit is None:
                continue
            first = _at(coord, values, hit['first'])
            step = hit['step']//coord['step']*values['step']
            if _at(wait, generation, hit['first']) != first+shift:
                continue
            if hit['count'] > 1 and hit['step']//wait['step']*generation['step'] != step:
                continue
            gates.append(dict(first=first, step=step or 1, count=hit['count'] if step else 1))
    return all(_covers(rank, gates) for _, rank in publications)


def ordered_bridges(facts, prepared, events):
    """Read already-solved named rendezvous; never infer them from actor ranks."""
    from .memory import order_key
    result=[]
    for i, relation in enumerate(getattr(prepared, 'named_analysis', {}).get('relations', ())):
        if relation.get('reason') != 'named_barrier_release':
            continue
        source, target = events[relation['source']], events[relation['target']]
        if facts.actor_overlap(source, target) is not False:
            continue
        def endpoint(side, event):
            coord=relation[side+'_coordinates']
            if coord['step'] <= 0 and coord['count'] > 1:
                return None
            bindings=relation.get(side+'_inner_bindings', ())
            return dict(event_ref=event.event_id, loop_ref=relation[side+'_loop_ref'],
                source_ordinal=prepared.event_placements[event.event_id]['source_ordinal'],
                execution_order=order_key(facts, prepared, event, dict(bindings)),
                inner_bindings=bindings, first=coord['first'],step=coord['step'] or 1,count=coord['count'])
        a,b=endpoint('source',source),endpoint('target',target)
        if a is not None and b is not None:
            result.append(dict(source=a,target=b,source_actor=facts.actor_key(source),
                target_actor=facts.actor_key(target),relation_ref=i))
    return result


def bridge_waits(waits, bridges, prepared, covers):
    """Carry a known completed wait through source order and a named release.

Only the last known wait before the named arrival is used. It is located by
source occurrence rank, then its *solved generation* is transported across the
named relation's paired coordinates. No named generation is reused as an
mbarrier generation.
"""
    result={}; proofs=[]
    for actor, known in waits.items():
        edges=[b for b in bridges if covers(actor,b['source_actor'])]
        if not edges:
            continue
        sources=[]
        for edge in edges:
            if edge['source'] not in sources:
                sources.append(edge['source'])
        rows=[r for r,_ in known]
        try:
            indices=[pair for part in sections(rows,prepared) for pair in ranked(part)]
            cursors=publication_cursors(rows,sources,prepared)
        except Pending:
            continue
        for cursor in cursors:
            coord,values=cursor['coordinates'],cursor['publications_before']
            if values['step'] <= 0 and values['count'] > 1:
                continue
            previous=dict(first=values['first']-1,step=values['step'] or 1,count=values['count'])
            for wait,index in indices:
                hit=intersection(previous,index)
                if hit is None:
                    continue
                # Locate the original solved generation on this split wait row.
                for origin,generation in known:
                    if not _same(wait,origin):
                        continue
                    wpoint=wait['first']+(hit['first']-index['first'])//index['step']*wait['step']
                    if not origin['first'] <= wpoint <= origin['first']+(origin['count']-1)*origin['step']:
                        continue
                    if (wpoint-origin['first']) % origin['step']:
                        continue
                    cpoint=coord['first']+(hit['first']-previous['first'])//previous['step']*coord['step']
                    cstep=hit['step']//previous['step']*coord['step']
                    wstep=hit['step']//index['step']*wait['step']
                    if hit['count']>1 and (wstep % origin['step'] or
                            wpoint+(hit['count']-1)*wstep > origin['first']+(origin['count']-1)*origin['step']):
                        continue
                    for edge in edges:
                        source,target=edge['source'],edge['target']
                        if not _same(cursor,source):
                            continue
                        common=intersection(dict(first=cpoint,step=cstep,count=hit['count']),source)
                        if common is None:
                            continue
                        offset=(common['first']-cpoint)//cstep
                        first=_at(origin,generation,wpoint+offset*wstep)
                        stride=common['step']//cstep*wstep//origin['step']*generation['step']
                        row=dict(target,first=target['first']+(common['first']-source['first'])//source['step']*target['step'],
                            step=common['step']//source['step']*target['step'],count=common['count'])
                        pair=(row,dict(first=first,step=stride or 1,count=common['count']))
                        bucket=result.setdefault(edge['target_actor'],[])
                        if pair not in bucket:
                            bucket.append(pair)
                            proofs.append(edge['relation_ref'])
    return result,tuple(sorted(set(proofs)))


def recover(bases, prepared, *, covers=None, bridges=()):
    """Return overrides for sparse/failed strands with an unambiguous proof.

    At a wait after p local releases, ready generation p-1 is already complete:
    this actor's release p-1 was gated on it, directly or by named rendezvous.
    Ready generation p+1 cannot
complete: every ready publisher must first wait for release p, to which this
actor has not contributed. Thus parity selects p-1 or p, not an arbitrary
epoch having the same parity.
"""
    overrides, proofs = {}, []
    covers = covers or (lambda a, b: a == b)
    def gated(pubs, wait_strands, publisher, shift):
        return any(covers(waiter, publisher) and _gated(pubs, waits, shift, prepared)
                   for waiter, waits in wait_strands.items())
    for key, ready in bases.items():
        targets=dict(ready['failed_waits'])
        for actor, pairs in ready['waits'].items():
            if sum(r['count'] for r, _ in pairs) < ready['count']:
                targets[actor]=[r for r, _ in pairs]
        if not targets:
            continue
        transported,bridge_refs=bridge_waits(ready['waits'],bridges,prepared,covers)
        for actor, strand in targets.items():
            # A named release may have completed even more than the minimum
            # established by the previous local free contribution. Do not
            # select an older equal-parity epoch after that completion.
            frontier,_=bridge_waits(transported,[dict(source=w,target=w,
                source_actor=actor,target_actor=actor,relation_ref=-1) for w in strand],prepared,covers)
            choices = []
            for release_key, release in bases.items():
                if release_key == key or actor not in release['arrivals']:
                    continue
                if ready['count'] != release['count']:
                    continue
                # The bound requires a contribution from this actor for every
                # release, and a separate publisher cohort for ready.
                if actor in ready['arrivals']:
                    continue
                try:
                    if not all(gated(pubs, release['waits'], publisher, -1)
                               for publisher, pubs in ready['arrivals'].items()):
                        continue
                    if not (gated(release['arrivals'][actor],ready['waits'],actor,0)
                            or gated(release['arrivals'][actor],transported,actor,0)):
                        continue
                    cursors = publication_cursors([r for r, _ in release['arrivals'][actor]], strand, prepared)
                except Pending:
                    continue
                mapped = []
                for cursor in cursors:
                    coord, values = cursor['coordinates'], cursor['publications_before']
                    for wait in strand:
                        if not _same(cursor, wait):
                            continue
                        hit = intersection(coord, wait)
                        if hit is None:
                            continue
                        first = _at(coord, values, hit['first'])
                        step = hit['step']//coord['step']*values['step']
                        first -= int(first % 2 != wait['phase'])
                        if (first < -1 or first+(hit['count']-1)*step >= ready['count']
                                or (hit['count'] > 1 and (step <= 0 or step % 2))):
                            continue
                        mapped.append((dict(wait, **hit), dict(first=first, step=step or 1, count=hit['count'])))
                if not all(_covers(w, [r for r, _ in mapped if _same(w, r)]) for w in strand):
                    continue
                conflict=False
                for row,rank in mapped:
                    for observed,known in frontier.get(actor,()):
                        if not _same(row,observed):
                            continue
                        hit=intersection(row,observed)
                        if hit is None:
                            continue
                        for point in (hit['first'],hit['first']+(hit['count']-1)*hit['step']):
                            if _at(row,rank,point)<_at(observed,known,point):
                                conflict=True
                if conflict:
                    continue
                choices.append((release_key, mapped))
            if not choices:
                continue
            # Multiple channels may prove the same association. Conflicting
            # associations stay unresolved; channel enumeration is not policy.
            selected = choices[0][1]
            if any(not equivalent(selected, candidate) for _, candidate in choices[1:]):
                continue
            if actor in ready['waits'] and equivalent(selected, ready['waits'][actor]):
                continue
            overrides[key + (actor,)] = selected
            proofs.append(dict(channel=key, release_channels=tuple(k for k, _ in choices),
                event_refs=tuple(dict.fromkeys(w['event_ref'] for w in strand)),
                basis='reciprocal_publication_bounds',
                named_relation_refs=bridge_refs,
                bounds='publications_before_minus_one_through_publications_before'))
    return overrides, tuple(proofs)


def equivalent(left, right):
    for row, rank in left:
        covered = []
        for other, value in right:
            if not _same(row, other):
                continue
            hit = intersection(row, other)
            if hit is None or _at(row, rank, hit['first']) != _at(other, value, hit['first']):
                continue
            if hit['count'] > 1 and hit['step']//row['step']*rank['step'] != hit['step']//other['step']*value['step']:
                continue
            covered.append(hit)
        if not _covers(row, covered):
            return False
    return sum(r['count'] for r, _ in left) == sum(r['count'] for r, _ in right)
