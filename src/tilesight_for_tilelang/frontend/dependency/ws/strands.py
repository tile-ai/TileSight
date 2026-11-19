"""Rank source-local finite and periodic sections without merging actors."""
from collections import defaultdict
from math import gcd, lcm
from .series import lattice, last, intersection
from .normalize import Pending


def ordered_rows(rows):
    """Compact rank of (source round, source order), never enumerating rounds.

    Between finite range endpoints the active progressions are periodic. Split
    at those endpoints and their residue classes, then rank each resulting AP.
    Distinct instructions may visit the same round; duplicate visits of one
    instruction have no established order and must not be counted twice.
    """
    def order(row):
        return row.get('execution_order', (row['source_ordinal'],))
    if any(order(a) == order(b) and intersection(a, b)
           for i, a in enumerate(rows) for b in rows[i+1:]):
        raise Pending('ws_protocol_occurrence_order_unresolved')
    cuts = sorted({x for r in rows for x in (r['first'], last(r)+1)})
    period = lcm(*(r['step'] for r in rows if r['count'] > 1))
    def rank(x, position):
        return sum(min(r['count'], max(0, (x-r['first']+r['step']-1)//r['step']))
                   + int(order(r) < position and r['first'] <= x <= last(r)
                         and (x-r['first']) % r['step'] == 0) for r in rows)
    result = []
    for row in rows:
        for lo, hi in zip(cuts, cuts[1:]):
            hit = intersection(row, dict(first=lo, step=1, count=hi-lo))
            if not hit:
                continue
            residues = period//gcd(period, hit['step'])
            for i in range(min(residues, hit['count'])):
                first = hit['first']+i*hit['step']
                step = hit['step']*residues
                count = (last(hit)-first)//step+1
                start = rank(first, order(row))
                stride = rank(first+step, order(row))-start if count > 1 else 1
                result.append((dict(row, first=first, step=step, count=count),
                               dict(first=start, step=stride, count=count)))
    return result


def sections(rows, prepared):
    groups=defaultdict(list)
    for row in rows:
        key=('loop',row['loop_ref']) if row['loop_ref'] else ('once',row['event_ref'])
        groups[key].append(row)
    result=[]
    for (kind,ref),items in groups.items():
        if kind=='loop':
            basis=lattice(items)
            if basis is None:
                # This is a source-coordinate hull for entry-round checks,
                # not the generation count or an assertion of one visit/round.
                first = min(r['first'] for r in items)
                step = 0
                for r in items:
                    step = gcd(step, r['first']-first)
                    if r['count'] > 1:step = gcd(step, r['step'])
                step = step or 1
                basis = dict(first=first, step=step,
                             count=(max(last(r) for r in items)-first)//step+1)
            positions=[prepared.event_placements[e]['source_ordinal']
                       for e in prepared.loops[ref]['event_refs']]
            start,end=min(positions),max(positions)
        else:
            if len(items)!=1:raise Pending('ws_boundary_event_duplicated')
            basis=dict(first=0,step=1,count=1)
            start=end=items[0]['source_ordinal']
        result.append(dict(kind=kind,loop_ref=ref if kind=='loop' else None,
                           start=start,end=end,basis=basis,rows=items,
                           occurrence_count=sum(r['count'] for r in items),
                           ranked_rows=ordered_rows(items)))
    result.sort(key=lambda s:s['start'])
    offset=0;end=-1
    loop_indices=[i for i,s in enumerate(result) if s['kind']=='loop']
    for i,section in enumerate(result):
        if section['start']<=end:raise Pending('ws_protocol_section_order_unresolved')
        end=section['end'];section['offset']=offset
        section['position']=('periodic' if section['kind']=='loop' else
            'prefix' if loop_indices and i<min(loop_indices) else
            'suffix' if loop_indices and i>max(loop_indices) else 'once')
        offset+=section['occurrence_count']
    return result


def ranked(section, shift=0):
    for row, rank in section['ranked_rows']:
        yield row, dict(rank, first=rank['first']+section['offset']+shift)


def summary(section):
    return {k:section[k] for k in ('kind','loop_ref','basis','occurrence_count','offset','position')}
