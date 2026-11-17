"""Rank source-local finite and periodic sections without merging actors."""
from collections import defaultdict
from .series import lattice
from .normalize import Pending


def sections(rows, prepared):
    groups=defaultdict(list)
    for row in rows:
        key=('loop',row['loop_ref']) if row['loop_ref'] else ('once',row['event_ref'])
        groups[key].append(row)
    result=[]
    for (kind,ref),items in groups.items():
        if kind=='loop':
            basis=lattice(items)
            if basis is None:raise Pending('ws_protocol_strand_not_contiguous')
            positions=[prepared.event_placements[e]['source_ordinal']
                       for e in prepared.loops[ref]['event_refs']]
            start,end=min(positions),max(positions)
        else:
            if len(items)!=1:raise Pending('ws_boundary_event_duplicated')
            basis=dict(first=0,step=1,count=1)
            start=end=items[0]['source_ordinal']
        result.append(dict(kind=kind,loop_ref=ref if kind=='loop' else None,
                           start=start,end=end,basis=basis,rows=items))
    result.sort(key=lambda s:s['start'])
    offset=0;end=-1
    loop_indices=[i for i,s in enumerate(result) if s['kind']=='loop']
    for i,section in enumerate(result):
        if section['start']<=end:raise Pending('ws_protocol_section_order_unresolved')
        end=section['end'];section['offset']=offset
        section['position']=('periodic' if section['kind']=='loop' else
            'prefix' if loop_indices and i<min(loop_indices) else
            'suffix' if loop_indices and i>max(loop_indices) else 'once')
        offset+=section['basis']['count']
    return result


def ranked(section, shift=0):
    basis=section['basis']
    for row in section['rows']:
        yield row,dict(first=(row['first']-basis['first'])//basis['step']+section['offset']+shift,
                       step=max(1,row['step']//basis['step']),count=row['count'])


def summary(section):
    return {k:section[k] for k in ('kind','loop_ref','basis','offset','position')}
