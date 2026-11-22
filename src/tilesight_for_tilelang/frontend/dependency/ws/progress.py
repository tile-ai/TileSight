"""Exact source-local publication cursors, independent of wait ordinals.

These are candidate anchors, not evidence that two barrier channels are paired.
The generation solver must separately prove pairing, parity and coverage.
"""
from .strands import sections, ranked
from .series import intersection


def publication_cursors(publications, waits, prepared):
    """Rank(A union W) - rank(W) counts A strictly before each W.

    Source sections and finite progressions remain compact; no loop is unrolled.
    Inputs must belong to the same actor and use the same source coordinate frame.
    """
    if not publications or not waits:return ()
    wait_ids={r['event_ref'] for r in waits}
    own=[pair for part in sections(waits,prepared) for pair in ranked(part)]
    merged=[pair for part in sections([*publications,*waits],prepared) for pair in ranked(part)
            if pair[0]['event_ref'] in wait_ids]
    result=[]
    def at(row,rank,point):
        return rank['first']+(point-row['first'])//row['step']*rank['step']
    for row,total in merged:
        for target,index in own:
            if (row['event_ref']!=target['event_ref'] or
                    row.get('inner_bindings',())!=target.get('inner_bindings',())):continue
            hit=intersection(row,target)
            if hit is None:continue
            first=at(row,total,hit['first'])-at(target,index,hit['first'])
            step=(hit['step']//row['step']*total['step']-
                  hit['step']//target['step']*index['step']) if hit['count']>1 else 0
            result.append(dict(event_ref=row['event_ref'],loop_ref=row['loop_ref'],
                inner_bindings=row.get('inner_bindings',()),coordinates=hit,
                publications_before=dict(first=first,step=step,count=hit['count']),
                basis='source_local_publication_rank'))
    return tuple(result)
