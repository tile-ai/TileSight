"""Deferred cp.async arrivals, distinct from the issuing thread's progress.

An arrival completion includes all earlier copies on its issuer. Successive
completion frontiers carry that prefix without expanding the main loop. No
commit adjacency or FIFO completion of copies is assumed.
"""
from math import gcd
from .series import last
from .graph_series import coordinate
from .normalize import Pending


def following(source,target,strict=False,budget=256):
    """Each source point maps to the earliest following target point (APs)."""
    a,b=source,target;delta=int(strict)
    n=min(a['count'],(last(b)-delta-a['first'])//a['step']+1)
    if n<=0:return []
    prefix=min(n,max(0,(b['first']-delta-a['first'])//a['step']+1))
    result=[]
    if prefix:
        result.append((dict(a,count=prefix),dict(first=b['first'],step=0,count=prefix)))
    period=b['step']//gcd(a['step'],b['step'])
    if min(period,n-prefix)>budget:raise Pending('ws_cp_async_frontier_piece_budget')
    for residue in range(min(period,n-prefix)):
        i=prefix+residue;x=a['first']+i*a['step'];count=(n-1-i)//period+1
        y=b['first']+((x+delta-b['first']+b['step']-1)//b['step'])*b['step']
        result.append((dict(first=x,step=a['step']*period,count=count),
                       dict(first=y,step=a['step']*period,count=count)))
    return result


def lower(facts,prepared,graph,events):
    markers={r['event_ref'] for r in prepared.protocol_inputs if r['action']=='associate_cp_async'}
    copies={r['event_ref'] for r in prepared.protocol_inputs
            if r['mechanism']=='cp_async_group' and r['action']=='submit'}
    targets=[ref for ref in events if graph.views[ref]['source_event_ref'] in markers]
    evidence=[]
    for ref in targets:
        view=graph.views[ref];completion=ref+'/async-arrival'
        graph.views[completion]=dict(view,internal_kind='cp_async_arrival_completion',work_owner=False,
                                    execution_view_ref=ref)
        graph.completion_aliases[ref]=completion
        span=coordinate(view,view['coordinates'])
        graph.add(ref,completion,span,span,'cp_async_arrival_issue',phase='start')
    for target in targets:
        tv=graph.views[target];te=events[target];completion=graph.completion_aliases[target]
        for source,se in events.items():
            sv=graph.views[source];eid=sv['source_event_ref']
            # Middle IR can retain synchronous shared stores that the later
            # parallel-copy lowering turns into cp.async. Preserve their
            # completion, without reclassifying unrelated TMA/WGMMA work.
            shared_write=(se.completion in ('synchronous','immediate') and
                any('write' in a.mode and a.scope.startswith('shared') for a in se.accesses))
            if eid not in copies and eid not in markers and not shared_write:continue
            if facts.actor_overlap(te,se) is False:continue
            if not facts.actor_covers(te,se):
                graph.require('ws_cp_async_issuer_coverage_unresolved',te.operation_ref,source=se.operation_ref)
                continue
            pairs=[]
            if sv['section_ref']==tv['section_ref']:
                try:pairs=following(sv['coordinates'],tv['coordinates'],sv['order']>=tv['order']) if sv['loop_ref'] else (
                    [(sv['coordinates'],tv['coordinates'])] if sv['order']<tv['order'] else [])
                except Pending as exc:graph.require(str(exc),te.operation_ref);continue
            elif sv['order']<tv['order']:
                # Earlier source sections complete into the first subsequent
                # arrival; their occurrences are referenced, never cloned.
                pairs=[(sv['coordinates'],dict(first=tv['coordinates']['first'],step=0,count=sv['coordinates']['count']))]
            for a,b in pairs:
                if shared_write:reason='cp_async_prior_shared_write'
                elif eid in markers:reason='cp_async_completion_frontier'
                else:reason='cp_async_prior_copy_complete'
                proof=dict(source_operation=se.operation_ref,arrival_operation=te.operation_ref)
                graph.add(source,completion,coordinate(sv,a),coordinate(tv,b),reason,proof=proof)
                evidence.append(dict(source_domain_ref=source,arrival_domain_ref=target,
                    completion_domain_ref=completion,source_coordinates=coordinate(sv,a),
                    target_coordinates=coordinate(tv,b),reason=reason))
    return tuple(evidence)
