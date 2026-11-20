"""Finite named-sync fallback after the ordinary fast admission fails.

No source occurrence is a generation by definition. All relevant uses of the
hardware ID in this Region contribute to one ledger, with per-warp program
order. Ambiguous grouping is reported instead of selecting a convenient warp
schedule or manufacturing full-CTA synchronization.
"""
from collections import defaultdict
from dataclasses import replace
from .contracts import OrderEvidence
from .facts import integer
from .election import physical_warps
from .synchronization import storage_rendezvous


def solve(actions):
    """Exact deterministic frontier closure; inputs are ordered source actions.

    If more warps can reach a generation than its threshold admits, the local
    execution-order facts do not determine membership. Return the frontier as
    evidence instead of partitioning it by actor or by sorted thread ID.
    """
    thresholds={a['threshold'] for a in actions}
    if len(thresholds)!=1:
        return dict(status='unresolved',reason='named_barrier_threshold_varies',generations=[])
    threshold=next(iter(thresholds));histories=defaultdict(list)
    for action in actions:
        for warp in action['warps']:
            histories[warp].append(action['event_ref'])
    cursors={w:0 for w in histories};generations=[]
    while True:
        ready={w:rows[cursors[w]] for w,rows in histories.items() if cursors[w]<len(rows)}
        if not ready:
            return dict(status='closed',generations=generations,threshold=threshold,
                        exit_state=dict(next_generation=len(generations),pending_contributions=()))
        credit=len(ready)*32
        if credit!=threshold:
            return dict(status='unresolved',generations=generations,threshold=threshold,
                        reason='named_barrier_generation_ambiguous' if credit>threshold else 'named_barrier_generation_incomplete',
                        frontier=tuple(dict(warp=w,event_ref=ref,credit=32) for w,ref in ready.items()))
        generations.append(dict(generation=len(generations),contributors=tuple(ready.items()),credit=credit))
        for warp in ready:cursors[warp]+=1


def prepare(facts, region, conflicting=()):
    groups=defaultdict(list);handled={};ledgers=[]
    for ref,event in region.events.items():
        op=facts.m.operations[event.operation_ref]
        if op.semantics['opcode'] not in ('tirx.tvm_storage_sync','tir.tvm_storage_sync') or len(op.operands)!=3:
            continue
        args=[p.resolved_value for p in op.operands]
        if any(a.state!='known' for a in args):continue
        identity,count=integer(args[1].value),integer(args[2].value)
        if (str(args[0].value).strip('"') not in ('shared','shared.dyn')
                or identity is None or not 0<=identity<16 or count is None or count<=0 or count%32):continue
        supported,reason=storage_rendezvous(facts,event,op)
        groups[identity].append((ref,event,count,supported and ref not in conflicting,reason))
    for identity,items in groups.items():
        if all(row[3] for row in items):continue  # Preserve existing fast admission.
        actions=[];reason=None
        for ref,event,count,_,admission_reason in items:
            if admission_reason and admission_reason != 'named_barrier_count_mismatch':
                reason=admission_reason;break
            warps=physical_warps(facts,event)
            if not warps or not facts.executes_when_participating(event):
                reason='named_barrier_participants_unresolved';break
            actions.append(dict(event_ref=ref,threshold=count,warps=tuple(w for w,_ in warps)))
        ledger=solve(actions) if reason is None else dict(status='unresolved',reason=reason,generations=[])
        ledger.update(identity=identity,event_refs=tuple(row[0] for row in items),consumer='ordinary_named_sync_fallback')
        ledgers.append(ledger)
        for ref,_,_,_,_ in items:handled[ref]=ledger
    return handled,ledgers


def install(facts,region,edges,handled,ledgers):
    """Separate arrival from release; export only proved closed generations."""
    original=list(region.events.items());positions={ref:i for i,(ref,_) in enumerate(original)}
    arrivals={ref:ref+'/named-arrival' for ref,ledger in handled.items() if ledger['status']=='closed'}
    expanded={}
    for ref,event in original:
        if ref in arrivals:
            expanded[arrivals[ref]]=replace(event,event_id=arrivals[ref],work_profile_refs=(),accesses=(),
                work_allocation=dict(event.work_allocation,internal_named_arrival=True))
        expanded[ref]=event
    region.events=expanded
    extent=integer(region.axis['extent'].value) if region.axis else 1
    proofs=list(region.order_evidence)
    for ledger in ledgers:
        if ledger['status']!='closed':continue
        for generation in ledger['generations']:
            refs=tuple(dict.fromkeys(ref for _,ref in generation['contributors']))
            before=[];after=[]
            for ref in refs:
                sync=region.events[ref]
                for peer,event in original:
                    if not facts.actor_covers(sync,event):continue
                    if positions[peer]<positions[ref] and event.completion in ('synchronous','immediate'):
                        edges.add(peer,arrivals[ref],'named_generation_arrival')
                        before.append(peer)
                    elif positions[peer]>positions[ref]:
                        edges.add(ref,peer,'named_generation_release')
                        after.append(peer)
                for target in refs:
                    edges.add(arrivals[ref],target,'named_generation_release',event='start')
            if extent is not None:
                proofs.extend(OrderEvidence(a,b,0,(0,extent),'named_generation',True)
                              for a in dict.fromkeys(before) for b in dict.fromkeys(after) if a!=b)
    region.order_evidence=tuple(proofs)
