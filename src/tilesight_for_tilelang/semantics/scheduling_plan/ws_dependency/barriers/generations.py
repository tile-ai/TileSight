"""Select a generation pattern over already ranked source-local streams."""
from collections import defaultdict
from dataclasses import replace
from math import gcd, prod
from ..domains import affine_rank, DomainPending
from ..series import Series, select, equal_values
from .contracts import GenerationPlan


def batched(effect, size):
    """Map arrival ordinal r to r//size without expanding the execution loop."""
    rank=effect.rank
    period=size//gcd(rank.step,size)
    if period>128:
        raise DomainPending('barrier_credit_residue_period_pending')
    for residue in range(min(period,rank.count)):
        indices=Series(residue,period,(rank.count-1-residue)//period+1)
        positions=select(rank,indices)
        yield replace(effect,occurrence=replace(effect.occurrence,
            coordinates=select(effect.occurrence.coordinates,indices)),
            rank=Series(positions.first//size,positions.step//size,positions.count))


def grouping(arrival_streams, threshold, protocol):
    weights={}
    for stream in arrival_streams:
        ranks=[e.rank for e in stream.effects]
        total=sum(r.count for r in ranks)
        if (not ranks or any(r.count<=0 or r.first<0 or r.step<=0 for r in ranks)
                or min(r.first for r in ranks)!=0 or max(r.last for r in ranks)!=total-1
                or any(equal_values(a,b) is not None for i,a in enumerate(ranks) for b in ranks[i+1:])):
            raise DomainPending('barrier_stream_ordinals_not_contiguous')
        values={e.weight for e in stream.effects}
        if len(values)!=1:
            raise DomainPending('barrier_contribution_weights_vary_within_strand')
        weights[stream.cell]=next(iter(values))
    if not weights:
        raise DomainPending('barrier_arrival_stream_missing')
    if any(fa==fb and ba!=bb and all(max(x,u)<min(y,v) for (x,y),(u,v) in zip(ba,bb))
           for fa,ba in weights for fb,bb in weights):
        raise DomainPending('barrier_overlapping_strands_pending')
    if sum(weights.values())==threshold:
        return 'fixed_strand_generation',1
    if (protocol=='mbarrier' and len(weights)==1 and next(iter(weights.values()))==1
            and prod(hi-lo for lo,hi in next(iter(weights))[1])==1):
        return 'single_thread_credit_batches',threshold
    raise DomainPending('barrier_generation_partition_pending')


def resolve(scope, inventory, streams, events, rounds):
    groups=defaultdict(list)
    for effect in inventory.effects:
        groups[effect.key].append(effect)
    order={e.event_id:i for i,e in enumerate(events)}
    plans=[]
    for key, effects in groups.items():
        selected=tuple(s for s in streams if s.key==key)
        required=[(r.source,r.reason) for r in inventory.requirements if r.affects(key)]
        required.extend(r for s in selected for r in s.requirements)
        thresholds={e.threshold for e in effects}
        threshold=next(iter(thresholds)) if len(thresholds)==1 else None
        plan=GenerationPlan(scope.scope_id+':flip:'+str(len(plans)),key,threshold,
                            tuple(s.stream_id for s in selected),'unresolved')
        if required:
            plans.append(replace(plan,requirements=tuple(dict.fromkeys(required))))
            continue
        arrivals=tuple(s for s in selected if s.channel=='arrival')
        waits=tuple(s for s in selected if s.channel=='wait')
        try:
            if threshold is None:
                raise DomainPending('barrier_threshold_epoch_partition_pending')
            rule,batch=grouping(arrivals,threshold,key[2])
            plan=replace(plan,rule=rule,batch=batch)
            local_arrivals=[piece for s in arrivals for e in s.effects for piece in batched(e,batch)]
            local_waits=[]
            for stream in waits:
                for effect in stream.effects:
                    if effect.kind=='arrive_wait':
                        # Named rendezvous is supported by the fixed-strand rule.
                        rank=next(e.rank for s in arrivals for e in s.effects if e.occurrence==effect.occurrence)
                    else:
                        peers=[e.occurrence for e in stream.effects]
                        first=min(stream.effects,key=lambda e:(
                            order[e.occurrence.event.event_id] if e.occurrence.loop is None else
                            min(order[p.event.event_id] for p in peers if p.loop==e.occurrence.loop),
                            e.occurrence.coordinates.first,order[e.occurrence.event.event_id]))
                        declaration=next(d for d in scope.barrier_declarations if d.storage_ref==key[0])
                        rank=replace(effect.rank,first=effect.rank.first-int(first.phase!=declaration.initial_phase))
                        if (rank.first+declaration.initial_phase)%2!=effect.phase or (rank.count>1 and rank.step%2):
                            raise DomainPending('barrier_wait_phase_disagrees_with_generation')
                    local_waits.append(replace(effect,rank=rank))
            obligations=[]
            for effect in effects:
                if effect.kind!='transaction':continue
                if batch!=1:
                    raise DomainPending('transaction_credit_batch_anchor_pending')
                owners=[s for s in arrivals if s.cell==effect.cell]
                if not owners:
                    owners=[s for s in arrivals if s.cell[0]==effect.cell[0] and
                        all(x<=u and v<=y for (x,y),(u,v) in zip(effect.cell[1],s.cell[1]))]
                if not owners:raise DomainPending('TMA_arrival_strand_missing')
                ranks=[affine_rank(effect.occurrence,[e.occurrence for e in owner.effects],order,rounds)
                       for owner in owners]
                if any(rank!=ranks[0] for rank in ranks[1:]):
                    raise DomainPending('transaction_arrival_generation_ambiguous')
                rank=ranks[0]
                obligations.append(replace(effect,rank=rank))
            plans.append(replace(plan,arrivals=tuple(local_arrivals),waits=tuple(local_waits),
                                 transactions=tuple(obligations)))
        except DomainPending as exc:
            plans.append(replace(plan,requirements=((plan.plan_id,str(exc)),)))
    return tuple(plans)
