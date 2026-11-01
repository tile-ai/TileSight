"""Project resolved generations; account for every required contribution."""
from dataclasses import replace
from ..contracts import BarrierFlip, MappedRelation
from ..series import Series, equal_values, select
from .ordered_named import RULE as ORDERED_NAMED


def split_at(effect, limit):
    """Clip source coordinates and generation coordinates with one index map."""
    count=effect.rank.before(limit)
    def part(first,length):
        if not length:return None
        indices=Series(first,1,length)
        return replace(effect,rank=select(effect.rank,indices),occurrence=replace(
            effect.occurrence,coordinates=select(effect.occurrence.coordinates,indices)))
    return part(0,count),part(count,effect.rank.count-count)


def project(plans):
    relations,flips,initial,actions,findings=[],[],[],[],[]
    updated=[]
    for plan in plans:
        if plan.requirements:
            findings.extend(plan.requirements);updated.append(plan);continue
        key=plan.key;identity=plan.plan_id;axis='barrier:'+identity
        cells={a.cell for a in plan.arrivals}
        # Source-local ordinals were checked to be dense before batching.
        # This determines a complete prefix without enumerating generations.
        ordered = plan.rule == ORDERED_NAMED
        limit=(plan.closed_generations.count if ordered else
               min(sum(a.rank.count for a in plan.arrivals if a.cell==cell)//plan.batch for cell in cells))
        arrivals=[];obligations=[];pending=[]
        for effect in plan.arrivals+plan.transactions:
            complete,tail=split_at(effect,limit)
            if complete:
                (obligations if effect.kind=='transaction' else arrivals).append(complete)
            if tail:pending.append(tail)
        plan=replace(plan,closed_generations=Series(0,1,limit),pending_effects=tuple(pending))
        waits=plan.waits
        local=[];satisfied=[];required=[]
        def covered(rank):
            if ordered:
                # The independent certificate checks exact total credits and
                # all future arrivals, including this unawaited tail.
                return rank.count == 0 or 0 <= rank.first <= rank.last < limit
            return all(sum(match[0].count for a in arrivals if a.cell==cell
                if (match:=equal_values(rank,a.rank)) is not None)==rank.count*plan.batch
                for cell in cells)
        for action in arrivals+obligations:
            o=action.occurrence
            # An unawaited tail is permitted, but it is not a completed flip.
            # Check every projected generation, not only the wait domains.
            if not covered(action.rank):
                required.append((o.event.event_id,'barrier_generation_pending_credits'))
            local.append(MappedRelation(o.event.event_id,
                'start' if action.kind=='arrive_wait' else 'done',identity,'done',o.loop,axis,
                o.coordinates,action.rank,'transaction_completion' if action.kind=='transaction' else 'arrival_contribution'))
        for action in waits:
            rank,o=action.rank,action.occurrence
            if rank.first<0:
                if rank.first!=-1:
                    required.append((o.event.event_id,'negative_barrier_generation'));continue
                satisfied.append((o.event.event_id,o.loop,o.coordinates.first,key,'initial_phase_satisfied'))
                if rank.count==1:continue
                rank=Series(rank.first+rank.step,rank.step,rank.count-1)
                o=replace(o,coordinates=Series(o.coordinates.first+o.coordinates.step,o.coordinates.step,o.coordinates.count-1))
            if not covered(rank):
                required.append((o.event.event_id,'barrier_generation_missing_contribution'))
            local.append(MappedRelation(identity,'done',o.event.event_id,'done',axis,o.loop,
                                        rank,o.coordinates,'barrier_wait_completion'))
        if required:
            # Keep the solved counters, but do not publish a closed flip whose
            # requested generation lacks one of its credits.
            required=tuple(dict.fromkeys(required))
            findings.extend(required);updated.append(replace(plan,requirements=required));continue
        if limit:
            flips.append(BarrierFlip(identity,key[0],key[1],plan.threshold,key[2]))
        relations.extend(local);initial.extend(satisfied)
        actions.extend(tuple(arrivals)+tuple(waits)+tuple(obligations));updated.append(plan)
    return tuple(updated),tuple(relations),tuple(flips),tuple(initial),tuple(actions),tuple(findings)
