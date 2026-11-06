"""Partition solved source coordinates into pre / C / post, without unrolling.

No operation matching or coordinate rebasing. Paired relations are cut at the
same progression index, so all original endpoints and provenance survive.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from math import isclose

from .work import union_terms, measure
from .templates import domain_coverage
from ..scheduling_plan.ws_dependency.series import Series, select


def index_parts(values, minimum, count):
    """Indices of a progression in each region; O(1), including broadcast maps."""
    left, right = values.before(minimum), values.before(minimum+count)
    return tuple((part, Series(a,1,b-a)) for part,a,b in (
        ('pre',0,left),('body',left,right),('post',right,values.count)) if b>a)


def paired_parts(left, right, minimum, count, left_once=None, right_once=None):
    if left.count != right.count:
        raise ValueError('paired region domains have different cardinality')
    a = ((left_once,Series(0,1,left.count)),) if left_once else index_parts(left,minimum,count)
    b = ((right_once,Series(0,1,right.count)),) if right_once else index_parts(right,minimum,count)
    for pa,ia in a:
        for pb,ib in b:
            start,stop=max(ia.first,ib.first),min(ia.first+ia.count,ib.first+ib.count)
            if start<stop:
                indices=Series(start,1,stop-start)
                yield pa,pb,select(left,indices),select(right,indices)


@dataclass(frozen=True)
class RegionPartition:
    operations: object
    work: object
    families: tuple
    relations: tuple
    flips: tuple
    placements: object
    slices: tuple
    relation_audit: tuple
    issues: tuple


def bind_boundary_operands(plan,partition,execution):
    """Specialize only the peeled coordinate via the existing operand binder."""
    from ..operand_projection import project_operands
    from ..scheduling_plan.instance_inputs import InstanceInput,common_bindings
    from ..workload.ws_ledger.domains import bound_environment
    events={e.event_id:e for e in plan.events}
    axes={r.loop_ref:r.source_variable for r in plan.rounds}
    event_axes={d.event_id:d.loop_ref for d in plan.event_domains}
    common=common_bindings(execution)
    inputs=[]
    for original,key,part,domains,count in partition.slices:
        event=events[original]
        axis=event_axes.get(original)
        if part=='body' or axis not in axes:continue
        env=bound_environment(event.operation,common)
        env[axes[axis]]=domains[0].first
        inputs.append(InstanceInput(key,event.source.source_work_ref,tuple(env.items()),(1,1),event.participants))
    result=dict(partition.operations)
    for operand in project_operands(execution,inputs):
        key=operand.instance_id
        result[key]=replace(result[key],accesses=operand.accesses)
    return result


def partition_regions(plan,candidate,relations,operations,work,placements,minimum,count):
    result_ops,result_work,result_places={}, {}, {}
    slices,issues,audit=[],[],[]
    aliases={}
    def alias(identity,part):
        return aliases.setdefault((identity,part),identity+':region:'+part)
    for identity,op in operations.items():
        w=work[identity]
        domains=defaultdict(list)
        if w.loop_ref is None:
            part=placements.get(identity)
            if part not in ('pre','post'):
                issues.append((identity,'one_time_placement_missing'));continue
            domains[part].extend(w.coordinates)
        else:
            for s in w.coordinates:
                for part,indices in index_parts(s,minimum,count):
                    domains[part].append(select(s,indices))
        total_count=0
        for part,values in domains.items():
            n=measure(union_terms(values));total_count+=n
            if not n:continue
            if part!='body' and n!=1:
                issues.append((identity,part,'boundary_repetition_pending'));continue
            key=alias(identity,part)
            quantities=tuple(replace(q,value=q.value*n) for q in w.invocation_quantities)
            result_ops[key]=replace(op,instance_id=key)
            result_work[key]=replace(w,event_ref=key,coordinates=tuple(values),occurrence_count=n,
                loop_ref=w.loop_ref if part=='body' else None,total_quantities=quantities)
            result_places[key]=part
            slices.append((identity,key,part,tuple(values),n))
        if total_count!=w.occurrence_count or any(not isclose(q.value*w.occurrence_count,t.value,
                rel_tol=1e-9,abs_tol=1e-9) for q,t in zip(w.invocation_quantities,w.total_quantities)):
            issues.append((identity,'region_work_not_conserved'))
    families=[]
    for family in candidate.families:
        for part in ('pre','body','post'):
            members=[]
            for m in family.members:
                key=aliases.get((m.event_ref,part))
                if key not in result_ops:continue
                w=result_work[key]
                members.append(replace(m,event_ref=key,loop_ref=w.loop_ref,coordinates=w.coordinates))
            if members:
                coords=tuple(s for m in members for s in m.coordinates)
                families.append(replace(family,family_id=family.family_id+':'+part,members=tuple(members),
                    loop_ref=family.loop_ref if part=='body' else None,
                    dense_domain=domain_coverage(coords,minimum,count)[0] if part=='body' else False))

    # A one-time flip is placed by ALL its published contribution endpoints.
    # Consumers do not decide where a contribution completed.
    incoming=defaultdict(list)
    for r in relations:
        if r.kind!='empty':incoming[r.target].append(r)
    flip_ids={f.event_id for f in plan.flips}
    once_flips={}
    for f in plan.flips:
        if placements.get(f.event_id) in ('pre', 'post'):
            once_flips[f.event_id] = placements[f.event_id]
            continue
        values=incoming[f.event_id]
        if not values or not all(r.target_domain is not None and r.target_domain.kind=='one_time' for r in values):
            continue
        parts=set()
        for r in values:
            d=r.source_domain
            if d is None:continue
            if d.kind=='one_time':parts.add(placements.get(r.source))
            else:parts.update(p for p,_ in index_parts(d.coordinates,minimum,count))
        if len(parts)==1 and next(iter(parts)) in ('pre','post'):
            once_flips[f.event_id]=next(iter(parts))
        else:issues.append((f.event_id,'one_time_flip_region_pending'))
    external={w.event_ref for w in work.values() if w.ownership!='local'}
    partitioned=[]
    for r in relations:
        if r.kind=='empty':continue
        a,b=r.source_domain,r.target_domain
        if a is None or b is None:
            issues.append((r.relation_ref,'relation_coordinate_missing'));continue
        def once_part(identity,domain):
            if domain.kind!='one_time':return None
            return once_flips.get(identity) if identity in flip_ids else placements.get(identity)
        pa,pb=once_part(r.source,a),once_part(r.target,b)
        if r.source in external:pa='pre'
        if a.kind=='one_time' and pa is None or b.kind=='one_time' and pb is None:
            issues.append((r.relation_ref,'relation_once_region_missing'));continue
        for n,(sa,sb,va,vb) in enumerate(paired_parts(a.coordinates,b.coordinates,minimum,count,pa,pb)):
            def endpoint(identity,part,domain,values):
                key=identity if identity in external else alias(identity,part)
                if identity in flip_ids:result_places[key]=part
                return key,replace(domain,coordinates=values,kind='recurrent' if part=='body' else 'one_time')
            source,da=endpoint(r.source,sa,a,va);target,db=endpoint(r.target,sb,b,vb)
            periodic=sa==sb=='body'
            distance=vb.first-va.first if periodic else None
            row=replace(r,relation_ref=r.relation_ref+':region:'+str(n),source=source,target=target,
                source_domain=da,target_domain=db,kind='periodic' if periodic else 'boundary',distance=distance)
            partitioned.append(row)
            audit.append((r.relation_ref,row.relation_ref,sa,sb,va,vb,r.provenance))
    flips=tuple(replace(f,event_id=aliases[f.event_id,part]) for f in plan.flips
                for part in ('pre','body','post') if (f.event_id,part) in aliases)
    return RegionPartition(result_ops,result_work,tuple(families),tuple(partitioned),flips,
                           result_places,tuple(slices),tuple(audit),tuple(dict.fromkeys(issues)))
