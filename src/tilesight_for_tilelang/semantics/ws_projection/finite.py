"""Materialize already solved P2 coordinates; never reinterpret source IR.

This is a bounded validation representation, not the compact timing template.
"""
from collections import deque
from .contracts import Instance, Edge, RelationAudit, FiniteMapping


class BudgetExceeded(Exception):
    pass


def build_finite_mapping(plan, *, max_instances=200000, max_pairs=1000000):
    if max_instances < 1 or max_pairs < 1:
        raise ValueError('finite projection budgets must be positive')
    domains, axes, instances, keys = {}, {}, [], {}
    issues, assumptions, audits = [], list(plan.assumptions), []
    upstream = (tuple(('P2',d) for d in plan.diagnostics) +
                tuple(('P1',d) for d in plan.prepared.diagnostics))
    readiness = plan.backend_readiness
    relations, pair_count = {}, 0
    events = {e.event_id:e for e in plan.events}
    records = {d.event_id:d for d in plan.event_domains}
    if len(events)!=len(plan.events) or len(records)!=len(plan.event_domains):
        raise ValueError('duplicate P2 event/domain identity')
    if records.keys()-events.keys():
        raise ValueError('P2 occurrence domain without event')

    def inventory(identity, axis, series, *, event=None):
        if identity in domains:
            raise ValueError('duplicate finite event identity')
        points = set()
        for s in series:
            if s.count < 0 or s.step < 0:
                raise ValueError('invalid occurrence progression')
            if s.step == 0:
                values = (s.first,) if s.count else ()
            else:
                # Budget before materializing a possibly enormous progression.
                if s.count > max_instances:
                    raise BudgetExceeded('finite_instance_budget')
                values = range(s.first,s.first+s.step*s.count,s.step)
            for coordinate in values:
                points.add(coordinate)
                if len(instances)+len(points)>max_instances:
                    raise BudgetExceeded('finite_instance_budget')
        domains[identity], axes[identity] = points, axis
        for coordinate in sorted(points):
            key = 'ws_event_' + str(len(instances))
            keys[identity,coordinate] = key
            instances.append(Instance(key,identity,coordinate,axis,
                'thread_event' if event else 'barrier_flip',
                event.endpoint_ref if event else None,
                event.source.source_work_ref if event else None,
                event.source.work_ownership if event else 'zero_work',
                event.partition_kind if event else 'barrier_generation'))

    def axis_check(identity, expected):
        if identity not in domains:
            return 'occurrence_domain_unresolved'
        if axes[identity] != expected:
            return 'relation_axis_mismatch'
        return None

    def add(a, ak, ae, b, bk, be, ref):
        nonlocal pair_count
        pair_count += 1
        if pair_count > max_pairs:
            raise BudgetExceeded('finite_relation_budget')
        if ae not in ('start','done') or be not in ('start','done'):
            raise ValueError('invalid P2 event endpoint')
        if (a,ak) not in keys or (b,bk) not in keys:
            return 'mapped_instance_outside_domain'
        edge = keys[a,ak],ae,keys[b,bk],be
        relations.setdefault(edge,set()).add(ref)
        return None

    def selected(identity, guard, axis, anchor):
        errors = [x for x in (axis_check(identity,axis),axis_check(guard,axis)) if x]
        if errors:
            return None, tuple(dict.fromkeys(errors))
        points = domains[identity] & domains[guard]
        if anchor == 'each':
            return points, ()
        if anchor == 'once':
            if axis is not None or points - {0}:
                return None, ('invalid_once_domain',)
            return points, ()
        if anchor not in ('first_active','last_active'):
            return None, ('unknown_boundary_anchor',)
        return ({(min if anchor=='first_active' else max)(points)} if points else set()), ()

    def guarded(relation, validity, ref, distance=0):
        pairs, errors = set(), []
        if not validity:
            errors.append('relation_validity_missing')
        for v in validity:
            left, a = selected(relation.source,v.source_guard_ref,v.source_loop,v.source_anchor)
            right, b = selected(relation.target,v.target_guard_ref,v.target_loop,v.target_anchor)
            errors.extend(a+b)
            if left is None or right is None:
                continue
            if v.source_anchor == v.target_anchor == 'each':
                if v.source_loop != v.target_loop:
                    errors.append('unaligned_recurrent_axes');continue
                pairs.update((k,k+distance) for k in left if k+distance in right)
            else:
                if distance or v.source_anchor=='each' or v.target_anchor=='each':
                    errors.append('unsupported_anchor_pair');continue
                pairs.update((a,b) for a in left for b in right)
        represented = 0
        for a,b in sorted(pairs):
            error=add(relation.source,a,relation.source_event,relation.target,b,relation.target_event,ref)
            if error:errors.append(error)
            else:represented+=1
        audits.append(RelationAudit(ref,None if errors else len(pairs),represented,tuple(dict.fromkeys(errors))))

    try:
        for identity,event in events.items():
            d=records.get(identity)
            if d is None or d.status=='unresolved':
                issues.append((identity,'event_occurrence_domain_missing' if d is None else 'event_occurrence_domain_unresolved',
                    () if d is None else d.issues));continue
            if d.status not in ('resolved','empty','inactive'):
                raise ValueError('unknown P2 domain status')
            if d.status in ('empty','inactive') and d.coordinates:
                raise ValueError('empty P2 domain contains progressions')
            assumptions.extend(d.assumptions)
            inventory(identity,d.loop_ref,d.coordinates,event=event)
        generation_plans = {g.plan_id:g for g in plan.barrier_result.generations} if plan.barrier_result else {}
        for flip in plan.flips:
            generation=generation_plans.get(flip.event_id)
            if generation is None or generation.closed_generations is None or generation.requirements:
                issues.append((flip.event_id,'closed_flip_domain_unavailable'));continue
            domain=generation.closed_generations
            if domain.count and domain.first<0:
                raise ValueError('negative closed barrier generation')
            inventory(flip.event_id,'barrier:'+flip.event_id,(domain,))
        for i,r in enumerate(plan.relations):
            guarded(r.edge,r.validity,'ordinary:'+str(i),r.edge.distance)
        for i,r in enumerate(plan.boundaries):
            guarded(r,r.validity,'boundary:'+str(i))
        for i,r in enumerate(plan.protocol_relations):
            ref='mapped:'+str(i)
            a,b=r.source_coordinates,r.target_coordinates
            errors=[x for x in (axis_check(r.source,r.source_loop),axis_check(r.target,r.target_loop)) if x]
            represented=0
            if a.count!=b.count:
                errors.append('mapped_coordinate_count_mismatch')
            if not errors:
                for n in range(a.count):
                    error=add(r.source,a.first+a.step*n,r.source_event,
                        r.target,b.first+b.step*n,r.target_event,ref)
                    if error:errors.append(error)
                    else:represented+=1
            audits.append(RelationAudit(ref,a.count,represented,tuple(dict.fromkeys(errors))))
        for item in plan.initial_satisfactions:
            identity,axis,coordinate,*_=item
            error=axis_check(identity,axis)
            if error or (identity,coordinate) not in keys:
                issues.append((identity,'initial_satisfaction_outside_domain'))
    except BudgetExceeded as error:
        # An incomplete prefix must not look like an executable graph.
        return FiniteMapping(plan.scope_id,initial_satisfactions=plan.initial_satisfactions,
            assumptions=tuple(assumptions),issues=((plan.scope_id,str(error)),),
            upstream_findings=upstream,upstream_readiness=readiness)
    edges=tuple(Edge(*edge,tuple(sorted(refs))) for edge,refs in sorted(relations.items()))
    result=FiniteMapping(plan.scope_id,tuple(instances),edges,tuple(audits),
        plan.initial_satisfactions,tuple(assumptions),tuple(issues),upstream,readiness)
    if not acyclic(result):
        from dataclasses import replace
        result=replace(result,issues=result.issues+((plan.scope_id,'finite_event_cycle'),))
    return result


def acyclic(mapping):
    """Flip start and done are the same zero-work event; other times stay distinct."""
    zero={i.instance_id for i in mapping.instances if i.kind=='barrier_flip'}
    def endpoint(identity,kind):return identity,('flip' if identity in zero else kind)
    graph={endpoint(i.instance_id,k):set() for i in mapping.instances for k in ('start','done')}
    for i in mapping.instances:
        if i.instance_id not in zero:graph[endpoint(i.instance_id,'start')].add(endpoint(i.instance_id,'done'))
    for e in mapping.edges:
        graph[endpoint(e.source,e.source_event)].add(endpoint(e.target,e.target_event))
    incoming=dict.fromkeys(graph,0)
    for targets in graph.values():
        for target in targets:incoming[target]+=1
    queue=deque(n for n,d in incoming.items() if not d);seen=0
    while queue:
        node=queue.popleft();seen+=1
        for target in graph[node]:
            incoming[target]-=1
            if not incoming[target]:queue.append(target)
    return seen==len(graph)
