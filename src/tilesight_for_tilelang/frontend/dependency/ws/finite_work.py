"""Finite source-task work absent from the average protocol template.

Only proved first/last-round or task-boundary work is eligible. Its S5 total
is charged in the serialized boundary of the average task. No missing core
operation or unresolved protocol action may be repaired by this cost policy.
"""
from dataclasses import replace
from ...query import Query
from ...work.integrate import number
from ..contracts import Region, Constraint


def include(module, prepared, spec, regions, placement):
    if placement.get('kind') != 'sequence':
        return
    q = Query(module)
    main = {r['loop_ref'] for r in spec['means']}
    represented = {e.operation_ref for r in regions.values() for e in r.events.values()}
    extras = {'prefix': {}, 'suffix': {}}
    evidence = []
    for event in prepared.events.values():
        if event.operation_ref in represented or not event.work_profile_refs:
            continue
        profiles = [module.work_profiles[r] for r in event.work_profile_refs]
        if any(p['total'].state != 'known' for p in profiles) or not any(number(p['total'].value) for p in profiles):
            continue
        # Protocol events have no quantitative work. Do not allow an extended
        # workload rule to turn this into a completion/arrival fallback.
        if module.operations[event.operation_ref].semantics['kind'] == 'synchronization':
            continue
        ctx = module.contexts[event.context_ref]
        place = prepared.event_placements[event.event_id]
        loops = [r for r in place['loop_refs'] if r in main]
        part, proof = None, None
        for loop_ref in loops:
            loop = module.nodes[loop_ref]
            axis = next(a for a in ctx.axes if a['axis_id'] == loop.attributes['axis_id'])
            if axis['lower'].state != 'known' or axis['extent'].state != 'known':
                continue
            coordinate = module.symbol_objects[axis['axis_id']]
            bounds = {'prefix': axis['lower'].value, 'suffix': axis['lower'].value + axis['extent'].value - 1}
            terms = tuple(term for ref, polarity in ctx.effective_model_guards
                          for term in q.condition_terms(ref, ctx, polarity))
            for ref, polarity in terms:
                origin = module.contexts[module.expression_contexts.get(ref, event.context_ref)]
                guard = q.resolve(ref, origin, 'structure')
                kind = type(guard.value).__name__
                if guard.state != 'known' or not ((polarity and kind == 'EQ') or (not polarity and kind == 'NE')):
                    continue
                for left, right in ((guard.value.a, guard.value.b), (guard.value.b, guard.value.a)):
                    if not q.tvm.ir.structural_equal(left, coordinate):
                        continue
                    for side, bound in bounds.items():
                        if number(q.tvm.arith.Analyzer().simplify(right - bound)) == 0:
                            part, proof = side, dict(guard_ref=ref, loop_ref=loop_ref, rule='finite_round_guard')
                            break
                    if part:
                        break
                if part:
                    break
            if part:
                break
        if not loops:
            points = event.participants.value.get('exact_points')
            ordered = [prepared.event_placements[eid]['source_ordinal']
                       for ref in main for eid in prepared.loops[ref]['event_refs']
                       if prepared.events[eid].participants.value.get('exact_points') == points]
            if ordered and place['source_ordinal'] < min(ordered):
                part = 'prefix'
            elif ordered and place['source_ordinal'] > max(ordered):
                part = 'suffix'
            if part:
                proof = dict(rule='task_boundary_source_order')
        if part is None:
            continue
        rid = 'dependency:ws:' + prepared.source_node_ref + '/average-' + part + '-work'
        eid = rid + '/' + str(len(extras[part]))
        # This is a cost event in an explicitly completed serial boundary, not
        # a new protocol occurrence. Keep the source identity/profile ledger.
        allocation = dict(source_domains=(dict(domain_ref=eid, axis_id=None, coordinates=None,
                          allocation=dict(aggregate_share=(1, 1))),), normalization_count=1,
                          quantity_view='finite_total', finite_task_variant=proof)
        extras[part][eid] = replace(event, event_id=eid, work_allocation=allocation,
                                    accesses=(), completion_contract={}, completion='synchronous')
        evidence.append(dict(event_ref=eid, operation_ref=event.operation_ref, part=part,
                             profile_refs=event.work_profile_refs, proof=proof))
    for part, events in extras.items():
        if not events:
            continue
        rid = next(iter(events)).rsplit('/', 1)[0]
        region = Region(rid, 'segment', prepared.source_node_ref, 'averaged_finite_task_work')
        region.events = events
        region.execution_mode = 'sequence'
        region.constraints = tuple(Constraint(a, 'done', b, 'start', 0, ('finite_serial_boundary',))
                                   for a, b in zip(events, list(events)[1:]))
        region.boundary = dict(completion_policy='all_retained_occurrences_complete', async_protocol=dict(actions=()))
        region.assumptions = ['finite_task_variant_cost_serialized']
        region.status = 'completed'
        regions[rid] = region
        item = dict(kind='region', region_ref=rid)
        # Only costs are averaged here. The solved protocol prefix/drain stays
        # intact; all finite regions execute outside the recurring pipeline.
        if part == 'prefix':
            index = next((i for i, x in enumerate(placement['items'])
                          if x.get('region_ref') in regions and regions[x['region_ref']].kind == 'pipeline'), 0)
            placement['items'].insert(index, item)
        else:
            placement['items'].append(item)
    spec['finite_work_ledger'] = tuple(evidence)
