"""Audit the new averaging contract against detached, previously audited totals.

This checks arithmetic/owner repetition only. Source aggregates are not event
equivalence classes, and choosing a task here does not authorize protocol entry.
"""
import argparse
import json
from collections import Counter
from pathlib import Path


def audit(payload, selected_task):
    from tilesight_for_tilelang.progress import fact
    from tilesight_for_tilelang.semantics.model_facts import Quantity
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.template.contracts import Population, OwnerDomain, Component
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.template.repetition import plan_repetition
    from tilesight_for_tilelang.semantics.workload.ws_ledger.averaging import allocate_average
    result = []
    for scope in payload['scopes']:
        root = scope['scope_id'] + ':audit-owner:root'
        contexts, parents = {}, {}
        def owner_key(role, axes): return json.dumps([role,list(axes)],separators=(',',':'))
        for source in scope['sources']:
            axes = source['task_axes']
            for depth in range(1,len(axes)+1):
                identity = owner_key(source['role_ref'],axes[:depth])
                parents[identity] = root if depth==1 else owner_key(source['role_ref'],axes[:depth-1])
                contexts.setdefault(identity,set()).update(tuple(t[:depth]) for t in source['owned_tasks'])
        owners = (OwnerDomain(root,None,((),)), *(
            OwnerDomain(identity,parents[identity],tuple(sorted(coords))) for identity,coords in contexts.items()))
        population = Population(scope['scope_id'],owners,())
        plan = plan_repetition(population)
        rows = {r['instance_id']:r for r in scope['rows']}
        allocations = []
        selection_issues = []
        for i, source in enumerate(scope['sources']):
            axes = source['task_axes']
            identity = owner_key(source['role_ref'],axes) if axes else root
            coordinate = tuple(selected_task[:len(axes)])
            legal = len(coordinate)==len(axes) and coordinate in {tuple(t) for t in source['owned_tasks']}
            if not legal:
                selection_issues.append((i,'audit_task_not_in_owned_population'))
            selected = [rows[r] for r in source['row_ids'] if tuple(rows[r]['task_coordinates'] or ())==coordinate]
            counts = [r['invocation_count'] for r in selected]
            # Protocol-only rows have no workload invocation count. They remain
            # references and never acquire averaged arrivals or thresholds.
            protocol_only = not source['total_quantities']
            count = 0 if protocol_only else None if not legal or any(n is None for n in counts) else sum(counts)
            component = Component('aggregate-arithmetic:'+str(i),source['source_id'],source['role_ref'],source['phase'],identity)
            allocation = allocate_average(component,tuple(Quantity(**{k:v for k,v in q.items() if k!='type'})
                for q in source['total_quantities']),plan,count)
            allocations.append(allocation)
        issues = Counter(code for a in allocations for code in a.issues)
        result.append(dict(scope_id=scope['scope_id'], selected_task=selected_task,
            status='partial' if plan.status!='complete' or issues or selection_issues or scope['issues']
                or any(r['issues'] for r in scope['rows']) or any(s['issues'] for s in scope['sources']) else 'complete',
            protocol_entry='not_bound', production_route='unchanged',
            audit_basis='detached_source_totals; no_event_equivalence_or_timing_claim',
            upstream_issues=dict(scope=scope['issues'],rows=[(r['instance_id'],r['issues']) for r in scope['rows'] if r['issues']],
                sources=[(s['source_id'],s['issues']) for s in scope['sources'] if s['issues']]),
            repetition=fact(plan),allocations=fact(tuple(allocations)),
            allocation_issues=dict(issues),selection_issues=selection_issues,
            aggregate_count=len(allocations)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ledger',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--task',type=int,nargs='*',default=[])
    args = parser.parse_args()
    payload = json.loads(args.ledger.read_text())
    result = audit(payload,tuple(args.task))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps([{k:s[k] for k in ('status','selected_task','aggregate_count','allocation_issues','selection_issues')}
                      for s in result]))


if __name__ == '__main__': main()
