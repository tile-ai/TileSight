"""Diagnostic only: official resident scheduler on frozen periodic Work/edges."""

import argparse
import json
from pathlib import Path

from tilesight_for_tilelang.backends.tilesight_h200.capabilities import load_official_tilesight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.profile.read_text())
    data = payload['tilesight_periodic']['source_pipeline']
    loaded = load_official_tilesight()
    s = loaded.modules['tilesight.fused_op_pipeline_wave.periodic_schedule']
    from tilesight.tilesight_new_api.resident_schedule import (
        ResidentScheduleConfig, ResourceScope, schedule_resident_ctas,
    )
    costs = data['costs']
    by_instance = {r['instance_id']: r['timing'] for r in costs['timing_instances']}
    folded = costs['periodic_projection']
    phases = []
    for node in folded['nodes']:
        timing = by_instance[node['representative_instance_id']] if node['workload_owner'] else None
        phases.append(s.Phase(node['id'], timing['latency'] if timing else 0.,
                              tuple(s.ResourceUse(r['resource'], r['service_time'], r['offset'])
                                    for r in timing['resources'] if r['service_time'] > 0) if timing else ()))
    dag = s.PeriodicDAG(tuple(phases), tuple(
        s.Dependency(e['source_id'], e['target_id'], e['iteration_distance'],
                     0. if e['source_endpoint']=='start' else None, e['reason'])
        for e in folded['edges']))
    orders = data['source_order_candidate']['resource_orders']
    rows = []
    for policy in ('fixed', 'round_robin', 'cta_major'):
        config = ResidentScheduleConfig(
            resident_ctas=2,
            resource_scopes={r: ResourceScope.SM_SHARED for r in orders},
            order_policies=(policy,),
            fixed_orders={r: tuple((cta, name) for name in names for cta in range(2))
                          for r, names in orders.items()} if policy=='fixed' else {},
            search_config=s.SearchConfig(max_exact_orderings=1),
        )
        try:
            result = schedule_resident_ctas(dag, config)
            row = dict(policy=policy, best_group_period_s=result.best.group_period,
                       worst_group_period_s=result.worst.group_period,
                       best_per_cta_logical_ii_s=result.best.group_period/data['logical_iterations_per_period'],
                       search_complete=result.search_complete,
                       candidates=result.candidates_explored)
        except Exception as exc:
            row = dict(policy=policy, error_type=type(exc).__name__, error=str(exc))
        rows.append(row)
        print(row, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(
        scope='CPU diagnostic; frozen cost; all resources share the per-SM service budget, including the previously SM-apportioned DDR/L2; not full-kernel prediction or a changed production policy',
        input=str(args.profile), single_cta_logical_ii_s=data['best_logical_ii_s'],
        policies=rows), indent=2))


if __name__ == '__main__':
    main()
