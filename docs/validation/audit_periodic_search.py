"""Read-only replay of frozen Program tables; no production policy changes.

Run with the adapter checkout on PYTHONPATH and TILESIGHT_SOURCE_ROOT set.
Instrumentation only observes original scheduler calls and re-raises errors.
The alternative candidate is evaluated separately, not returned to analyze.
"""
import argparse
from collections import Counter, deque
from dataclasses import asdict
import heapq
import json
from pathlib import Path
import time

from tilesight_for_tilelang import backend
from tilesight_for_tilelang.semantics.program_binding.analysis import analyze_table
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import AnalyzableProgramTable


def audit(report, ts, arch):
    from tilesight.modeling._pipeline import periodic_schedule as ps
    import tilesight.modeling.native_executor as ne
    table = AnalyzableProgramTable.from_payload(report['program_table'])
    original_schedule, original_evaluate = ne.schedule_periodic_dag, ps._evaluate_ordering
    active, failures = [], []

    def observe_evaluate(dag, base, orders, config, minimum_ii=0.):
        key = ','.join(sorted(orders))
        try:
            value = original_evaluate(dag, base, orders, config, minimum_ii)
        except Exception as error:
            if active:
                active[-1]['attempts'][key + ' | ' + str(error)] += 1
            raise
        if active:
            active[-1]['attempts'][key + ' | feasible'] += 1
        return value

    def observe_schedule(dag, config=None, **kwargs):
        record = {'dag': dag, 'config': config or ps.SearchConfig(), 'attempts': Counter()}
        active.append(record)
        try:
            return original_schedule(dag, config, **kwargs)
        except Exception as error:
            record['error'] = str(error)
            failures.append(record)
            raise
        finally:
            active.pop()

    ne.schedule_periodic_dag, ps._evaluate_ordering = observe_schedule, observe_evaluate
    result = {}
    try:
        analyze_table(table, ts, arch)
        result['replay_error'] = None
    except Exception as error:
        result['replay_error'] = {'type': type(error).__name__, 'message': str(error)}
    finally:
        ne.schedule_periodic_dag, ps._evaluate_ordering = original_schedule, original_evaluate

    source_rows = {'op_' + str(i): row for i, row in enumerate(table.operations)}
    def describe(name):
        row = source_rows.get(name)
        return {'name': name, 'actor': row.actor, 'primitive': asdict(row.primitive),
                'source_id': row.source_id} if row else {'name': name}

    result['failed_regions'] = []
    for failure in failures:
        dag, config = failure['dag'], failure['config']
        idx = {p.name: i for i, p in enumerate(dag.phases)}
        base = ps._dependency_constraints(dag, idx) + ps._token_constraints(dag, idx)[0]
        resources = ps._resource_uses(dag)
        n = len(dag.phases)
        adjacent = [set() for _ in range(n)]
        indegree = [0] * n
        for edge in base:
            if edge.iteration_distance == 0 and edge.source != edge.target and edge.target not in adjacent[edge.source]:
                adjacent[edge.source].add(edge.target)
                indegree[edge.target] += 1
        ready = [i for i, degree in enumerate(indegree) if degree == 0]
        heapq.heapify(ready)
        order = []
        while ready:
            i = heapq.heappop(ready)
            order.append(i)
            for j in sorted(adjacent[i]):
                indegree[j] -= 1
                if indegree[j] == 0:
                    heapq.heappush(ready, j)
        row = {'phase_count': n, 'base_constraint_count': len(base),
               'iteration_offsets': sorted({p.iteration_offset for p in dag.phases}),
               'resource_use_counts': {r: len(refs) for r, refs in resources.items()},
               'attempts': dict(failure['attempts']), 'topology_complete': len(order) == n,
               'flattened_phases': [p.name for p in dag.phases], 'default_order_conflicts': []}
        for resource, refs in resources.items():
            # First default template for these non-fixed resources is phase order.
            for edge in ps._resource_constraints(resource, refs, dag.phases):
                if edge.iteration_distance != 0 or edge.weight <= 0:
                    continue
                pending, seen = deque([(edge.target, [edge.target])]), {edge.target}
                path = None
                while pending:
                    current, chain = pending.popleft()
                    if current == edge.source:
                        path = chain
                        break
                    for j in sorted(adjacent[current]):
                        if j not in seen:
                            seen.add(j)
                            pending.append((j, chain + [j]))
                if path:
                    row['default_order_conflicts'].append({
                        'resource': resource, 'resource_edge': edge.label,
                        'dependency_path': [describe(dag.phases[i].name) for i in path]})
                    break
        if len(order) == n:
            rank = {v: i for i, v in enumerate(order)}
            fixed = {o.resource: o.phases for o in dag.fixed_resource_orders}
            names = {r: fixed.get(r, tuple(dag.phases[x.phase_index].name for x in
                         sorted(refs, key=lambda x: rank[x.phase_index]))) for r, refs in resources.items()}
            row['candidate_orders'] = names
            try:
                witness = ps.evaluate_resource_ordering(dag, names)
                row['candidate_feasible'] = True
                row['candidate_ii_s'] = witness.ii
            except Exception as error:
                row['candidate_feasible'] = False
                row['candidate_error'] = str(error)
        result['failed_regions'].append(row)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', help='Replay one case, allowing isolated parallel audits')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ts = backend.load()
    arch = backend.arch(ts)
    summary = []
    for path in sorted(args.scan.glob('*/report/report.json')):
        if args.case and path.parent.parent.name != args.case:
            continue
        report = json.loads(path.read_text())
        failure = report.get('failure') or {}
        if 'no feasible periodic resource ordering found' not in failure.get('message', ''):
            continue
        start = time.monotonic()
        row = audit(report, ts, arch)
        row.update(case=path.parent.parent.name, seconds=time.monotonic() - start)
        (args.output / (row['case'] + '.json')).write_text(json.dumps(row, indent=2))
        brief = {'case': row['case'], 'seconds': row['seconds'], 'replay_error': row['replay_error'],
                 'regions': [{k: v for k, v in r.items() if k not in
                              ('default_order_conflicts', 'candidate_orders', 'flattened_phases')}
                             for r in row['failed_regions']]}
        summary.append(brief)
        if not args.case:
            (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(row['case'], row['seconds'], [r.get('candidate_feasible') for r in row['failed_regions']], flush=True)


if __name__ == '__main__':
    main()
