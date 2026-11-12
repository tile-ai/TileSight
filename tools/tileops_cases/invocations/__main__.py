"""Check, export or model fixed Op-to-kernel invocation scenarios."""
import argparse
import json
import os
from pathlib import Path

from ..run import write_json
from ..suite_registry import SUITES, suite_root
from .contracts import load_plans
from .execution import execute_plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'plan', 'run', 'list'))
    parser.add_argument('--suite', choices=SUITES, default='tileops-v0.1.0')
    parser.add_argument('--scenario', action='append')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--analysis', choices=('structure', 'staged'), default='structure')
    parser.add_argument('--timeout', type=float, default=600)
    parser.add_argument('--tilesight-source-root', default=os.environ.get('TILESIGHT_SOURCE_ROOT'))
    args = parser.parse_args(argv)
    root = suite_root(args.suite)
    if not (root / 'op_scenarios.yaml').is_file():
        parser.error('selected suite has no explicit Op scenarios')
    if args.timeout <= 0:
        parser.error('timeout must be positive')
    if args.mode == 'list':
        from .inventory import build_inventory, write_inventory
        if args.scenario:
            parser.error('list covers the complete manifest; --scenario is not supported')
        report = build_inventory(root)
        if args.output:
            write_inventory(report, args.output)
        print(json.dumps(report['summary'], indent=2))
        return 0
    plans = load_plans(root)
    if args.scenario:
        unknown = set(args.scenario) - {p['id'] for p in plans}
        if unknown:
            parser.error(f'unknown scenarios: {sorted(unknown)}')
        plans = [p for p in plans if p['id'] in args.scenario]
    if args.mode == 'check':
        print(json.dumps({'scenarios': [{'id': p['id'], 'invocations': len(p['invocations']),
                                        'digest': p['digest']} for p in plans]}, indent=2))
        return 0
    if args.output is None:
        parser.error('--output is required')
    args.output.mkdir(parents=True, exist_ok=False)
    if args.mode == 'plan':
        for plan in plans:
            write_json(args.output / f'{plan["id"]}.json', plan)
        return 0
    reports = [execute_plan(p, args.output / p['id'], suite=args.suite,
                            tilesight_source_root=args.tilesight_source_root, timeout=args.timeout,
                            analysis=args.analysis) for p in plans]
    summary = {'scenario_count': len(reports), 'analysis': args.analysis, 'op_latency': None,
               'results': [{'id': r['scenario_id'], 'status': r['status']} for r in reports]}
    write_json(args.output / 'summary.json', summary)
    print(json.dumps(summary, indent=2))
    return 0 if all(r['status'] == 'completed' for r in reports) else 3


if __name__ == '__main__':
    raise SystemExit(main())
