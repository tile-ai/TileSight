"""Exercise the default staged route while prohibiting finite WS fallback."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--case', action='append', default=[])
    parser.add_argument('--example', action='append', choices=('gemm', 'gqa', 'gelu', 'sum'))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    from examples.run import request
    from tilesight_for_tilelang.staged import profile_staged_request
    from tilesight_for_tilelang.semantics.program_binding.reporting import write_staged_bundle
    from tilesight_for_tilelang.entry import ResolvedKernel
    from math import isclose
    summaries = {}

    def record(name, profile):
        payload = write_staged_bundle(profile, args.output_dir/name)
        records = payload['ws_projection']
        output = payload['pipeline_output']
        assert output['schema'] == 'tilesight-pipeline-output/v1'
        assert output['summary']['plan_count'] == len(output['plans'])
        assert 'P2-output' in payload['passes'] and 'P3-input' not in payload['passes']
        assert all(p['representation'] in ('symbolic_ws_event_domains', 'periodic_ws_template') and
                   p['summary']['finite_main_loop_materialized'] is False for p in records)
        result = dict(status=payload['status'], failure=payload['failure'], estimate=payload['estimate'],
            ws_scopes=[dict(scope_id=p['scope_id'], summary=p['summary'],
                backend_diagnostics={code:len(refs) for code, refs in p['backend_diagnostics']},
                upstream=p['upstream'], coordinate_inventory_issues=p['issues'],
                requirements=p['requirements']) for p in records], requirements=payload['requirements'])
        summaries[name] = result
        (args.output_dir/'summary.json').write_text(json.dumps(summaries, indent=2), encoding='utf-8')
        print(name, json.dumps(dict(status=result['status'], failure=result['failure'], estimate=result['estimate'],
            ws_scopes=[dict(summary=s['summary'], backend_diagnostics=s['backend_diagnostics'])
                       for s in result['ws_scopes']])), flush=True)
        return payload

    with patch('tilesight_for_tilelang.semantics.ws_projection.finite.build_finite_mapping',
               side_effect=AssertionError('default entry must not materialize WS main loops')), \
         patch('tilesight_for_tilelang.semantics.ws_projection.finite_reference.project_timing',
               side_effect=AssertionError('default entry must not use finite timing')):
        for name in args.example or ('gemm', 'gqa', 'gelu', 'sum'):
            payload = record(name, profile_staged_request(request(name)))
            assert payload['failure'] is None, (name, payload['failure'])
            if name == 'gqa':
                assert payload['status'] == 'pending' and payload['estimate'] is None
                assert payload['ws_projection'] and payload['requirements']
            elif name == 'gemm':
                assert payload['status'] == 'complete'
                assert payload['estimate']['kernel_body_s'] > 0
                assert not payload['requirements']
                assert all(p['timing_projection'] == 'allocated' for p in payload['ws_projection'])
                assert (args.output_dir/name/'trace.perfetto.json').is_file()
            else:
                baseline_us = {'gelu':126.7032036458077, 'sum':43.63539435386268}[name]
                assert payload['status'] == 'complete'
                assert isclose(payload['estimate']['kernel_body_s']*1e6, baseline_us, rel_tol=1e-12)
                assert (args.output_dir/name/'trace.perfetto.json').is_file()
        if args.case:
            from tools.tileops_cases.core import load_suite, build_source, bindings
            suite, _ = load_suite()
            cases = {c['id']:c for c in suite['cases']}
            for identity in args.case:
                case = cases[identity]
                jit, prim = build_source(case)
                configs = dict(getattr(jit, 'pass_configs', None) or {})
                kernel = SimpleNamespace(target_arch=case['target']['architecture'], bindings=bindings(case, prim))
                resolved = ResolvedKernel(prim, tuple(configs.items()), 'fixture_jit', 'fixture', identity)
                # Only the fixture loader replaces entry resolution. Every pass,
                # projection and report below is the production staged path.
                with patch('tilesight_for_tilelang.entry.resolve', return_value=resolved):
                    record(identity, profile_staged_request(kernel))


if __name__ == '__main__':
    main()
