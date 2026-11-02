"""Audit the pass-report API's single P2-to-P3 contract on real fixtures."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', action='append', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    from tools.tileops_cases.core import load_suite, build_source, profile_case
    from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_output import PipelineOutput, PipelinePlan
    from tilesight_for_tilelang.semantics.scheduling_plan.composition import reduce_regions
    suite, _ = load_suite()
    cases = {c['id']:c for c in suite['cases']}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for identity in args.case:
        case = cases[identity]
        jit, prim = build_source(case)
        captured = []
        def inspect(output):
            assert type(output) is PipelineOutput
            assert all(type(p) is PipelinePlan for p in output.plans)
            captured.append(output)
            return reduce_regions(output)
        with patch('tilesight_for_tilelang.semantics.scheduling_plan.composition.reduce_regions', inspect):
            profile = profile_case(case, jit, prim, stop_after='region-composition')
        assert profile.stage_results['region-composition']['execution_status'] == 'completed', profile.refusal
        assert len(captured) == 1
        raw = profile.pipeline_analysis_report
        output = raw['output']
        for source in raw['ws_scopes']:
            plan = next(p for p in output['plans'] if p['scope_id'] == source['scope_id'])
            assert plan['findings'] == source
            assert plan['pipeline'] is None and plan['requirements']
        (args.output_dir/(identity+'.json')).write_text(json.dumps(profile.payload(),indent=2),encoding='utf-8')
        print(identity,json.dumps(output['summary']),flush=True)


if __name__ == '__main__':
    main()
