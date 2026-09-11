"""Join frozen model predictions to independent CUPTI sessions; no fitting."""

import argparse
from dataclasses import asdict
import hashlib
import json
from math import prod
from pathlib import Path
from statistics import median

from tileops_cupti_validation import read_cupti_kernel_statistics


def residency_sensitivity(profile):
    """Change one official grid input only, as a labelled diagnostic scenario."""
    from tilesight_for_tilelang.backends.tilesight_h200.capabilities import load_official_tilesight
    loaded = load_official_tilesight()
    ir = loaded.modules['tilesight.tilesight_new_api.ir']
    front = loaded.modules['tilesight.tilesight_new_api.frontend']
    regions = loaded.modules['tilesight.tilesight_new_api.regions']
    native = loaded.modules['tilesight.tilesight_new_api.native_executor']
    arch = loaded.modules['tilesight.arch.h200_sxm'].H200_SXM().set_to_microbench()
    source = profile['tilesight_native_latency']['source_pipeline']
    spatial = source['source_residency']
    frozen = source['grid_summaries'][0]['timing']
    timing = ir.Timing(frozen['latency'], tuple(ir.ResourceTiming(**r) for r in frozen['resources']))
    results = []
    for occupancy in (1, 2):
        kernel = front.Kernel('residency_sensitivity_only')
        launch = kernel.launch(work_grid=tuple(spatial['grid']), physical_grid=tuple(spatial['grid']),
                               threads=prod(spatial['block']), cluster=(1,), residency=occupancy,
                               scheduler='static', name='main')
        phase = launch.periodic('summary', iterations=1, stages=1).actor('cta').phase(
            'completion', work=ir.Work('source_finite_cta_summary'), timing=timing)
        result = native.model_native(kernel.build(), regions.PhaseRegion(phase), arch,
            native.NativeModelOptions(wave_policy='native', cost_source='phase_timing',
                                      boundary_policy='finite_witness', resident_ctas_per_sm=occupancy,
                                      multi_cta_policy='resource_bound', liveness_policy='report_static',
                                      kernel_launch_s=0., host_dispatch_s=0.))
        results.append(dict(resident_ctas_per_sm=occupancy, kernel_body_us=result.kernel_body_s*1e6,
                            waves=result.grid.waves, per_work_unit_us=result.per_work_unit_s*1e6,
                            scope='diagnostic input sensitivity, not measured occupancy or a corrected prediction'))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = []
    for n, cap, policy, model_name in (
        (8192, 0, 'rotating', 'result-8192'), (16384, 0, 'rotating', 'result-16384'),
        (8192, 50, 'rotating', 'result-softcap'), (8192, 0, 'same_address', 'result-8192')):
        model_file = args.models / model_name / 'profile.json'
        model = json.loads(model_file.read_text())
        gate = json.loads((args.models / model_name / 'gate.json').read_text())
        prediction = model['results']['kernel_body_latency']['seconds'] * 1e6
        sessions = []
        for session in (1, 2, 3):
            prefix = args.input / f'gqa-{n}-softcap{cap}-{policy}-s{session}'
            metadata = json.loads(Path(str(prefix)+'.json').read_text())
            if (metadata['source_sha256'] != gate['source_sha256']
                or metadata['tir_sha256'] != gate['tir_sha256']
                or metadata['specialization'] != gate['specialization']
                or metadata['input_values'] != gate['input_values']):
                raise ValueError(f'model/measurement identity mismatch: {prefix}')
            stats = read_cupti_kernel_statistics(str(prefix)+'.cuda_gpu_kern_sum.csv',
                                                 str(prefix)+'.cuda_gpu_trace.csv', expected_instances=20)
            if dict(stats.launch_signature)['GrdX'] != str(n//128) or dict(stats.launch_signature)['BlkX'] != '384':
                raise ValueError('unexpected launch shape')
            samples = json.loads(Path(str(prefix)+'.monitor.json').read_text())
            clocks = sorted({tuple(v.strip() for v in sample['output'].strip().split(',')[1:3]) for sample in samples})
            if any(sample['returncode'] != 0 for sample in samples):
                raise ValueError('device monitoring failed')
            sessions.append(dict(session=session, statistics=asdict(stats), metadata=metadata,
                                  median_us=stats.median_s*1e6, clocks=clocks,
                                  p90_minus_p10_over_median=(stats.p90_s-stats.p10_s)/stats.median_s))
        observed = median(s['median_us'] for s in sessions)
        spread = (max(s['median_us'] for s in sessions)-min(s['median_us'] for s in sessions))/observed
        stable = spread < .05 and all(s['p90_minus_p10_over_median'] < .05 and s['clocks'] == [('1500 MHz','3201 MHz')] for s in sessions)
        cases.append(dict(length=n, softcap=cap, policy=policy, model_us=prediction,
                          cupti_us=observed, error_fraction=prediction/observed-1,
                          within_10_percent=abs(prediction/observed-1)<=.10,
                          stable=stable, session_spread=spread, sessions=sessions,
                          model_sha256=hashlib.sha256(model_file.read_bytes()).hexdigest(),
                          model_grid=model['tilesight_native_latency']['source_pipeline']['source_residency'],
                          model_cta_timing=model['tilesight_native_latency']['source_pipeline']['grid_summaries'][0]['timing'],
                          residency_sensitivity=residency_sensitivity(model)))
    result = dict(schema_version='gqa-dense-ws-model-cupti-comparison/v1',
                  error_definition='model / median(three session medians) - 1',
                  scope='frozen official model vs kernel CUPTI Activity; no model or kernel changes',
                  cases=cases,
                  artifacts={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.input.iterdir()) if p.is_file()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    for case in cases:
        print({k: case[k] for k in ('length','softcap','policy','model_us','cupti_us','error_fraction','stable')})


if __name__ == '__main__':
    main()
