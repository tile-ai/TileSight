"""Replay captured semantic bundles through the formal source DAG backend, on CPU.

This is a regression tool, not a second profiler or a new TileOps entry bridge.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def canonical(value):
    """Compare the public JSON representation (tuples encode as arrays)."""
    return json.dumps(value, sort_keys=True, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from tilesight_for_tilelang.vnext_codec import decode_analysis_plan_bundle
    from tilesight_for_tilelang.source_dag import SourceDAG, assess_source_dag, assess_periodic_readiness
    from tilesight_for_tilelang.source_regions import build_execution_region_plan
    from tilesight_for_tilelang.backends.tilesight_h200 import periodic, native

    source_root = Path(__file__).resolve().parents[1]
    manifest = {'scope': 'CPU semantic-bundle replay; no runtime measurement', 'cases': [],
                'source_sha256': {str(p.relative_to(source_root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted((source_root / 'src').rglob('*.py'))}}
    for path in sorted(args.references.glob('*/reference.json')):
        data = json.loads(path.read_text())
        bundle = decode_analysis_plan_bundle(data['bundle'])
        source = SourceDAG(bundle, assess_source_dag(bundle), assess_periodic_readiness(bundle), None, None)
        profile = data['profile']
        quantity_matches_capture = None
        if profile.get('value_analysis') is not None:
            from tilesight_for_tilelang.source_value_analysis import prepare_source_values
            from tilesight_for_tilelang.vnext_codec import encode_analysis_plan_bundle

            if not data.get('original_bundle'):
                raise ValueError('Versioned value-analysis capture requires original_bundle')
            original = decode_analysis_plan_bundle(data['original_bundle'])
            raw = SourceDAG(original, assess_source_dag(original),
                            assess_periodic_readiness(original), None, None)
            root = next(r for r in bundle.semantic.regions if r.id == bundle.semantic.root_region_id)
            source, _, analysis = prepare_source_values(
                raw, root.source.details['workload_parameters'],
                root.source.details['workload_input_values'])
            quantity_matches_capture = (
                canonical(analysis.payload()) == canonical(profile['value_analysis'])
                and canonical(encode_analysis_plan_bundle(source.bundle)) == canonical(data['bundle']))
            if not quantity_matches_capture:
                raise ValueError(f'Quantity replay differs from capture: {path}')
        binding = profile['source_binding_context']
        context = dict(parameter_bindings=profile['entry']['model_parameters'],
                       buffer_shape_overrides={x['buffer_fact_id']: tuple(x['shape']) for x in binding['buffer_shapes']},
                       scalar_buffer_values={x['buffer_fact_id']: int(x['value']) for x in binding['scalar_buffer_values']})
        schedule = periodic.schedule_source_dag(source, **context)
        plan = build_execution_region_plan(source, parameter_bindings=context['parameter_bindings'],
                                           scalar_buffer_values=context['scalar_buffer_values'],
                                           lift_periodic_axes=schedule.status == 'complete')
        result = native.model_source_native_latency(source, **context, periodic_projection=schedule,
                                                    execution_region_plan=plan)
        row = {'case_id': path.parent.name,
               'reference_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
               'tilesight_periodic': schedule.payload(), 'tilesight_native_latency': result.payload()}
        (args.output / f'{path.parent.name}.json').write_text(
            json.dumps(row, indent=2, allow_nan=False), encoding='utf-8')
        manifest['cases'].append({'case_id': path.parent.name, 'status': result.status,
                                  'quantity_matches_capture': quantity_matches_capture,
                                  'native_matches_capture': canonical(result.payload()) == canonical(profile['tilesight_native_latency']),
                                  'periodic_matches_capture': canonical(schedule.payload()) == canonical(profile['tilesight_periodic'])})
        print(path.parent.name, result.status, flush=True)
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
