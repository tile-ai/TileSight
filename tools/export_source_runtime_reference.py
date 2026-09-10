"""Observe existing source-model calls for one frozen TileOps case.

Read-only diagnostic: retains the actual cost calls and their contexts, with no
changes to inputs, cost models, timings or kernel implementation. Uses the
existing dispatch worker, not a new capture path. Run in a separate process.
"""
from __future__ import annotations

import argparse
import json
import runpy
import sys
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--input-values', type=Path, help='Explicit external input contents, using the public profile JSON format')
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding='utf-8'))
    args.output.mkdir(parents=True, exist_ok=False)
    import tilesight_for_tilelang.source_profile as public
    from tilesight_for_tilelang.backends.tilesight_h200 import native, periodic
    from tilesight_for_tilelang.vnext_codec import encode_analysis_plan_bundle

    calls = []
    originals = []
    for module in (native, periodic):
        for name in ('bind_source_operation_costs', 'bind_source_memory_costs'):
            original = getattr(module, name)
            originals.append((module, name, original))

            def observe(*pos, _fn=original, _site=module.__name__ + '.' + name, **kw):
                result = _fn(*pos, **kw)
                calls.append({'call_site': _site,
                    'context': {k: v for k, v in kw.items() if k not in ('source_root',)},
                    'digest': result.digest(), 'result': result.payload()})
                return result

            setattr(module, name, observe)
    original_profile = public.profile_source_primfunc

    def profile(*pos, **kw):
        if args.input_values is not None:
            kw['input_values'] = json.loads(args.input_values.read_text(encoding='utf-8'))
        result = original_profile(*pos, **kw)
        value = {'profile': result.payload(), 'cost_calls': calls,
                 'bundle': encode_analysis_plan_bundle(result.source_dag.bundle),
                 'original_bundle': None if result.original_source_dag is None else encode_analysis_plan_bundle(result.original_source_dag.bundle)}
        (args.output / 'reference.json').write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=encode), encoding='utf-8')
        return result

    public.profile_source_primfunc = profile
    saved_argv = sys.argv
    sys.argv = ['large_tileops_scan_worker.py', '--output', str(args.output / 'observation.json'),
                '--overrides', json.dumps(baseline['parameter_overrides']), baseline['test_id']]
    try:
        runpy.run_path(str(Path(__file__).with_name('large_tileops_scan_worker.py')), run_name='__main__')
    finally:
        sys.argv = saved_argv
        public.profile_source_primfunc = original_profile
        for module, name, original in originals:
            setattr(module, name, original)


def encode(value):
    if isinstance(value, Mapping):
        return dict(value)
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    raise TypeError(type(value).__name__)


if __name__ == '__main__':
    main()
