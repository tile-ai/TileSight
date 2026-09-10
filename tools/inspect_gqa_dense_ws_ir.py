"""Capture the pinned official dense-WS builder's high-level TIR, without compilation."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
import traceback
from collections import Counter
from dataclasses import asdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tileops-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--analyze', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.tileops_root / 'src'))
    record = {'tileops_revision': '7435f7411ec797075a9f08c3b6d08f41feb01071',
              'scope': 'builder.get_tir only; no compile, launch or timing',
              'specialization': {'B': 1, 'H': 16, 'Hkv': 4, 'D': 64,
                                 'is_causal': False, 'sm_scale': 0.125,
                                 'softcap': 0.0, 'dtype': 'float16'},
              'runtime_shapes': {'seq_len_q': 8192, 'seq_len_kv': 8192},
              'fuse_rope': False}
    try:
        import tilelang
        import tilelang.language as T
        record['tilelang'] = {'version': tilelang.__version__, 'file': tilelang.__file__,
                              'has_ws': hasattr(T, 'ws')}
        from tileops.kernels.attention.gqa_dense import _gqa_dense_ws_kernel
        factory = _gqa_dense_ws_kernel.__wrapped__
        record['factory_type'] = str(type(factory))
        record['get_tir_signature'] = str(inspect.signature(factory.get_tir))
        source = args.tileops_root / 'src/tileops/kernels/attention/gqa_dense.py'
        record['source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
        prim = factory.get_tir(**record['specialization'])
        script = prim.script()
        (args.output / 'kernel.tir.txt').write_text(script, encoding='utf-8')
        record['tir_sha256'] = hashlib.sha256(script.encode()).hexdigest()
        record['status'] = 'tir_captured'
        if args.analyze:
            from tilesight_for_tilelang.branch_partition import infer_warp_specialized_partitions
            from tilesight_for_tilelang.source_dag import build_source_dag
            from tilesight_for_tilelang.vnext_codec import encode_analysis_plan_bundle
            dag = build_source_dag(prim, kernel_id='GQADenseWsKernel',
                                   specialization=record['runtime_shapes'], source_ref=str(source))
            encoded = encode_analysis_plan_bundle(dag.bundle)
            (args.output / 'bundle.json').write_text(
                json.dumps(encoded, indent=2, default=str) + '\n', encoding='utf-8')
            record['assessment'] = asdict(dag.assessment)
            record['periodic_readiness'] = asdict(dag.periodic_readiness)
            record['semantic_calls'] = dict(Counter(op.call_identity for op in dag.bundle.semantic.operations))
            record['semantic_controls'] = dict(Counter(c.kind for c in dag.bundle.semantic.controls))
            record['actors'] = [asdict(a) for a in dag.graph.actors]
            record['source_thread_partitions'] = [
                asdict(p) for p in infer_warp_specialized_partitions(dag.bundle.semantic)]
            record['pipeline_buffers'] = [asdict(b) for b in dag.graph.pipeline_buffers]
            record['thread_conditions'] = [
                {'id': c.id, 'condition_expr_id': c.condition_expr_id,
                 'true_region_id': c.true_region_id, 'false_region_id': c.false_region_id}
                for c in dag.bundle.semantic.controls if c.kind == 'conditional_branch']
    except Exception as error:
        record.update(status='failed', error_type=type(error).__name__, error=str(error),
                      traceback=traceback.format_exc())
    (args.output / 'capture.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(record, indent=2))
    return 0 if record['status'] == 'tir_captured' else 1


if __name__ == '__main__':
    raise SystemExit(main())
