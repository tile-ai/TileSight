"""Source-only model and independent CUPTI capture; no production changes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('relu', 'sum'), required=True)
    parser.add_argument('--rows', type=int, required=True)
    parser.add_argument('--columns', type=int, default=8192)
    parser.add_argument('--mode', choices=('model', 'capture'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.environ['TILELANG_DISABLE_CACHE'] = '1'
    import torch
    import tilelang
    from tileops.kernels.elementwise import ReluFwdKernel
    from tileops.kernels.reduction.reduce import ReduceKernel
    from tilesight_for_tilelang._tileops.entry_provider import (
        SUPPORTED_TILEOPS_REVISION, TileOpsEntryProviderV1,
    )

    kernel = (ReluFwdKernel(args.rows * args.columns, torch.float16)
              if args.case == 'relu' else
              ReduceKernel(args.rows, args.columns, 'sum', torch.float16))
    resolution = TileOpsEntryProviderV1(
        tileops_revision=SUPPORTED_TILEOPS_REVISION).resolve(kernel)
    if resolution.status != 'single':
        raise RuntimeError(f'entry {resolution.status}: {resolution.diagnostics}')
    candidate = resolution.candidates[0]
    parameters = {k: v for k, v in vars(kernel).items() if type(v) in (int, bool, str)}
    parameters.update(kernel.config)
    parameters.update(candidate.builder_kwargs)
    root = Path(__file__).resolve().parents[2]
    record = {
        'case': args.case, 'rows': args.rows, 'columns': args.columns,
        'dtype': 'float16', 'config': dict(kernel.config), 'parameters': parameters,
        'kernel_class': f'{type(kernel).__module__}.{type(kernel).__qualname__}',
        'primfunc_sha256': hashlib.sha256(candidate.prim_func.script().encode()).hexdigest(),
        'tilelang_version': tilelang.__version__, 'torch_version': torch.__version__,
        'adapter_source_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted((root / 'src').rglob('*.py'))},
        'measurement': {'warmup': 5, 'captures': 20, 'seed': 20260909,
                        'cache_policy': 'same_address_after_warmup_no_flush',
                        'timing_source': 'CUPTI Activity via Nsight Systems',
                        'cuda_events': False, 'cache_disabled': True},
    }

    def device():
        return subprocess.check_output([
            'nvidia-smi', '-i', os.environ['CUDA_VISIBLE_DEVICES'],
            '--query-gpu=uuid,name,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu',
            '--format=csv'], text=True).strip()

    if args.mode == 'model':
        from tilesight_for_tilelang.source_profile import profile_source_primfunc
        record['profile'] = profile_source_primfunc(
            candidate.prim_func, kernel_id=f'{args.case}.{args.rows}x{args.columns}',
            model_parameters=parameters, specialization=parameters).payload()
    else:
        torch.manual_seed(20260909)
        shape = ((args.rows * args.columns,) if args.case == 'relu'
                 else (args.rows, args.columns))
        x = torch.randn(shape, dtype=torch.float16, device='cuda')
        actual = kernel(x)
        reference = torch.relu(x) if args.case == 'relu' else x.float().sum(-1).half()
        rtol, atol = ((0., 0.) if args.case == 'relu' else (0.002, 0.125))
        torch.testing.assert_close(actual, reference, rtol=rtol, atol=atol)
        record['correctness'] = {'passed': True, 'rtol': rtol, 'atol': atol,
                                 'max_abs_error': (actual.float() - reference.float()).abs().max().item()}
        del reference
        for _ in range(5):
            actual = kernel(x)
        torch.cuda.synchronize()
        record['device_before'] = device()
        torch.cuda.cudart().cudaProfilerStart()
        for _ in range(20):
            actual = kernel(x)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        record['device_after'] = device()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True,
                                     default=lambda x: dict(x) if isinstance(x, Mapping) else str(x)) + '\n')
    print(json.dumps({'case': args.case, 'rows': args.rows, 'mode': args.mode,
                      'result': record.get('correctness', record.get('profile', {}).get('results'))}), flush=True)


if __name__ == '__main__':
    main()
