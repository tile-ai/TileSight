"""Independent CUPTI cache-condition controls; never feeds timings into costs."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time


def device():
    return subprocess.check_output([
        'nvidia-smi', '-i', os.environ['CUDA_VISIBLE_DEVICES'],
        '--query-gpu=uuid,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu',
        '--format=csv,noheader'], text=True).strip()


def capture(args):
    os.environ['TILELANG_DISABLE_CACHE'] = '1'
    import torch
    from tileops.kernels.elementwise import ReluFwdKernel
    from tileops.kernels.reduction.reduce import ReduceKernel
    from tilesight_for_tilelang._tileops.entry_provider import SUPPORTED_TILEOPS_REVISION, TileOpsEntryProviderV1
    k = (ReduceKernel(16384, 8192, 'sum', torch.float16) if args.case == 'sum'
         else ReluFwdKernel(2**27, torch.float16))
    entry = TileOpsEntryProviderV1(tileops_revision=SUPPORTED_TILEOPS_REVISION).resolve(k)
    if entry.status != 'single':
        raise ValueError(entry.status)
    prim = entry.candidates[0].prim_func
    torch.manual_seed(20260909)
    shape = (16384, 8192) if args.case == 'sum' else (2**27,)
    x = torch.randn(shape, dtype=torch.float16, device='cuda')
    result = k(x)
    reference = x.float().sum(-1).half() if args.case == 'sum' else torch.relu(x)
    rtol, atol = ((.002, .125) if args.case == 'sum' else (0., 0.))
    torch.testing.assert_close(result, reference, rtol=rtol, atol=atol)
    error = (result.float() - reference.float()).abs().max().item()
    del reference
    inputs = [x.clone() for _ in range(20)] if args.policy == 'rotate' else [x] * 20
    scrub = torch.empty(512 << 20, dtype=torch.uint8, device='cuda') if args.policy == 'scrub' else None
    if scrub is not None:
        scrub.fill_(1)
    pointers = [v.data_ptr() for v in inputs]
    if args.policy == 'rotate' and len(set(pointers)) != 20:
        raise ValueError('rotation buffers overlap')
    for _ in range(5):
        result = k(x)
    torch.cuda.synchronize()
    before = device()
    torch.cuda.cudart().cudaProfilerStart()
    for i, value in enumerate(inputs):
        if args.policy == 'sync':
            torch.cuda.synchronize()
        if scrub is not None:
            scrub.fill_(i + 1)
            torch.cuda.synchronize()
        result = k(value)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    record = {'case': args.case, 'policy': args.policy, 'shape': shape, 'dtype': 'float16',
              'kernel_class': type(k).__module__ + '.' + type(k).__qualname__,
              'config': k.config, 'primfunc_sha256': hashlib.sha256(prim.script().encode()).hexdigest(),
              'warmup': 5, 'captures': 20, 'seed': 20260909,
              'input_addresses': pointers, 'scrub_bytes': 0 if scrub is None else scrub.numel(),
              'device_before': before, 'device_after': device(),
              'correctness': {'passed': True, 'rtol': rtol, 'atol': atol, 'max_abs_error': error},
              'cuda_events': False, 'cupti_source': 'Nsight Systems kernel Activity end-start'}
    args.output.write_text(json.dumps(record, indent=2) + '\n')


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for case in ('sum', 'relu'):
        for policy in args.policies:
            for session in (1, 2, 3):
                prefix = output / f'{case}-{policy}-s{session}'
                command = ['nsys', 'profile', '--trace=cuda', '--sample=none', '--cpuctxsw=none',
                           '--capture-range=cudaProfilerApi', '--capture-range-end=stop',
                           '--force-overwrite=false', '--output', str(prefix), sys.executable, __file__,
                           '--case', case, '--policy', policy, '--output', str(prefix) + '.json']
                stop = threading.Event()
                samples = []

                def monitor():
                    while not stop.is_set():
                        samples.append({'time': time.time(), 'device': device()})
                        stop.wait(.5)

                thread = threading.Thread(target=monitor)
                thread.start()
                try:
                    with Path(str(prefix) + '.log').open('w') as log:
                        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                finally:
                    stop.set()
                    thread.join()
                    Path(str(prefix) + '.monitor.json').write_text(json.dumps(samples, indent=2))
                if process.returncode:
                    print(json.dumps({'case': case, 'policy': policy, 'session': session,
                                      'error': process.returncode}), flush=True)
                    continue
                with Path(str(prefix) + '.export.log').open('w') as log:
                    subprocess.run(['nsys', 'export', '--type=sqlite', '--output',
                                    str(prefix) + '.sqlite', str(prefix) + '.nsys-rep'],
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
                with sqlite3.connect(str(prefix) + '.sqlite') as db:
                    records = db.execute(
                        'SELECT s.value,end-start,gridX,blockX FROM CUPTI_ACTIVITY_KIND_KERNEL k '
                        'JOIN StringIds s ON k.demangledName=s.id ORDER BY start').fetchall()
                target = [r[1] / 1000 for r in records if r[0] == 'main_kernel']
                if len(target) != 20:
                    raise ValueError(f'expected 20 target kernels, got {len(target)}')
                from statistics import median
                print(json.dumps({'case': case, 'policy': policy, 'session': session,
                                  'median_us': median(target), 'all_kernel_counts': dict(Counter(r[0] for r in records))}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-all', action='store_true')
    parser.add_argument('--case', choices=('sum', 'relu'))
    parser.add_argument('--policy', choices=('warm', 'rotate', 'scrub', 'sync'))
    parser.add_argument('--policies', nargs='+', choices=('warm', 'rotate', 'scrub', 'sync'),
                        default=('warm', 'rotate', 'scrub'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.run_all:
        run(args)
    else:
        if not args.case or not args.policy:
            parser.error('capture requires --case and --policy')
        capture(args)
