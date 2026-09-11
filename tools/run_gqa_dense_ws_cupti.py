"""Run three independent CUPTI sessions for each frozen GQA scenario."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from tileops_cupti_validation import read_cupti_kernel_statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tileops-root', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    driver = Path(__file__).with_name('measure_gqa_dense_ws_cupti.py')
    for length, softcap, policy in ((8192, 0, 'rotating'), (16384, 0, 'rotating'),
                                    (8192, 50, 'rotating'), (8192, 0, 'same_address')):
        for session in (1, 2, 3):
            prefix = args.output / f'gqa-{length}-softcap{softcap}-{policy}-s{session}'
            if Path(str(prefix) + '.statistics.json').exists():
                raise FileExistsError(prefix)
            command = ['nsys', 'profile', '--trace=cuda', '--sample=none', '--cpuctxsw=none',
                       '--capture-range=cudaProfilerApi', '--capture-range-end=stop',
                       '--force-overwrite=false', '--output', str(prefix), sys.executable,
                       str(driver), '--tileops-root', args.tileops_root,
                       '--length', str(length), '--softcap', str(softcap), '--policy', policy,
                       '--output', str(prefix)+'.json']
            monitor, stopped = [], threading.Event()

            def sample():
                while not stopped.is_set():
                    result = subprocess.run(['nvidia-smi', '-i', os.environ['CUDA_VISIBLE_DEVICES'],
                                             '--query-gpu=uuid,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu',
                                             '--format=csv,noheader'], capture_output=True, text=True)
                    monitor.append(dict(time=time.time(), returncode=result.returncode,
                                        output=result.stdout, error=result.stderr))
                    stopped.wait(.5)

            worker = threading.Thread(target=sample)
            worker.start()
            try:
                with Path(str(prefix)+'.log').open('w') as log:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            finally:
                stopped.set()
                worker.join()
                Path(str(prefix)+'.monitor.json').write_text(json.dumps(monitor, indent=2))
                Path(str(prefix)+'.command.json').write_text(json.dumps(command, indent=2))
            if result.returncode:
                raise RuntimeError(f'capture failed: {prefix}; see log')
            for report in ('cuda_gpu_kern_sum', 'cuda_gpu_trace'):
                with Path(str(prefix)+'.'+report+'.csv').open('w') as output:
                    subprocess.run(['nsys', 'stats', '--report', report, '--format', 'csv',
                                    str(prefix)+'.nsys-rep'], stdout=output, check=True)
            stats = read_cupti_kernel_statistics(
                str(prefix)+'.cuda_gpu_kern_sum.csv', str(prefix)+'.cuda_gpu_trace.csv',
                expected_instances=20)
            record = asdict(stats)
            record.update(length=length, softcap=softcap, policy=policy, session=session)
            Path(str(prefix)+'.statistics.json').write_text(json.dumps(record, indent=2))
            print(json.dumps(dict(case=prefix.name, median_us=stats.median_s*1e6,
                                  p10_us=stats.p10_s*1e6, p90_us=stats.p90_s*1e6)), flush=True)


if __name__ == '__main__':
    main()
