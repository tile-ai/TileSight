"""Run four frozen source-model cases and twelve independent CUPTI sessions."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


def main():
    root = Path(__file__).resolve().parents[2]
    output = root / 'relu-sum'
    output.mkdir(exist_ok=True)
    driver = root / 'experiments/drivers/source_relu_sum_comparison.py'
    for case in ('relu', 'sum'):
        for rows in (8192, 16384):
            stem = f'{case}-{rows}'
            base = [sys.executable, str(driver), '--case', case, '--rows', str(rows)]
            model = output / f'model-{stem}.json'
            if not model.exists():
                with (output / f'model-{stem}.log').open('w') as log:
                    subprocess.run(base + ['--mode', 'model', '--output', str(model)],
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
            for session in range(1, 4):
                prefix = output / f'capture-{stem}-s{session}'
                command = ['nsys', 'profile', '--trace=cuda', '--sample=none',
                           '--cpuctxsw=none', '--capture-range=cudaProfilerApi',
                           '--capture-range-end=stop', '--force-overwrite=false',
                           '--output', str(prefix)]
                command += base + ['--mode', 'capture', '--output', str(prefix) + '.json']
                monitor = []
                stopped = threading.Event()

                def sample():
                    while not stopped.is_set():
                        value = subprocess.check_output([
                            'nvidia-smi', '-i', os.environ['CUDA_VISIBLE_DEVICES'],
                            '--query-gpu=uuid,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu',
                            '--format=csv,noheader'], text=True).strip()
                        monitor.append({'time': time.time(), 'value': value})
                        stopped.wait(.5)

                thread = threading.Thread(target=sample)
                thread.start()
                try:
                    with Path(str(prefix) + '.log').open('w') as log:
                        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                finally:
                    stopped.set()
                    thread.join()
                    Path(str(prefix) + '.monitor.json').write_text(json.dumps(monitor, indent=2))
                print(json.dumps({'case': stem, 'session': session,
                                  'returncode': process.returncode}), flush=True)
                if process.returncode:
                    continue
                with Path(str(prefix) + '.export.log').open('w') as log:
                    subprocess.run(['nsys', 'export', '--type=sqlite', '--output',
                                    str(prefix) + '.sqlite', str(prefix) + '.nsys-rep'],
                                   stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    main()
