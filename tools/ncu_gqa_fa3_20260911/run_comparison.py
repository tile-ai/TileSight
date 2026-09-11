"""183-only, user-started NCU experiment. Not an adapter/model entry.

Run as ang.gao, not root. sudo asks for a password on the user's terminal.
Only the six NCU invocations (including their Python children) run as root.
No driver settings, clocks, reboot schedules or installed packages are changed.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/home/ang.gao/gqa-fa3-ncu-183-20260911-rOsF14')
PYTHON = '/home/ang.gao/miniforge3/envs/tilesight-tl012/bin/python'
NCU = '/usr/local/cuda/bin/ncu'
GPU = 'GPU-a4b256c9-c56a-0ef5-19fa-482196cc3274'
METRICS = [
    'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active',
    'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed',
    'sm__cycles_active.avg.pct_of_peak_sustained_elapsed',
    'sm__cycles_elapsed.avg.per_second',
    'gpu__time_duration.sum',
    'sm__warps_active.avg.pct_of_peak_sustained_active',
]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def readout(args):
    return subprocess.check_output(args, text=True).strip()

def device():
    text = readout(['nvidia-smi', '-i', GPU,
                   '--query-gpu=uuid,name,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu',
                   '--format=csv,nounits'])
    data = list(csv.DictReader(text.splitlines(), skipinitialspace=True))[0]
    return dict(raw=text, values=data)

def check_gpu():
    state = device()
    values = state['values']
    if int(values['clocks.current.sm [MHz]']) != 1500 or int(values['clocks.current.memory [MHz]']) != 3201:
        raise RuntimeError('Expected existing 1500/3201 MHz clock settings; nothing was changed.')
    apps = readout(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name', '--format=csv,noheader'])
    if any(line.startswith(GPU + ',') for line in apps.splitlines()):
        raise RuntimeError('Selected GPU has an existing compute process; stop without disturbing it.')
    return state

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true', help='Verify prepared files and GPU, without sudo or NCU.')
    args = parser.parse_args()
    if os.geteuid() == 0:
        raise RuntimeError('Run this launcher as ang.gao, not with sudo. It requests sudo only for NCU.')
    if Path(__file__).resolve().parent != ROOT:
        raise RuntimeError('This launcher is bound to the prepared experiment directory.')
    manifest = json.loads((ROOT / 'prepared-files.json').read_text())
    for relative, expected in manifest['sha256'].items():
        if sha(ROOT / relative) != expected:
            raise RuntimeError(f'Prepared input changed: {relative}')
    state = check_gpu()
    print(json.dumps(dict(prepared_files='verified', device=state), indent=2), flush=True)
    if args.check_only:
        return
    if not sys.stdin.isatty():
        raise RuntimeError('Run interactively in the server terminal so sudo can request your password.')
    subprocess.run(['sudo', '-v'], check=True)
    output = ROOT / ('results-' + datetime.now().astimezone().strftime('%Y%m%d-%H%M%S'))
    output.mkdir()
    print(f'Results: {output}', flush=True)
    env = [f'CUDA_VISIBLE_DEVICES={GPU}', f'PYTHONPATH={ROOT / "fa3"}',
           'PATH=/home/ang.gao/miniforge3/envs/tilesight-tl012/bin:/usr/local/cuda/bin:/usr/bin:/bin',
           'TILELANG_DISABLE_CACHE=1']
    result = dict(schema_version='gqa-fa3-ncu-183/v1', collector='Nsight Compute',
                  ncu_version=readout([NCU, '--version']), started_at=datetime.now().astimezone().isoformat(),
                  gpu_uuid=GPU, preparation=manifest, sessions=[],
                  measurement=dict(shape='B1,S8192,Hq16,Hkv4,D64', dtype='FP16', causal=False,
                                   warmup=10, captures_per_process=1, sessions_per_kernel=3,
                                   cache_control='none', clock_control='none', cuda_events=False,
                                   policy='fresh addresses after warmup', seed=20260910,
                                   note='NCU is authoritative; the reused GQA driver timing_source label describes its older nsys use.'))

    def save():
        (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')

    save()
    try:
        for session in range(1, 4):
            for name in ('gqa', 'fa3'):
                before = check_gpu()
                stem = output / f'{name}-s{session}'
                driver = stem.with_suffix('.json')
                report = stem.with_suffix('.ncu-rep')
                if name == 'gqa':
                    target = [PYTHON, str(ROOT / 'measure_gqa_dense_ws_cupti.py'),
                              '--tileops-root', str(ROOT / 'frozen-tileops'), '--length', '8192',
                              '--captures', '1', '--output', str(driver)]
                    pattern = 'regex:.*main_kernel.*'
                else:
                    target = [PYTHON, str(ROOT / 'measure_fa3_ncu.py'),
                              '--hopper-root', str(ROOT / 'fa3'), '--output', str(driver)]
                    pattern = 'regex:.*FlashAttnFwdSm90.*'
                command = ['sudo', '-n', '/usr/bin/env', *env, NCU, '--config-file', '0',
                           '--profile-from-start', 'off', '--launch-count', '1',
                           '--kernel-name-base', 'demangled', '--kernel-name', pattern,
                           '--clock-control', 'none', '--cache-control', 'none',
                           '--section', 'LaunchStats', '--section', 'Occupancy',
                           '--metrics', ','.join(METRICS), '--export', str(stem), *target]
                entry = dict(kernel=name, session=session, command=command, before=before)
                result['sessions'].append(entry)
                save()
                print(f'Running {name}, session {session}/3', flush=True)
                with stem.with_suffix('.log').open('w') as log:
                    run = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                entry['exit_code'] = run.returncode
                # Ownership changes are confined to this session's generated files.
                for suffix in ('.json', '.ncu-rep', '.tir.txt'):
                    path = stem.with_suffix(suffix)
                    if path.exists():
                        subprocess.run(['sudo', '-n', '/usr/bin/chown', f'{os.getuid()}:{os.getgid()}', str(path)], check=True)
                if run.returncode:
                    raise RuntimeError(f'NCU failed; inspect {stem.with_suffix(".log")}')
                driver_data = json.loads(driver.read_text())
                if not driver_data['correctness']['passed'] or not report.is_file():
                    raise RuntimeError('Missing report or failed correctness check.')
                raw = readout([NCU, '--import', str(report), '--csv', '--page', 'raw'])
                stem.with_suffix('.csv').write_text(raw + '\n')
                records = list(csv.DictReader(raw.splitlines()))
                if len(records) != 2:  # unit row plus one profiled kernel
                    raise RuntimeError(f'Expected one kernel plus unit row, got {len(records)} rows.')
                entry.update(after=device(), driver=driver_data, report_sha256=sha(report),
                             metric_units={m: records[0][m] for m in METRICS},
                             metric_values={m: records[1][m] for m in METRICS},
                             kernel_symbol=records[1]['Kernel Name'])
                save()
                print(json.dumps(entry['metric_values']), flush=True)
        result['status'] = 'complete'
    except Exception as exc:
        result.update(status='failed', error=str(exc))
        raise
    finally:
        result['finished_at'] = datetime.now().astimezone().isoformat()
        save()
    print(f'Complete. Send this directory to the analyst: {output}', flush=True)

if __name__ == '__main__':
    main()
