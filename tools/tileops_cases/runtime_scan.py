"""Sequential GPU scan: fixed kernel -> NCU measurement -> model -> joint.

Run with ``python -m tools.tileops_cases.runtime_scan --output PATH --device-uuid GPU-...``.
Each case uses an isolated process; a model timeout retains completed NCU data.
The scan never tunes or dispatches an Op and never changes GPU clocks/permissions.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from tools.frontend_s3_scan import catalog, write
from tools.tileops_cases.runtime_entry import REPO, prepare


def worker(args):
    from tilesight_for_tilelang import ncu, profile_frontend_request, joint_profile
    from tilesight_for_tilelang.runtime import prepare_kernel, measurement_request
    from tilesight_for_tilelang.semantics.program_binding.reporting import write_staged_bundle
    dest = args.output.resolve()
    row = dict(suite=args.suites[0], case=args.case, status='running',
               paths={name: dict(status='not_run') for name in ('ncu', 'model', 'joint')})
    started = time.monotonic()

    def checkpoint(stage):
        row['active_stage'] = stage
        row['seconds'] = time.monotonic() - started
        write(dest / 'result.json', row)

    checkpoint('entry')
    try:
        inputs = prepare(args.suites[0], args.case)
        prepared = prepare_kernel(inputs.request, prim_func=inputs.prim_func)
        req, captured = prepared.request, prepared.captured
        write(dest / 'catalog-entry.json', asdict(req))
        ncu_request = measurement_request(prepared, dest, device_uuid=args.device_uuid,
            warmup=args.warmup, metric_profile=args.ncu_metric_profile, metric_chip=args.ncu_chip,
            environment=dict(PYTHONPATH=os.pathsep.join([str(REPO), str(REPO / 'src'),
                                                        os.environ.get('PYTHONPATH', '')])))
        row['prediction_scope'] = dict(captured.selection)
    except Exception as error:
        row.update(status='failed', error=dict(type=type(error).__name__, message=str(error)))
        checkpoint('entry'); return
    checkpoint('ncu')
    observation = None
    try:
        observation = ncu.capture(ncu_request, dest / 'ncu', ncu=args.ncu, timeout=args.ncu_timeout)
        row['paths']['ncu'] = dict(status=observation['status'],
            latency_s=ncu.metric(observation, 'duration_s'), diagnostics=observation.get('diagnostics', []),
            metric_profile=args.ncu_metric_profile,
            application_replay_passes=observation['provenance'].get('application_replay_passes'),
            capture_seconds=observation['provenance'].get('capture_seconds'))
    except Exception as error:
        row['paths']['ncu'] = dict(status='failed', error=dict(type=type(error).__name__, message=str(error)))
    checkpoint('model')
    profile = profile_frontend_request(req, prepared=prepared, schedule_backend=args.schedule_backend,
        s4_timeout_seconds=args.s4_timeout_seconds, infer_nvcc=args.infer_nvcc)
    payload = write_staged_bundle(profile, dest / 'model')
    row['paths']['model'] = dict(status=payload['status'], estimate=payload['estimate'],
        failure=payload['failure'], requirements=payload['requirements'],
        residency_decision=payload.get('residency_decision'), approximation=payload['approximation'])
    checkpoint('joint')
    if profile.binding and profile.binding.result is not None and observation and observation['status'] != 'failed':
        try:
            joint = joint_profile(profile, observation)
            write_staged_bundle(joint, dest / 'joint')
            record = joint.observation
            row['paths']['joint'] = dict(status=record['status'], association=record['association'],
                comparison=record.get('comparison'), adopted=record.get('adopted'),
                steps=record.get('steps'))
        except Exception as error:
            row['paths']['joint'] = dict(status='failed', error=dict(type=type(error).__name__, message=str(error)))
    else:
        row['paths']['joint'] = dict(status='unavailable', reason='requires completed model and NCU observation')
    row.update(status='completed')
    checkpoint('complete')


def summary(rows):
    from collections import Counter
    result = dict(completed_cases=len(rows), cases_by_status=dict(Counter(r['status'] for r in rows)), paths={})
    for name in ('model', 'ncu', 'joint'):
        records = [r.get('paths', {}).get(name, dict(status='not_run')) for r in rows]
        def latency(r):
            if name == 'ncu':
                return r.get('latency_s')
            if name == 'model':
                return (r.get('estimate') or {}).get('kernel_body_s')
            return ((r.get('comparison') or {}).get('joint_kernel_s')
                    if r.get('association', {}).get('status') == 'matched' else None)
        result['paths'][name] = dict(status_counts=dict(Counter(r['status'] for r in records)),
            latency_count=sum(latency(r) is not None for r in records))
    return result


def resumed_rows(directory):
    """Retain terminal artifacts and their original provenance, never running checkpoints."""
    directory = directory.resolve()
    rows = json.loads((directory / 'results.json').read_text())
    # The worker may have completed while its coordinator was stopped.
    indexed = {(r['suite'], r['case']): r for r in rows}
    for path in sorted(directory.glob('*/*/result.json')):
        row = json.loads(path.read_text())
        if row['status'] != 'running':
            indexed[(row['suite'], row['case'])] = row
    result = {}
    for key, row in indexed.items():
        if row['status'] == 'running':
            continue
        result[key] = dict(row,
            artifact_directory=row.get('artifact_directory', str(directory.joinpath(*key))),
            origin_manifest=row.get('origin_manifest', str(directory / 'manifest.json')))
    return result


def failed_cases(rows):
    result = set()
    for row in rows:
        paths = row.get('paths', {})
        measured = paths.get('ncu', {})
        joint = paths.get('joint', {})
        if (row['status'] != 'completed' or paths.get('model', {}).get('status') != 'complete'
                or measured.get('latency_s') is None or measured.get('status') == 'failed'
                or joint.get('status') != 'complete' or joint.get('association', {}).get('status') != 'matched'):
            result.add((row['suite'], row['case']))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suites', nargs='+', choices=('examples', 'baseline', 'tileops-v0.1.0'),
                   default=['tileops-v0.1.0', 'baseline', 'examples'])
    p.add_argument('--case')
    p.add_argument('--retry-from', type=Path, help='run only cases without all three successful paths in a previous scan')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device-uuid', required=True)
    p.add_argument('--ncu', default='ncu')
    p.add_argument('--ncu-metric-profile', choices=('joint', 'full'), default='joint')
    p.add_argument('--ncu-chip', help='NCU metric-query chip, e.g. gh100; collection still uses device UUID')
    p.add_argument('--resume-from', type=Path, help='reuse terminal results from a stopped scan; write new results here')
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--ncu-timeout', type=int, default=240)
    p.add_argument('--timeout', type=int, default=1200)
    p.add_argument('--s4-timeout-seconds', type=float, default=300)
    p.add_argument('--schedule-backend', choices=('tilesight', 'event_timeline'), default='event_timeline')
    p.add_argument('--infer-nvcc', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--worker', action='store_true')
    args = p.parse_args()
    if args.worker:
        worker(args); return
    if args.output.exists() and any(args.output.iterdir()):
        p.error('output must be empty; use a new scan directory')
    from tools.tileops_cases.run import DEFERRED_FULL_SCAN_CASES
    tasks = [(s, c) for s in args.suites for c in catalog(s) if not args.case or c == args.case]
    retry_provenance = None
    if args.retry_from:
        if args.resume_from or args.case:
            p.error('--retry-from cannot be combined with --resume-from or --case')
        previous_path = args.retry_from.resolve() / 'results.json'
        previous_data = previous_path.read_bytes()
        failed = failed_cases(json.loads(previous_data))
        tasks = [t for t in tasks if t in failed]
        retry_provenance = dict(results=str(previous_path),
            sha256=hashlib.sha256(previous_data).hexdigest(),
            policy='rerun cases without completed model, measured latency and matched complete joint result')
    if not tasks:
        p.error('no matching cases')
    resume_provenance = None
    if args.resume_from:
        previous_path = args.resume_from.resolve() / 'manifest.json'
        previous_data = previous_path.read_bytes()
        previous = json.loads(previous_data)
        for field in ('device_uuid', 'warmup', 'schedule_backend', 's4_timeout_seconds', 'infer_nvcc'):
            if previous['options'].get(field) != getattr(args, field):
                p.error('resume requires matching ' + field)
        if previous['tasks'] != [list(t) for t in tasks]:
            p.error('resume requires the same ordered case catalog')
        resume_provenance = dict(manifest=str(previous_path),
            sha256=hashlib.sha256(previous_data).hexdigest(),
            policy='retain terminal results with original artifacts and collection settings')
    sources = sorted((REPO / 'src').rglob('*.py')) + sorted((REPO / 'tools/tileops_cases').glob('*.py'))
    digest = hashlib.sha256()
    for source in sources:
        digest.update(source.relative_to(REPO).as_posix().encode()); digest.update(source.read_bytes())
    write(args.output / 'manifest.json', dict(tasks=tasks, options=vars(args), source_digest=digest.hexdigest(),
        resume=resume_provenance,
        retry=retry_provenance,
        measurement_policy='catalog runtime recipes with binding/zero defaults for unspecified buffers; no autotune; one selected device kernel per case'))
    prior = resumed_rows(args.resume_from) if args.resume_from else {}
    rows = []
    for suite, case in tasks:
        if (suite, case) in prior:
            rows.append(prior[(suite, case)])
            write(args.output / 'results.json', rows)
            write(args.output / 'summary.json', summary(rows))
            continue
        dest = args.output / suite / case
        dest.mkdir(parents=True, exist_ok=True)
        if suite == 'baseline' and case in DEFERRED_FULL_SCAN_CASES and not args.case:
            row = dict(suite=suite, case=case, status='deferred', reason='existing_full_scan_policy')
        else:
            command = [sys.executable, '-m', 'tools.tileops_cases.runtime_scan', '--worker', '--suites', suite,
                '--case', case, '--output', str(dest), '--device-uuid', args.device_uuid, '--ncu', args.ncu,
                '--ncu-timeout', str(args.ncu_timeout), '--warmup', str(args.warmup),
                '--ncu-metric-profile', args.ncu_metric_profile,
                '--schedule-backend', args.schedule_backend, '--s4-timeout-seconds', str(args.s4_timeout_seconds)]
            command.append('--infer-nvcc' if args.infer_nvcc else '--no-infer-nvcc')
            if args.ncu_chip:
                command += ['--ncu-chip', args.ncu_chip]
            with (dest / 'worker.log').open('w') as log:
                process = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=log,
                                           start_new_session=os.name == 'posix')
                timed_out = False
                try:
                    process.wait(timeout=args.timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    if os.name == 'posix':
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.kill()
                    process.wait()
                finally:
                    # NCU launches a replay driver. Clean only this worker's
                    # process group before starting the next GPU capture.
                    if os.name == 'posix':
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
            row = (json.loads((dest / 'result.json').read_text()) if (dest / 'result.json').exists()
                   else dict(suite=suite, case=case, paths={}))
            if timed_out or process.returncode:
                row.update(status='timeout' if timed_out else 'worker_failed', exit_code=process.returncode)
        row['artifact_directory'] = str(dest.resolve())
        write(dest / 'result.json', row)
        rows.append(row)
        write(args.output / 'results.json', rows)
        write(args.output / 'summary.json', summary(rows))
        print(f'{len(rows)}/{len(tasks)} {suite} {case} {row["status"]}', flush=True)


if __name__ == '__main__':
    main()
