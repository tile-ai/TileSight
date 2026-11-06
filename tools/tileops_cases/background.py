"""Detached CPU-only model scans with unique output directories and live progress.

Activate the model environment first, then run:
  python -m tools.tileops_cases.background start --output /path/to/new-run
  python -m tools.tileops_cases.background status --output /path/to/new-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .run import REPO, coverage, write_json
from .suite_registry import BASELINE, SUITES, suite_root
from .catalog import catalog_files


def revision(root):
    result = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def provenance(args):
    """Fingerprint code and catalog even when the frozen checkout has an overlay."""
    suite_name = getattr(args, 'suite', BASELINE)
    root = suite_root(suite_name)
    paths = sorted(set(REPO.joinpath('src').rglob('*.py')) |
                   set(REPO.joinpath('examples').rglob('*.py')) |
                   {p for p in REPO.joinpath('tools').rglob('*.py') if 'sources' not in p.parts} |
                   set(catalog_files(root)))
    hashes = {p.relative_to(REPO).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    snapshot = json.loads((root / 'snapshot.json').read_text(encoding='utf-8'))
    return {'schema': 'tileops-background-model/v1', 'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'repository': str(REPO), 'base_commit': revision(REPO), 'python': sys.version,
            'python_executable': sys.executable, 'tileops_commit': snapshot['commit'],
            'suite': suite_name, 'snapshot_id': snapshot['id'],
            'tilesight_source_root': args.tilesight_source_root,
            'tilesight_commit': revision(args.tilesight_source_root) if args.tilesight_source_root else None,
            'file_sha256': hashes, 'jobs': args.jobs, 'timeout_seconds': args.timeout,
            'stop_after': getattr(args, 'stop_after', None),
            'model_route': getattr(args, 'model_route', 'legacy'),
            'pipeline_inner_loop_mode': (getattr(args, 'pipeline_inner_loop_mode', None) or 'cap16') if getattr(args, 'stop_after', None) in ('execution-structure', 'pipeline-analysis', 'region-layout', 'region-segments', 'region-composition') else None,
            'case_selection': args.case or 'all',
            'include_deferred_persistent': bool(getattr(args, 'include_deferred_persistent', False)),
            'gpu_visible': False}


def worker(args):
    started = time.time()
    write_json(args.output / 'state.json', {'state': 'running', 'pid': os.getpid()})
    code, problem = 1, None
    try:
        code = coverage(args)
    except Exception as error:
        problem = {'type': type(error).__name__, 'message': str(error)}
        print(json.dumps(problem), flush=True)
    finally:
        write_json(args.output / 'state.json', {
            'state': 'finished' if code == 0 else 'failed', 'pid': os.getpid(), 'exit_code': code,
            'seconds': round(time.time() - started, 2), 'error': problem})
    return code


def start(args):
    # Never mix a fresh scan with stale per-case results.
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'run.json', provenance(args))
    write_json(args.output / 'state.json', {'state': 'starting'})
    command = [sys.executable, '-u', '-m', 'tools.tileops_cases.background', '_worker',
               '--output', str(args.output), '--jobs', str(args.jobs), '--timeout', str(args.timeout)]
    if args.tilesight_source_root:
        command += ['--tilesight-source-root', args.tilesight_source_root]
    if getattr(args, 'stop_after', None):
        command += ['--stop-after', args.stop_after]
    if getattr(args, 'pipeline_inner_loop_mode', None):
        command += ['--pipeline-inner-loop-mode', args.pipeline_inner_loop_mode]
    command += ['--model-route', getattr(args, 'model_route', 'legacy')]
    command += ['--suite', getattr(args, 'suite', BASELINE)]
    if getattr(args, 'include_deferred_persistent', False):
        command += ['--include-deferred-persistent']
    for case in args.case or ():
        command += ['--case', case]
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '',
           'PYTHONPATH': os.pathsep.join([str(REPO / 'src'), str(REPO), os.environ.get('PYTHONPATH', '')])}
    detached = ({'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
                if os.name == 'nt' else {'start_new_session': True})
    try:
        with (args.output / 'scan.log').open('w', encoding='utf-8') as log:
            process = subprocess.Popen(command, cwd=REPO, env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, **detached)
    except Exception as error:
        write_json(args.output / 'state.json', {'state': 'failed', 'error': str(error)})
        raise
    # A separate launch record avoids overwriting a fast worker's terminal state.
    write_json(args.output / 'launch.json', {'pid': process.pid, 'command': command})
    print(json.dumps({'pid': process.pid, 'output': str(args.output)}))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('mode', choices=('start', 'status', '_worker'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', action='append')
    parser.add_argument('--suite', choices=SUITES, default=BASELINE)
    parser.add_argument('--include-deferred-persistent', action='store_true')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--timeout', type=float, default=900)
    parser.add_argument('--stop-after', choices=('structure', 'selection', 'workload', 'dependency', 'execution-structure', 'pipeline-analysis', 'region-layout', 'region-segments', 'region-composition'))
    parser.add_argument('--pipeline-inner-loop-mode', choices=('full', 'cap16'), default=None)
    parser.add_argument('--model-route', choices=('legacy', 'staged'), default='legacy')
    parser.add_argument('--tilesight-source-root', default=os.environ.get('TILESIGHT_SOURCE_ROOT'))
    args = parser.parse_args(argv)
    if args.pipeline_inner_loop_mode is not None and args.stop_after not in ('execution-structure', 'pipeline-analysis', 'region-layout', 'region-segments', 'region-composition'):
        parser.error('--pipeline-inner-loop-mode requires --stop-after execution-structure, pipeline-analysis, region-layout, region-segments or region-composition')
    if args.model_route == 'staged' and args.stop_after is not None:
        parser.error('--model-route staged runs the complete staged route and cannot be combined with --stop-after')
    args.output = args.output.resolve()
    if args.jobs < 1 or args.timeout <= 0:
        parser.error('jobs and timeout must be positive')
    if args.mode == 'status':
        state = json.loads((args.output / 'state.json').read_text(encoding='utf-8'))
        path = args.output / 'coverage.json'
        if path.exists():
            report = json.loads(path.read_text(encoding='utf-8'))
            state.update(total_cases=report['total_cases'], summary=report['summary'])
        print(json.dumps(state, indent=2))
        return 0
    return start(args) if args.mode == 'start' else worker(args)


if __name__ == '__main__':
    raise SystemExit(main())
