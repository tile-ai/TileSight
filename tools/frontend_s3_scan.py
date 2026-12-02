"""Run S3, S4 or S5 against examples and BOTH pinned TileOps catalogs.

No backend or legacy parser admission; optional S4 selection and S5 work profiles.
The existing capture and fixed kernel adapters are the only shared entry layer.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    temporary.replace(path)


def catalog(suite):
    if suite == 'examples':
        data = json.loads((ROOT / 'examples/cases.json').read_text())
        return list(data['cases'])
    from tools.tileops_cases.core import load_suite
    from tools.tileops_cases.suite_registry import suite_root
    data, _ = load_suite(suite_root(suite))
    return [c['id'] for c in data['cases']]


def timed_out_result(row, seconds):
    """Keep completed frontend evidence without reporting unfinished analysis as success."""
    row = dict(row)
    stage = row.pop('active_stage', None)
    if stage == 'comparison':
        row.update(comparison_status='timeout', comparison_timeout_seconds=seconds)
    else:
        row.update(status='timeout', failure_stage=stage or 'unknown',
                   timeout_seconds=seconds)
    return row


def worker(suite, case_id, directory, compare_existing=False, stop_after="S3", inner_loop_mode='cap16', model_arch='H200_SXM', schedule_backend='tilesight', s4_timeout_seconds=None, summary_artifacts=False, infer_nvcc=True):
    from tilesight_for_tilelang.capture import capture
    from tilesight_for_tilelang.frontend import analyze_s3
    from tilesight_for_tilelang.frontend.pipeline import report
    started = time.perf_counter()
    row = dict(suite=suite, case=case_id)
    stage = 'entry'
    device_kernel = None
    try:
        if suite == 'examples':
            from examples.run import request
            from tilesight_for_tilelang.entry import resolve
            req = request(case_id)
            resolved = resolve(req)
            compile_flags = resolved.compile_flags
            prim, configs, bindings, arch = resolved.prim_func, dict(resolved.pass_configs), req.bindings, req.target_arch
            device_kernel = req.device_kernel
        else:
            from tools.tileops_cases.core import load_suite, build_source, bindings as input_bindings
            from tools.tileops_cases.suite_registry import suite_root
            root = suite_root(suite)
            data, snapshot = load_suite(root)
            case = next(c for c in data['cases'] if c['id'] == case_id)
            jit, prim = build_source(case, root)
            compile_flags = getattr(jit, 'compile_flags', None)
            configs, bindings, arch = dict(getattr(jit, 'pass_configs', None) or {}), input_bindings(case, prim), case['target']['architecture']
            row['tileops_revision'] = snapshot['commit']
            device_kernel = case.get('device_kernel')
        stage = 'capture'
        captured = capture(prim, target_arch=arch, pass_configs=configs, device_kernel=device_kernel)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'middle.py').write_text(captured.planned.script(), encoding='utf-8')
        row['prediction_scope'] = dict(captured.selection)
        row['middle_digest'] = captured.planned_sha256
        row['compiler'] = dict(captured.compiler)
        stage = 'S1-S3'
        module = analyze_s3(captured.planned, bindings=bindings, device=captured.device,
                            source_digest=captured.planned_sha256, shared_read_layouts=captured.shared_read_layouts,
                            global_read_engines=captured.global_read_engines)
        source_module = module
        if stop_after in ('S4', 'S5', 'S6', 'S7'):
            from tilesight_for_tilelang.frontend.scenarios import select_scenarios
            stage = 'S4'
            s4_start = time.perf_counter()
            module = select_scenarios(module, s4_timeout_seconds=s4_timeout_seconds)
            module.stages['S4'] = dict(module.stages.get('S4', {}), status=module.stages.get('S4', {}).get('status', 'completed'), seconds=time.perf_counter() - s4_start)
        if stop_after in ('S5', 'S6', 'S7'):
            from tilesight_for_tilelang.frontend.work import bind_work
            stage = 'S5'
            s5_start = time.perf_counter()
            module = bind_work(module)
            module.stages['S5'] = dict(status='completed', seconds=time.perf_counter() - s5_start)
        if stop_after in ('S6', 'S7'):
            from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
            stage = 'S6'
            s6_start = time.perf_counter()
            module = analyze_dependencies(module, inner_loop_mode=inner_loop_mode)
            module.stages['S6'] = dict(status='completed', seconds=time.perf_counter() - s6_start,
                                       **module.dependency_plan.coverage)
        if stop_after == 'S7':
            from tilesight_for_tilelang.frontend.assembly import assemble
            from tilesight_for_tilelang.frontend.compiler_cost import infer
            stage = 'NVCC-infer'
            cost_plan = infer(module.dependency_plan, enabled=infer_nvcc, target_arch=arch,
                              compile_flags=compile_flags)
            row['compiler_inference'] = cost_plan.report()
            stage = 'S7'
            assembly = assemble(module, compiler_cost=cost_plan)
            write(directory / 'program-draft.json', assembly.draft.payload())
            row['assembly_requirements'] = assembly.requirements
            module.stages['S7'] = dict(status='pending' if assembly.table is None else 'completed',
                                      requirements=len(assembly.requirements))
            if assembly.table is not None:
                write(directory / 'program-table.json', assembly.table.payload())
        row['approximation'] = module.scenarios.get('scenario:0', {}).get('analysis_mode')
        if row['approximation']:
            row['approximation_details'] = {k: v for k, v in module.scenarios['scenario:0'].items() if k not in ('launch_domains', 'coarse_axes')}
            schedule_backend = 'event_timeline'
        full = report(module, details=not summary_artifacts)
        full['prediction_scope'] = dict(captured.selection)
        from tilesight_for_tilelang.frontend.audit import audit_source
        full['source_audit'] = audit_source(captured.planned, module, inventory_module=source_module)
        write(directory / 'frontend.json', full)
        row.update(status='contract_failed' if full['summary']['contract_errors'] else 'completed',
                   summary=full['summary'], findings=full['findings'], stages=full['stages'],
                   source_audit=full['source_audit'])
        if full['source_audit']['errors']:
            row['status'] = 'contract_failed'
        row['seconds'] = time.perf_counter() - started
        write(directory / 'result.json', row)
        if stop_after == 'S7' and assembly.table is not None:
            stage = 'analyze'
            row['active_stage'] = stage
            write(directory / 'result.json', row)
            from tilesight_for_tilelang import backend
            from tilesight_for_tilelang.semantics.program_binding.analysis import analyze_table
            ts = backend.load(schedule_backend=schedule_backend)
            bound = analyze_table(assembly.table, ts, backend.arch(ts, model_arch), schedule_backend=schedule_backend)
            row['schedule_backend'] = schedule_backend
            row['backend_revision'] = ts.revision
            if bound.timelines:
                write(directory / 'event-timelines.json', bound.timelines)
            row['model_arch'] = model_arch
            row['latency_s'] = bound.result.program.total_s
            from tilesight_for_tilelang.progress import fact
            write(directory / 'analyze.json', fact(bound.result))
        if compare_existing:
            row['active_stage'] = 'comparison'
            write(directory / 'result.json', row)
            try:
                from tools.frontend_s3_comparison import compare
                comparison = compare(captured, bindings, source_module)
                comparison["scope"] = "source S3 facts before S4 representative choices"
                write(directory / 'comparison.json', comparison)
                row['comparison'] = comparison
            except Exception:
                row['comparison_error'] = traceback.format_exc()
    except Exception as error:
        row.update(status='failed', failure_stage=stage, error=type(error).__name__,
                   message=str(error), traceback=traceback.format_exc())
    row.pop('active_stage', None)
    row['seconds'] = time.perf_counter() - started
    write(directory / 'result.json', row)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suites', nargs='+', choices=('examples', 'baseline', 'tileops-v0.1.0'),
                   default=['examples', 'baseline', 'tileops-v0.1.0'])
    p.add_argument('--case')
    p.add_argument('--stop-after', choices=('S3', 'S4', 'S5', 'S6', 'S7'), default='S3')
    p.add_argument('--model-arch', default='H200_SXM', help='TileSight architecture profile, separate from compiler target')
    p.add_argument('--schedule-backend', choices=('tilesight', 'event_timeline'), default='tilesight')
    p.add_argument('--infer-nvcc', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--inner-loop-mode', choices=('full', 'cap16'), default='cap16')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--s4-timeout-seconds', type=float, default=None)
    p.add_argument('--timeout', type=int, default=180)
    p.add_argument('--worker', action='store_true')
    p.add_argument('--summary-artifacts', action='store_true', help='omit the expanded frontend graph from JSON; keep all validation, diagnostics and latency analysis')
    p.add_argument('--compare-existing', action='store_true')
    p.add_argument('--include-deferred', action='store_true', help='explicitly probe cases deferred by the existing full-scan policy')
    args = p.parse_args()
    if args.worker:
        worker(args.suites[0], args.case, args.output, args.compare_existing, args.stop_after, args.inner_loop_mode, args.model_arch, args.schedule_backend, args.s4_timeout_seconds, args.summary_artifacts, args.infer_nvcc)
        return
    if args.output.exists() and any(args.output.iterdir()):
        p.error('output is not empty; select a new directory')
    tasks = [(suite, cid) for suite in args.suites for cid in catalog(suite)
             if not args.case or cid == args.case]
    if not tasks:
        p.error('no matching cases')
    code = hashlib.sha256()
    for source in sorted((ROOT / 'src/tilesight_for_tilelang/frontend').rglob('*.py')):
        code.update(source.relative_to(ROOT).as_posix().encode())
        code.update(source.read_bytes())
    from tools.tileops_cases.suite_registry import suite_root
    catalog_hashes = {suite: {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(suite_root(suite).glob('*.yaml'))} for suite in args.suites if suite != 'examples'}
    write(args.output / 'manifest.json', dict(frontend_digest=code.hexdigest(), tasks=tasks,
        runner_digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), catalog_hashes=catalog_hashes,
        examples_digest=hashlib.sha256((ROOT / 'examples/cases.json').read_bytes()).hexdigest(),
        timeout=args.timeout, s4_timeout_seconds=args.s4_timeout_seconds, inner_loop_mode=args.inner_loop_mode, model_arch=args.model_arch, schedule_backend=args.schedule_backend,
        summary_artifacts=args.summary_artifacts, infer_nvcc=args.infer_nvcc,
        scope='S1-' + args.stop_after + ('; Program/analyze when assembly closes' if args.stop_after == 'S7'
                                       else '; not latency or complete frontend coverage')))
    total = len(tasks)
    from tools.tileops_cases.run import DEFERRED_FULL_SCAN_CASES
    deferred = [(s, c) for s, c in tasks if s == 'baseline' and c in DEFERRED_FULL_SCAN_CASES
                and not args.include_deferred and not args.case]
    rows = [dict(suite=s, case=c, status='deferred', reason='existing_full_scan_policy') for s, c in deferred]
    tasks = [t for t in tasks if t not in deferred]
    def run(task):
        suite, cid = task
        dest = args.output / suite / cid
        dest.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(Path(__file__).resolve()), '--worker', '--suites', suite,
                   '--case', cid, '--output', str(dest), '--stop-after', args.stop_after,
                   '--inner-loop-mode', args.inner_loop_mode, '--model-arch', args.model_arch,
                   '--schedule-backend', args.schedule_backend]
        command.append('--infer-nvcc' if args.infer_nvcc else '--no-infer-nvcc')
        if args.s4_timeout_seconds is not None:
            command.extend(['--s4-timeout-seconds', str(args.s4_timeout_seconds)])
        if args.compare_existing:
            command.append('--compare-existing')
        if args.summary_artifacts:
            command.append('--summary-artifacts')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(ROOT / 'src'))
        with (dest / 'worker.log').open('w', encoding='utf-8') as log:
            try:
                process = subprocess.run(command, env=env, stdout=log, stderr=log, timeout=args.timeout)
                if (dest / 'result.json').exists():
                    return json.loads((dest / 'result.json').read_text())
                return dict(suite=suite, case=cid, status='worker_failed', exit_code=process.returncode)
            except subprocess.TimeoutExpired:
                if (dest / 'result.json').exists():
                    row = json.loads((dest / 'result.json').read_text())
                    return timed_out_result(row, args.timeout)
                return dict(suite=suite, case=cid, status='timeout', seconds=args.timeout)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for future in concurrent.futures.as_completed([pool.submit(run, t) for t in tasks]):
            row = future.result()
            rows.append(row)
            write(args.output / 'results.json', rows)
            print(f"{len(rows)}/{total} {row['suite']} {row['case']} {row['status']}", flush=True)


if __name__ == '__main__':
    main()
