"""Profile explicit TileOps kernel cases (never ``Op.forward`` or automatic dispatch).

    python -m tools.tileops_cases.run list
    python -m tools.tileops_cases.run check
    python -m tools.tileops_cases.run model --case gemm-ws-f16-8192 --output out/gemm
    python -m tools.tileops_cases.run coverage --output out/coverage --jobs 8

Each case is built and profiled in its own process with the GPU hidden. A
refusal is recorded with its code; it is never turned into a time.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import json
import os
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

from .core import ROOT, build_source, identity, load_suite, profile_case, profile_staged_case
from .suite_registry import BASELINE, SUITES, suite_root

REPO = ROOT.parents[1]

# These scalability cases remain available for explicit, focused audits, but
# are intentionally outside the current full-catalog latency milestone.  Four
# exercise persistent-WS average construction; MLA currently times out in the
# backend search.  Keep this list synchronized with the WS conversion design.
DEFERRED_FULL_SCAN_CASES = frozenset({
    'attention-dense-fp8-s8192',
    'attention-mla-decode-split1-k8192',
    'moe-grouped-gemm-tight',
    'unmapped-gqa-ws-persistent-causal-8192',
    'unmapped-gqa-ws-persistent-noncausal-8192',
})


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(results, path: Path) -> None:
    """One row per case; messages are cut to one line of 300 characters, without local paths."""

    with path.open("w", newline="", encoding="utf-8") as stream:
        from .pipeline_stage import outcome as pipeline_outcome
        from .region_stage import outcome as region_outcome
        from .composition_stage import outcome as composition_outcome
        from .segments_stage import outcome as segments_outcome
        writer = csv.writer(stream)
        writer.writerow(("case_id", "op", "kernel", "status", "estimate_us", "resident_ctas_per_sm", "refusal_code",
                         "refusal", "source_semantics_complete", "source_limitations", "analysis_scope",
                         "structure_execution", "structure_coverage", "workload_execution", "workload_coverage",
                         "workload_diagnostics", "inherited_context_findings", "report_status",
                         "dependency_execution", "dependency_coverage", "relation_execution",
                         "dependency_diagnostics", "seconds", "report_path",
                         "selection_execution", "selection_coverage", "selection_choices",
                         "pipeline_execution", "pipeline_scopes", "pipeline_deferred_scopes", "pipeline_relations", "pipeline_diagnostics", "pipeline_outcome", "condition_assumptions", "recurrence_assumptions", "pipeline_assumption_records", "pipeline_source_findings", "pipeline_scope_origins", "region_outcome", "region_segments", "region_outer_loops", "region_deferred", "region_owned_instances", "region_diagnostics", "region_empty_regions", "composition_outcome", "composition_relations", "composition_diagnostics", "composition_assumptions", "composition_loop_completions", "composition_evaluations", "composition_assembly_diagnostics", "segments_outcome", "segments_relations", "segments_diagnostics", "region_chains", "region_loop_records", "region_groups", "region_product", "segments_chains", "segments_boundaries", "segments_product", "model_route", "staged_scope_kind", "staged_ws_scopes", "staged_failure_stage", "staged_requirements", "staged_operation_findings", "staged_source_findings", "prediction_scope"))
        for r in results:
            problem = r.get("refusal") or r.get("error") or {}
            message = (problem.get("message") or "").replace(str(REPO) + os.sep, "").replace(str(Path.home()), "~")
            coverage = r.get('source_coverage') or {}
            complete = coverage.get('source_semantics_complete')
            context = r.get('selection') if r.get('selection') is not None else r.get('structure')
            writer.writerow((r["case_id"], r["op"], r["kernel"], r["status"],
                             "" if r.get("estimate_us") is None else "%.3f" % r["estimate_us"], r.get("residency", ""),
                             problem.get("code") or problem.get("type") or "", message.replace("\n", " ")[:300],
                             'not_assessed' if complete is None else str(complete).lower(),
                             json.dumps(coverage.get('limitations', []), ensure_ascii=False),
                             r.get('analysis_scope', 'model'),
                             (r.get('passes') or {}).get('structure', {}).get('execution_status', 'not_observed'),
                             (r.get('structure') or {}).get('coverage_status', 'not_assessed'),
                             (r.get('passes') or {}).get('workload', {}).get('execution_status', 'not_observed'),
                             (r.get('workload') or {}).get('coverage_status', 'not_assessed'),
                             json.dumps((r.get('workload') or {}).get('diagnostic_codes', {})),
                             json.dumps({'structure_issues': (context or {}).get('issues', []),
                                         'input_issues': r.get('input_issues', [])}, ensure_ascii=False),
                             r.get('report_status', 'not_observed'),
                             (r.get('passes') or {}).get('dependencies', {}).get('execution_status', 'not_observed'),
                             (r.get('dependency') or {}).get('coverage_status', 'not_assessed'),
                             (r.get('dependency') or {}).get('relation_analysis', {}).get('execution_status', 'not_run'),
                             json.dumps((r.get('dependency') or {}).get('diagnostic_codes', {})),
                             r.get('seconds', ''), r.get('report_path', ''),
                             (r.get('passes') or {}).get('selection', {}).get('execution_status', 'not_observed'),
                             (r.get('selection') or {}).get('coverage_status', 'not_assessed'),
                             json.dumps((r.get('selection') or {}).get('choices', {})),
                             (r.get('passes') or {}).get('pipeline-analysis', {}).get('execution_status', 'not_run'),
                             (r.get('pipeline_analysis') or {}).get('identified_scope_count', 0),
                             (r.get('pipeline_analysis') or {}).get('deferred_scope_count', 0),
                             (r.get('pipeline_analysis') or {}).get('relation_analysis', 'not_run'),
                             json.dumps((r.get('pipeline_analysis') or {}).get('diagnostic_counts', {})),
                             pipeline_outcome(r) if r.get('analysis_scope') == 'pipeline-analysis' else '',
                             (r.get('pipeline_analysis') or {}).get('condition_assumption_count', 0),
                             (r.get('pipeline_analysis') or {}).get('recurrence_assumption_count', 0),
                             (r.get('pipeline_analysis') or {}).get('assumption_record_count', 0),
                             json.dumps((r.get('pipeline_analysis') or {}).get('source_finding_counts', {})),
                             json.dumps((r.get('pipeline_analysis') or {}).get('scope_origins', {})),
                             region_outcome(r) if r.get('analysis_scope') == 'region-layout' else '',
                             (r.get('region_layout') or {}).get('segment_count', 0),
                             (r.get('region_layout') or {}).get('outer_loop_count', 0),
                             (r.get('region_layout') or {}).get('deferred_region_count', 0),
                             (r.get('region_layout') or {}).get('ownership_count', 0),
                             (r.get('region_layout') or {}).get('diagnostic_count', 0),
                             (r.get('region_layout') or {}).get('empty_region_count', 0),
                             composition_outcome(r) if r.get('analysis_scope') == 'region-composition' else '',
                             (r.get('region_composition') or {}).get('relation_count', 0),
                             (r.get('region_composition') or {}).get('diagnostic_count', 0),
                             (r.get('region_composition') or {}).get('assumption_count', 0),
                             (r.get('region_composition') or {}).get('loop_completion_assumption_count', 0),
                             (r.get('region_composition') or {}).get('evaluation_count', 0),
                             (r.get('region_composition') or {}).get('assembly_diagnostic_count', 0),
                             segments_outcome(r) if r.get('analysis_scope') in ('region-segments', 'region-composition') else '',
                             (r.get('region_segments') or {}).get('relation_count', 0),
                             (r.get('region_segments') or {}).get('diagnostic_count', 0),
                             (r.get('region_layout') or {}).get('chain_count', 0),
                             (r.get('region_layout') or {}).get('loop_record_count', 0),
                             (r.get('region_layout') or {}).get('group_count', 0),
                             (r.get('region_layout') or {}).get('canonical_product', ''),
                             (r.get('region_segments') or {}).get('chain_count', 0),
                             (r.get('region_segments') or {}).get('boundary_count', 0),
                             (r.get('region_segments') or {}).get('canonical_product', ''),
                             r.get('model_route', 'legacy'), (r.get('staged') or {}).get('scope_kind', ''),
                             (r.get('staged') or {}).get('ws_scope_count', 0),
                             (r.get('staged') or {}).get('failure_stage', ''),
                             (r.get('staged') or {}).get('requirement_count', 0),
                             (r.get('staged') or {}).get('operation_finding_count', 0),
                             (r.get('staged') or {}).get('source_finding_count', 0),
                             json.dumps(r.get('prediction_scope', {}), ensure_ascii=False)))


def find_case(case_id: str, suite_name=BASELINE):
    suite, snapshot = load_suite(suite_root(suite_name))
    matches = [case for case in suite["cases"] if case["id"] == case_id]
    if len(matches) != 1:
        raise ValueError("unknown case: %s" % case_id)
    return matches[0], snapshot


def model_worker(args) -> int:
    """Runs inside the isolated process: build the PrimFunc, profile it, write result.json."""

    model_route = getattr(args, 'model_route', 'legacy')
    result = {"case_id": args.case, "status": "failed", "stage": "case",
              "model_route": model_route}
    suite_name = getattr(args, 'suite', BASELINE)
    result['suite'] = suite_name
    result['attempt'] = getattr(args, 'attempt', None)
    stop_after = getattr(args, 'stop_after', None)
    if stop_after:
        result['analysis_scope'] = stop_after
        result['pipeline_inner_loop_mode'] = (getattr(args, 'pipeline_inner_loop_mode', None) or 'cap16') if stop_after in ('execution-structure', 'pipeline-analysis', 'region-layout', 'region-segments', 'region-composition') else None
    started = time.time()
    try:
        root = suite_root(suite_name)
        case, snapshot = find_case(args.case, suite_name)
        result["stage"] = "build"
        jit, prim = build_source(case, root)
        if case.get('outputs'):
            from .invocations.contracts import validate_built_ports
            validate_built_ports(case, prim)
        script = prim.script()
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "kernel.tir.txt").write_text(script, encoding="utf-8")
        result["identity"] = identity(case, snapshot, script, root)
        result["stage"] = "profile"
        if model_route == 'staged' and stop_after:
            raise ValueError('the staged model route runs the complete explicit pass pipeline; use the existing stop-after route for pass scans')
        if model_route == 'staged':
            profile = profile_staged_case(
                case, jit, prim, args.tilesight_source_root,
                pipeline_inner_loop_mode=getattr(args, 'pipeline_inner_loop_mode', None))
            from tilesight_for_tilelang.semantics.program_binding.reporting import write_staged_bundle
            payload = write_staged_bundle(profile, args.output / 'report')
            requirements = tuple(payload.get('requirements') or ())
            operation_findings = tuple(
                (operation.instance_id, issue)
                for operation in (profile.table.operations if profile.table else ())
                for issue in getattr(operation, 'issues', ()))
            source_findings = tuple((profile.work_report or {}).get('inherited_issues') or ())
            ws_projection = tuple(payload.get('ws_projection') or ())
            ws_projection_complete = payload.get('passes', {}).get('WS-projection', {}).get('execution_status') == 'completed'
            scope_kind = 'ws' if ws_projection else 'non_ws' if ws_projection_complete else 'unclassified'
            limitations = [dict(kind='backend_requirement', value=value) for value in requirements]
            limitations += [dict(kind='operation_finding', operation=operation, value=value)
                            for operation, value in operation_findings]
            limitations += [dict(kind='source_finding', value=value) for value in source_findings]
            result.update(
                model_route='staged', passes=payload.get('passes', {}),
                prediction_scope=payload.get('identity', {}).get('prediction_scope', {}),
                staged=dict(table_digest=payload.get('table_digest'),
                            consumed_table_digest=payload.get('consumed_table_digest'),
                            requirement_count=len(requirements),
                            assumption_count=len(payload.get('assumptions') or ()),
                            operation_finding_count=len(operation_findings),
                            source_finding_count=len(source_findings),
                            scope_kind=scope_kind, ws_scope_count=len(ws_projection),
                            failure_stage=(payload.get('failure') or {}).get('stage')),
                source_coverage=dict(
                    source_semantics_complete=not limitations and payload.get('status') == 'complete',
                    prediction_basis='staged_program_table' if payload.get('estimate') else None,
                    limitations=limitations),
                report_path='report/report.json', report_status='completed')
            estimate = payload.get('estimate')
            if estimate is not None:
                result['estimate_us'] = estimate['kernel_body_s'] * 1e6
                result['residency'] = estimate['residency']
            if payload.get('failure'):
                result.update(status='failed', stage='done', error=dict(payload['failure']))
            elif estimate is None:
                result.update(status='partial', stage='done')
            else:
                result.update(status='complete', stage='done')
            result['seconds'] = round(time.time() - started, 2)
            write_json(args.output / 'result.json', result)
            return 0 if result['status'] == 'complete' else 3 if result['status'] == 'partial' else 2
        profile = profile_case(case, jit, prim, args.tilesight_source_root, stop_after=stop_after, pipeline_inner_loop_mode=getattr(args, 'pipeline_inner_loop_mode', None))
        from tilesight_for_tilelang.consumer_inputs import source_coverage
        result.update(status=profile.status, stage="report", refusal=profile.refusal,
                      source_coverage=source_coverage(profile))
        result['prediction_scope'] = dict(profile.capture.selection) if profile.capture else {}
        result['diagnostic_count'] = len(profile.progress.payload()['issues'])
        if stop_after:
            payload = profile.payload()
            result['passes'] = payload['passes']
            result['structure'] = (payload.get('structure') or {}).get('summary')
            result['input_issues'] = (payload.get('structure') or {}).get('input_issues', [])
            result['selection'] = (payload.get('selection') or {}).get('summary')
            if stop_after == 'workload':
                result['workload'] = (payload.get('workload') or {}).get('summary')
            if stop_after == 'dependency':
                result['dependency'] = (payload.get('dependency') or {}).get('summary')
            if stop_after in ('execution-structure', 'pipeline-analysis', 'region-layout', 'region-segments', 'region-composition'):
                result['execution_structure'] = (payload.get('execution_structure') or {}).get('summary')
        if stop_after in ('pipeline-analysis', 'region-layout', 'region-segments', 'region-composition'):
            from .pipeline_stage import project
            result['pipeline_analysis'] = project(payload.get('pipeline_analysis') or {})
        if stop_after in ('region-layout', 'region-segments', 'region-composition'):
            from .region_stage import project
            result['region_layout'] = project(payload.get('region_layout') or {})
        if stop_after in ('region-segments', 'region-composition'):
            from .segments_stage import project
            result['region_segments'] = project(payload.get('region_segments') or {})
        if stop_after == 'region-composition':
            from .composition_stage import project
            result['region_composition'] = project(payload.get('region_composition') or {})
        if profile.estimate is not None:
            result["estimate_us"] = profile.estimate.kernel_body_s * 1e6
            result["residency"] = profile.estimate.residency
        from tilesight_for_tilelang.report import write_bundle
        write_bundle(profile, args.output / "report", perfetto=False)
        result.update(stage='done', report_path='report/report.json', report_status='completed')
    except Exception as error:  # a build or model failure is a result of this case
        if result.get('stage') == 'report':
            result['analysis_status'] = result['status']
            result['report_status'] = 'failed'
            result['status'] = 'failed'
        result.update(error={"type": type(error).__name__, "message": str(error)[:2000],
                             "traceback": traceback.format_exc()[-4000:]})
    result["seconds"] = round(time.time() - started, 2)
    write_json(args.output / "result.json", result)
    return 0 if result["status"] == "complete" else 3 if result["status"] in ("refused", "partial") else 2


def run_isolated(case_id: str, output: Path, tilesight_source_root, timeout: float, stop_after=None,
                 pipeline_inner_loop_mode=None, model_route='legacy', suite_name=BASELINE) -> dict:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "",
           "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO), os.environ.get("PYTHONPATH", "")])}
    if tilesight_source_root:
        env["TILESIGHT_SOURCE_ROOT"] = str(tilesight_source_root)
    output.mkdir(parents=True, exist_ok=True)
    attempt = uuid.uuid4().hex
    command = [sys.executable, "-m", "tools.tileops_cases.run", "_model", "--case", case_id,
               "--output", str(output), '--attempt', attempt, '--model-route', model_route,
               '--suite', suite_name]
    if stop_after:
        command += ['--stop-after', stop_after]
    if pipeline_inner_loop_mode is not None:
        command += ['--pipeline-inner-loop-mode', pipeline_inner_loop_mode]
    try:
        with (output / "worker.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"case_id": case_id, "status": "failed", "stage": "timeout", "error": {"type": "Timeout",
                                                                                      "message": "%ss" % timeout}}
    path = output / "result.json"
    if not path.is_file():
        return {"case_id": case_id, "status": "failed", "stage": "worker", "error": {
            "type": "WorkerCrashed", "message": "no result.json; see worker.log"}}
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get('attempt') != attempt:
        return {'case_id':case_id, 'status':'failed', 'stage':'worker', 'error': {
            'type':'StaleWorkerResult', 'message':'worker did not publish a result for this attempt'}}
    return result


def coverage_summary(results, stop_after=None):
    if stop_after == 'region-segments':
        from .segments_stage import summary
        return summary(results)
    if stop_after == 'region-composition':
        from .composition_stage import summary
        return summary(results)
    if stop_after == 'region-layout':
        from .region_stage import summary
        return summary(results)
    if stop_after == 'pipeline-analysis':
        from .pipeline_stage import summary
        return summary(results)
    if stop_after == 'execution-structure':
        outcomes, diagnostics = collections.Counter(), collections.Counter()
        for row in results:
            stage = (row.get('passes') or {}).get(stop_after, {})
            summary = row.get('execution_structure') or {}
            if stage.get('execution_status') == 'completed':
                outcomes['execution_structure_' + summary.get('coverage_status', 'unknown')] += 1
                diagnostics.update(summary.get('diagnostic_codes', {}).keys())
            else:
                failed = next((s for s in ('entry', 'capture', 'structure', 'selection', stop_after)
                               if (row.get('passes') or {}).get(s, {}).get('execution_status') == 'failed'), None)
                outcomes['entry_or_capture_failed' if failed in ('entry', 'capture') or row.get('stage') in ('case', 'build')
                         else (failed + '_failed') if failed else row.get('stage', 'worker_unknown')] += 1
        return dict(cases=len(results), analysis_scope=stop_after, outcomes=dict(outcomes),
                    diagnostic_cases=dict(diagnostics), report_failures=sum(r.get('report_status') == 'failed' for r in results),
                    status=dict(collections.Counter(r['status'] for r in results)))
    if stop_after == 'selection':
        outcomes, reasons, choices = collections.Counter(), collections.Counter(), collections.Counter()
        dimensions = {name: collections.Counter() for name in
                      ('control_selection_status', 'participation_status', 'context_status', 'attribution_status')}
        for row in results:
            stage = (row.get('passes') or {}).get('selection', {})
            selected = row.get('selection') or {}
            if stage.get('execution_status') == 'completed':
                outcomes['selection_' + selected.get('coverage_status', 'unknown')] += 1
                reasons.update(set(i['reason'] for i in selected.get('issues', [])))
                choices.update(selected.get('choices', {}))
                for name, counts in dimensions.items():
                    counts[selected.get(name, 'not_assessed')] += 1
            else:
                entry_failed = row.get('stage') in ('case', 'build') or any(
                    (row.get('passes') or {}).get(s, {}).get('execution_status') == 'failed'
                    for s in ('entry', 'capture'))
                outcomes['entry_or_capture_failed' if entry_failed else 'selection_or_upstream_failed'] += 1
        return dict(cases=len(results), analysis_scope='selection', outcomes=dict(outcomes),
                    coverage_dimensions={name: dict(counts) for name, counts in dimensions.items()},
                    reasons=dict(reasons), choices=dict(choices),
                    report_failures=sum(r.get('report_status') == 'failed' for r in results),
                    status=dict(collections.Counter(r['status'] for r in results)))
    if stop_after == 'dependency':
        from .dependency_stage import summary
        return summary(results)
    if stop_after == 'workload':
        outcomes, reasons, inherited = collections.Counter(), collections.Counter(), collections.Counter()
        for row in results:
            passes, work = row.get('passes') or {}, row.get('workload') or {}
            if passes.get('workload', {}).get('execution_status') == 'completed':
                outcome = 'workload_' + work.get('coverage_status', 'unknown')
                reasons.update(work.get('diagnostic_codes', {}).keys())
                if work.get('unresolved_quantity_count'):
                    reasons['unresolved_quantity'] += 1
            else:
                failed = next((s for s in ('entry', 'capture', 'structure', 'selection', 'workload')
                               if passes.get(s, {}).get('execution_status') == 'failed'), None)
                outcome = ('entry_or_capture_failed' if failed in ('entry', 'capture') or row.get('stage') in ('case', 'build')
                           else failed + '_failed' if failed else
                           'timeout' if row.get('stage') == 'timeout' else 'worker_or_stage_unknown')
                problem = row.get('refusal') or row.get('error') or {}
                reasons[problem.get('code') or problem.get('type') or outcome] += 1
            outcomes[outcome] += 1
            context = row.get('selection') if row.get('selection') is not None else row.get('structure')
            inherited.update(set(i['reason'] for i in (context or {}).get('issues', [])))
            inherited.update(set(i['code'] for i in row.get('input_issues', [])))
        return {'cases': len(results), 'analysis_scope': 'workload', 'scope': 'per_invocation',
                'outcomes': dict(outcomes), 'local_or_execution_reasons': dict(reasons.most_common()),
                'inherited_context_reasons': dict(inherited.most_common()),
                'report_failures': sum(r.get('report_status') == 'failed' for r in results),
                'status': dict(collections.Counter(r['status'] for r in results))}
    if stop_after == 'structure':
        outcomes, reasons = collections.Counter(), collections.Counter()
        for row in results:
            structural = row.get('structure') or {}
            stage = (row.get('passes') or {}).get('structure', {})
            if stage.get('execution_status') == 'completed':
                outcomes['structure_' + structural.get('coverage_status', 'unknown')] += 1
                reasons.update(set(i['reason'] for i in structural.get('issues', [])))
                reasons.update(set(i['code'] for i in row.get('input_issues', [])))
            else:
                known_entry_failure = row.get('stage') in ('case', 'build') or any(
                    (row.get('passes') or {}).get(name, {}).get('execution_status') == 'failed'
                    for name in ('entry', 'capture'))
                outcomes['structure_failed' if stage.get('execution_status') == 'failed' else
                         'entry_or_capture_failed' if known_entry_failure else 'execution_stage_unknown'] += 1
                problem = row.get('refusal') or row.get('error') or {}
                reasons[problem.get('code') or problem.get('type') or row.get('stage', 'unknown')] += 1
        return {'cases': len(results), 'analysis_scope': 'structure',
                'status': dict(collections.Counter(r['status'] for r in results)),
                'report_failures': sum(r.get('report_status') == 'failed' for r in results),
                'outcomes': dict(outcomes), 'cases_with_missing_nodes': sum(
                    bool((r.get('structure') or {}).get('missing_sources')) for r in results),
                'reasons': dict(reasons.most_common())}
    outcomes = collections.Counter()
    for row in results:
        complete = (row.get('source_coverage') or {}).get('source_semantics_complete')
        category = ('no_latency' if row.get('estimate_us') is None else
                    'latency_complete_semantics' if complete is True else
                    'latency_with_gaps' if complete is False else 'latency_coverage_unassessed')
        outcomes[category] += 1
    summary = {'cases': len(results), 'status': dict(collections.Counter(r['status'] for r in results)),
            'outcomes': dict(outcomes),
            'reasons': dict(collections.Counter(
                (r.get('refusal') or {}).get('code') or (r.get('error') or {}).get('type') or r.get('stage')
                for r in results if r.get('estimate_us') is None).most_common())}
    staged = [r for r in results if r.get('model_route') == 'staged']
    if staged:
        def staged_failure_stage(result):
            details = result.get('staged') or {}
            if details.get('failure_stage'):
                return details['failure_stage']
            if details.get('requirement_count', 0):
                return 'requirements'
            if details.get('operation_finding_count', 0):
                return 'operation-findings'
            if details.get('source_finding_count', 0):
                return 'source-findings'
            return (result.get('error') or {}).get('stage') or result.get('stage')
        summary['staged'] = dict(
            scope_kinds=dict(collections.Counter((r.get('staged') or {}).get('scope_kind', 'unclassified')
                                                  for r in staged)),
            failure_stages=dict(collections.Counter(staged_failure_stage(r)
                                                     for r in staged if r.get('estimate_us') is None)),
            requirement_cases=sum((r.get('staged') or {}).get('requirement_count', 0) > 0 for r in staged),
            requirement_count=sum((r.get('staged') or {}).get('requirement_count', 0) for r in staged),
            operation_finding_cases=sum((r.get('staged') or {}).get('operation_finding_count', 0) > 0
                                        for r in staged),
            operation_finding_count=sum((r.get('staged') or {}).get('operation_finding_count', 0)
                                        for r in staged),
            source_finding_cases=sum((r.get('staged') or {}).get('source_finding_count', 0) > 0 for r in staged),
            source_finding_count=sum((r.get('staged') or {}).get('source_finding_count', 0) for r in staged))
    return summary


def coverage(args) -> int:
    suite_name = getattr(args, 'suite', BASELINE)
    suite, _snapshot = load_suite(suite_root(suite_name))
    explicit = set(args.case or ())
    include_deferred = bool(getattr(args, 'include_deferred_persistent', False))
    deferred = (set() if explicit or include_deferred or suite_name != BASELINE else
                {c['id'] for c in suite['cases'] if c['id'] in DEFERRED_FULL_SCAN_CASES})
    skip_reasons = {c['id']: c['skip'] for c in suite['cases'] if c.get('skip')}
    if not explicit:
        deferred.update(skip_reasons)
    cases = [c for c in suite["cases"]
             if (not explicit or c["id"] in explicit) and c['id'] not in deferred]
    unknown = set(args.case or ()) - {c['id'] for c in cases}
    if unknown or not cases:
        raise ValueError('unknown or empty case selection: %s' % sorted(unknown))
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    started = time.time()
    stop_after = getattr(args, 'stop_after', None)
    def checkpoint(state):
        ordered = sorted(results, key=lambda r: r['case_id'])
        write_json(args.output / 'coverage.json', {
            'state': state, 'total_cases': len(cases), 'elapsed_seconds': round(time.time() - started, 2),
            'catalog_cases': len(suite['cases']), 'deferred_cases': sorted(deferred),
            'kernel_inventory': suite.get('inventory_summary'),
            'declared_skips': skip_reasons,
            'suite': suite_name, 'tileops_commit': _snapshot.get('commit'),
            'analysis_scope': stop_after or 'model',
            'model_route': getattr(args, 'model_route', 'legacy'),
            'pipeline_inner_loop_mode': (getattr(args, 'pipeline_inner_loop_mode', None) or 'cap16') if stop_after in ('execution-structure', 'pipeline-analysis', 'region-layout', 'region-segments', 'region-composition') else None,
            'summary': coverage_summary(ordered, stop_after), 'results': ordered})
    checkpoint('running')
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(run_isolated, c["id"], args.output / c["id"], args.tilesight_source_root,
                               args.timeout, stop_after, getattr(args, 'pipeline_inner_loop_mode', None),
                               getattr(args, 'model_route', 'legacy'), suite_name): c for c in cases}
        for future in concurrent.futures.as_completed(futures):
            case = futures[future]
            try:
                row = future.result()
            except Exception as error:
                row = {'case_id': case['id'], 'status': 'failed', 'stage': 'worker',
                       'error': {'type': type(error).__name__, 'message': str(error)}}
            row["op"] = case["op"]
            row['suite'] = suite_name
            if stop_after:
                row['analysis_scope'] = stop_after
            row["kernel"] = case["kernel"]["symbol"]
            results.append(row)
            write_json(args.output / case['id'] / 'result.json', row)
            checkpoint('running')
            print("%-60s %-9s %s" % (case["id"], row["status"], row.get("estimate_us") or
                                     (row.get("refusal") or {}).get("code") or row.get("error", {}).get("type")),
                  flush=True)
    results.sort(key=lambda r: r["case_id"])
    write_csv(results, args.output / "coverage.csv")
    summary = coverage_summary(results, stop_after)
    if stop_after == 'structure':
        write_structure_ledger(results, args.output / 'coverage.md', summary)
    elif stop_after == 'selection':
        write_selection_ledger(results, args.output / 'coverage.md', summary)
    elif stop_after == 'workload':
        write_workload_ledger(results, args.output / 'coverage.md', summary)
    elif stop_after == 'dependency':
        from .dependency_stage import write_ledger
        write_ledger(results, args.output / 'coverage.md', summary)
    elif stop_after == 'execution-structure':
        write_execution_structure_ledger(results, args.output / 'coverage.md', summary)
    elif stop_after == 'pipeline-analysis':
        from .pipeline_stage import write_ledger
        write_ledger(results, args.output / 'coverage.md', summary)
    elif stop_after == 'region-layout':
        from .region_stage import write_ledger
        write_ledger(results, args.output / 'coverage.md', summary)
    elif stop_after == 'region-segments':
        from .segments_stage import write_ledger
        write_ledger(results, args.output / 'coverage.md', summary)
    elif stop_after == 'region-composition':
        from .composition_stage import write_ledger
        write_ledger(results, args.output / 'coverage.md', summary)
    checkpoint('finished')
    print(json.dumps(summary, indent=1))
    return 0


def write_execution_structure_ledger(results, path, summary):
    def cell(value):
        return str(value).replace('|', '\\|').replace('\n', ' ')
    lines = ['# TileOps execution-structure scan', '',
             'P1 execution and diagnostics only. No dependency or latency claim.', '',
             '```json', json.dumps(summary, indent=2), '```', '',
             '| Op | Case | Execution | Structural result | Local diagnostics | Failure | Report |',
             '| --- | --- | --- | --- | --- | --- | --- |']
    for row in results:
        artifact = row.get('execution_structure') or {}
        values = (row.get('op', ''), row['case_id'],
                  (row.get('passes') or {}).get('execution-structure', {}).get('execution_status', 'not_run'),
                  artifact.get('coverage_status', ''), ', '.join(artifact.get('diagnostic_codes', {})),
                  json.dumps(row.get('refusal') or row.get('error') or {}), row.get('report_path', ''))
        lines.append('| ' + ' | '.join(map(cell, values)) + ' |')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_selection_ledger(results, path, summary):
    def cell(value):
        return str(value).replace('|', '\\|').replace('\n', ' ')
    lines = ['# TileOps branch selection scan', '',
             'Only coordinate-independent ordinary branches use the recorded scenario; '
             'coordinate-dependent and incompletely attributed conditions retain guarded alternatives.', '',
             '```json', json.dumps(summary, indent=2), '```', '',
             '| Op | Case | Overall coverage | Control selection | Thread participation | Context | Attribution | Choices | Remaining issues | Report |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for row in results:
        selected = row.get('selection') or {}
        lines.append('| ' + ' | '.join(map(cell, (row.get('op', ''), row['case_id'],
            selected.get('coverage_status', 'not_run'),
            selected.get('control_selection_status', 'not_assessed'),
            selected.get('participation_status', 'not_assessed'),
            selected.get('context_status', 'not_assessed'), selected.get('attribution_status', 'not_assessed'),
            json.dumps(selected.get('choices', {})),
            json.dumps(selected.get('issues', []) or row.get('error') or row.get('refusal') or []),
            row.get('report_path', '')))) + ' |')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_structure_ledger(results, path, summary):
    def cell(value):
        return str(value).replace('|', '\\|').replace('\n', ' ')
    lines = ['# TileOps recursive structure scan', '',
             'Entry/capture and structure only; downstream analysis was not requested.', '',
             '```json', json.dumps(summary, indent=2), '```', '',
             '| Op | Case | Entry | Capture | Structure | Coverage | Missing nodes | Issue / cause |',
             '| --- | --- | --- | --- | --- | --- | ---: | --- |']
    for row in results:
        passes = row.get('passes') or {}
        structure = row.get('structure') or {}
        problem = row.get('refusal') or row.get('error') or {}
        reasons = sorted(set(i['reason'] for i in structure.get('issues', [])))
        reasons += [i['code'] for i in row.get('input_issues', [])]
        if problem:
            reasons.append(str(problem.get('code') or problem.get('type')) + ': ' + problem.get('message', ''))
        lines.append('| ' + ' | '.join(map(cell, (row['op'], row['case_id'],
            passes.get('entry', {}).get('execution_status', 'not_observed'),
            passes.get('capture', {}).get('execution_status', 'not_observed'),
            passes.get('structure', {}).get('execution_status', 'not_observed'),
            structure.get('coverage_status', 'not_assessed'),
            len(structure.get('missing_sources', [])) if structure else 'not_assessed',
            '; '.join(reasons)))) + ' |')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_workload_ledger(results, path, summary):
    def cell(value):
        return str(value).replace('|', '\\|').replace('\n', ' ')
    lines = ['# TileOps single-operation workload scan', '',
             'Per-invocation facts only; no aggregate work or latency requested.', '',
             '```json', json.dumps(summary, indent=2), '```', '',
             '| Op | Case | Entry | Capture | Structure execution / coverage | Workload execution / coverage | Local findings | Inherited findings | Report |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for row in results:
        passes, structure, work = row.get('passes') or {}, row.get('structure') or {}, row.get('workload') or {}
        def execution(stage):
            return passes.get(stage, {}).get('execution_status', 'not_observed')
        context = row.get('selection') if row.get('selection') is not None else structure
        inherited = [i['reason'] for i in context.get('issues', [])] + [i['code'] for i in row.get('input_issues', [])]
        local = dict(work.get('diagnostic_codes', {}))
        if work.get('unresolved_quantity_count'):
            local['unresolved_quantities'] = work['unresolved_quantity_count']
        problem = row.get('refusal') or row.get('error')
        if problem:
            local['execution_problem'] = problem
        lines.append('| ' + ' | '.join(map(cell, (row.get('op', ''), row['case_id'], execution('entry'), execution('capture'),
            execution('structure') + ' / ' + structure.get('coverage_status', 'not_assessed'),
            execution('workload') + ' / ' + work.get('coverage_status', 'not_assessed'),
            json.dumps(local, ensure_ascii=False), '; '.join(sorted(set(inherited))), row.get('report_status', 'not_observed')))) + ' |')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=("list", "check", "inventory", "model", "coverage", "_model"))
    parser.add_argument("--case", action="append", help="case id (repeatable for coverage)")
    parser.add_argument('--suite', choices=SUITES, default=BASELINE)
    parser.add_argument('--include-deferred-persistent', action='store_true',
                        help='include scalability cases deferred by the current full-catalog milestone')
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tilesight-source-root", default=os.environ.get("TILESIGHT_SOURCE_ROOT"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument('--stop-after', choices=('structure', 'selection', 'workload', 'dependency', 'execution-structure', 'pipeline-analysis', 'region-layout', 'region-segments', 'region-composition'))
    parser.add_argument('--pipeline-inner-loop-mode', choices=('full', 'cap16'), default=None)
    parser.add_argument('--model-route', choices=('legacy', 'staged'), default='legacy')
    parser.add_argument('--attempt', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.pipeline_inner_loop_mode is not None and args.stop_after not in ('execution-structure', 'pipeline-analysis', 'region-layout', 'region-segments', 'region-composition'):
        parser.error('--pipeline-inner-loop-mode requires --stop-after execution-structure, pipeline-analysis, region-layout, region-segments or region-composition')
    if args.model_route == 'staged' and args.stop_after is not None:
        parser.error('--model-route staged runs the complete staged route and cannot be combined with --stop-after')
    if args.mode == "list":
        suite, _ = load_suite(suite_root(args.suite))
        for case in suite["cases"]:
            print("%-60s %-40s %s" % (case["id"], case["op"], case["kernel"]["symbol"]))
        return 0
    if args.mode == 'inventory':
        if not (suite_root(args.suite) / 'kernels.yaml').is_file():
            parser.error('inventory requires a suite with a central kernels.yaml (use --suite tileops-v0.1.0)')
        from .inventory import audit_catalog
        print(json.dumps(audit_catalog(suite_root(args.suite)), indent=2))
        return 0
    if args.mode == "check":
        suite, snapshot = load_suite(suite_root(args.suite))
        print("%d cases, snapshot %s (TileOps %s): OK" % (len(suite["cases"]), snapshot["id"], snapshot["commit"]))
        if suite.get('inventory_scope') == 'kernel_subclasses':
            from .inventory import audit_catalog
            inventory = audit_catalog(suite_root(args.suite))
            inventory.pop('kernel_cases')
            print(json.dumps(inventory, sort_keys=True))
        return 0
    if args.output is None:
        parser.error("--output is required")
    if args.mode == "_model":
        args.case = args.case[0]
        return model_worker(args)
    if args.mode == "model":
        if not args.case or len(args.case) != 1:
            parser.error("model needs exactly one --case")
        result = run_isolated(args.case[0], args.output, args.tilesight_source_root, args.timeout,
                              args.stop_after, args.pipeline_inner_loop_mode, args.model_route, args.suite)
        print(json.dumps({k: result.get(k) for k in ("case_id", "status", "estimate_us", "refusal", "error",
                                                   "source_coverage", "passes", "structure", "analysis_scope",
                                                   "workload", "dependency", "input_issues", "report_status")}, default=str))
        return 0 if result["status"] == "complete" else 3 if result["status"] in ("refused", "partial") else 2
    return coverage(args)


if __name__ == "__main__":
    raise SystemExit(main())
