"""Dependency scan accounting; inventory execution is not relation coverage."""
from collections import Counter
import json


def outcome(row):
    passes = row.get('passes') or {}
    summary = row.get('dependency') or {}
    if passes.get('dependencies', {}).get('execution_status') == 'completed':
        routing = (summary.get('ordinary_routing') or {}).get('status')
        if routing in ('skipped_ws', 'unclassified_ws'):
            return routing
        relations = summary.get('relation_analysis', {}).get('execution_status')
        coverage = summary.get('coverage_status', 'not_assessed')
        if relations != 'completed':
            return 'dependency_not_assessed'
        return 'dependency_' + coverage
    failed = next((s for s in ('entry', 'capture', 'structure', 'selection', 'dependencies')
                   if passes.get(s, {}).get('execution_status') == 'failed'), None)
    if failed in ('entry', 'capture') or row.get('stage') in ('case', 'build'):
        return 'entry_or_capture_failed'
    if failed:
        return 'dependency_failed' if failed == 'dependencies' else failed + '_failed'
    return 'timeout' if row.get('stage') == 'timeout' else 'worker_or_stage_unknown'


def summary(results):
    local, inherited = Counter(), Counter()
    for row in results:
        local.update((row.get('dependency') or {}).get('diagnostic_codes', {}).keys())
        problem = row.get('refusal') or row.get('error') or {}
        if problem:
            local[problem.get('code') or problem.get('type') or 'execution_problem'] += 1
        context = row.get('selection') if row.get('selection') is not None else row.get('structure')
        inherited.update(set(i['reason'] for i in (context or {}).get('issues', [])))
        inherited.update(set(i['code'] for i in row.get('input_issues', [])))
    return dict(cases=len(results), analysis_scope='dependency',
                ordinary_cases=sum((r.get('dependency') or {}).get('ordinary_routing', {}).get('status') == 'ordinary'
                                   for r in results if (r.get('dependency') or {}).get('ordinary_routing')),
                outcomes=dict(Counter(outcome(r) for r in results)),
                local_or_execution_reasons=dict(local), inherited_context_reasons=dict(inherited),
                report_failures=sum(r.get('report_status') == 'failed' for r in results),
                status=dict(Counter(r['status'] for r in results)))


def write_ledger(results, path, counts):
    def cell(value):
        return str(value).replace('|', '\\|').replace('\n', ' ')
    lines = ['# TileOps dependency-stage scan', '',
             'Traversal and candidate discovery are not complete event projection. WS cases are skipped separately. '
             'Workload and latency were not requested.', '',
             '```json', json.dumps(counts, indent=2), '```', '',
             '| Op | Case | Outcome | Stage execution | Relation analysis | Local findings | Inherited findings | Seconds | Report status | Report path (relative to case) |',
             '| --- | --- | --- | --- | --- | --- | --- | ---: | --- | --- |']
    for row in results:
        dependency = row.get('dependency') or {}
        context = row.get('selection') if row.get('selection') is not None else row.get('structure')
        inherited = [i['reason'] for i in (context or {}).get('issues', [])]
        inherited += [i['code'] for i in row.get('input_issues', [])]
        local = dict(dependency.get('diagnostic_codes', {}))
        problem = row.get('refusal') or row.get('error')
        if problem:
            local['execution_problem'] = problem
        values = (row.get('op', ''), row['case_id'], outcome(row),
                  (row.get('passes') or {}).get('dependencies', {}).get('execution_status', 'not_observed'),
                  dependency.get('relation_analysis', {}).get('execution_status', 'not_run'),
                  json.dumps(local, ensure_ascii=False), '; '.join(sorted(set(inherited))),
                  row.get('seconds', ''), row.get('report_status', 'not_observed'), row.get('report_path', ''))
        lines.append('| ' + ' | '.join(map(cell, values)) + ' |')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
