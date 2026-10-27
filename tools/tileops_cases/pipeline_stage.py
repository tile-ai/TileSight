"""Scan projections of the P2 report; no semantic inference or repair."""
from collections import Counter
import json


def project(report):
    result = dict(report.get('summary', {}))
    counts = Counter()
    for scope in report.get('scopes', []):
        same = scope.get('same_round') or {}
        cross = scope.get('cross_round') or {}
        for component, rows in (
            ('same_round', same.get('diagnostics', [])),
            ('cross_round', cross.get('diagnostics', [])),
            ('memory', ((cross.get('memory') or {}).get('result') or {}).get('findings', [])),
            ('issue', (cross.get('issue') or {}).get('diagnostics', [])),
            ('synchronization', (cross.get('synchronization') or {}).get('diagnostics', [])),
            ('deferred_instances', scope.get('deferred_instances', [])),
            ('deferred_regions', scope.get('deferred_regions', [])),
            ('inherited_scope', scope.get('inherited_diagnostics', [])),
        ):
            if rows:
                counts[component] += len(rows)
    inherited = report.get('inherited_context') or {}
    for name in ('p1_diagnostics', 'input_issues'):
        if inherited.get(name):
            counts[name] += len(inherited[name])
    result['ws_deferred_count'] = sum(d.get('code') in ('ws_conversion_deferred', 'ws_candidate_conversion_deferred')
                                     for d in inherited.get('p1_diagnostics', []))
    selected = inherited.get('selected_structure_summary') or {}
    if selected.get('issues'):
        counts['selected_structure_issues'] += len(selected['issues'])
    result['diagnostic_counts'] = dict(counts)
    result['relation_count'] = sum(len(s.get('relations') or []) for s in report.get('scopes', []))
    return result


def outcome(row):
    passes = row.get('passes') or {}
    if row.get('report_status') == 'failed':
        return 'report_failed'
    if passes.get('pipeline-analysis', {}).get('execution_status') != 'completed':
        failed = next((s for s in ('entry', 'capture', 'structure', 'selection', 'execution-structure', 'pipeline-analysis')
                       if passes.get(s, {}).get('execution_status') == 'failed'), None)
        return failed + '_failed' if failed else row.get('stage', 'worker_unknown')
    p2 = row.get('pipeline_analysis') or {}
    if not p2.get('identified_scope_count'):
        return 'deferred_scopes_only' if p2.get('deferred_scope_count') or p2.get('ws_deferred_count') else 'no_pipeline_scope'
    if p2.get('deferred_scope_count') or p2.get('ws_deferred_count'):
        return 'analyzed_and_deferred_scopes'
    return 'completed_with_diagnostics' if p2.get('diagnostic_counts') else 'completed_no_reported_diagnostics'


def summary(results):
    diagnostics, assumptions, assumption_cases = Counter(), Counter(), Counter()
    for row in results:
        p2 = row.get('pipeline_analysis') or {}
        diagnostics.update(p2.get('diagnostic_counts', {}).keys())
        for key in ('condition_assumption_count', 'recurrence_assumption_count'):
            count = p2.get(key, 0)
            assumptions[key] += count
            assumption_cases[key] += bool(count)
    return dict(cases=len(results), analysis_scope='pipeline-analysis',
        outcomes=dict(Counter(outcome(r) for r in results)), diagnostic_cases=dict(diagnostics),
        assumptions=dict(assumptions), assumption_cases=dict(assumption_cases),
        p2_executed=sum((r.get('passes') or {}).get('pipeline-analysis', {}).get('execution_status') == 'completed' for r in results),
        identified_scopes=sum((r.get('pipeline_analysis') or {}).get('identified_scope_count', 0) for r in results),
        deferred_scopes=sum((r.get('pipeline_analysis') or {}).get('deferred_scope_count', 0) for r in results),
        report_failures=sum(r.get('report_status') == 'failed' for r in results),
        status=dict(Counter(r['status'] for r in results)),
        completeness='Partial relation analysis; execution completion is not semantic completeness.')


def write_ledger(results, path, totals):
    lines = ['# TileOps P2 scan', '',
        'Pipeline-local relation analysis only. WS conversion, P3, Program emission and latency were not run.', '',
        'Diagnostic counts can overlap; assumptions are separate and do not establish exact coverage. Memory remainders are not errors.', '',
        '```json', json.dumps(totals, indent=2), '```', '',
        '| Case | Operator | Outcome | Pipeline / deferred scopes | Relations | Diagnostics | Condition / recurrence assumptions | Report |',
        '|---|---|---|---|---|---|---|---|']
    for row in results:
        p2 = row.get('pipeline_analysis') or {}
        cells = [row['case_id'], row.get('op', ''), outcome(row),
                 '%s / %s' % (p2.get('identified_scope_count', 0), p2.get('deferred_scope_count', 0)),
                 str(p2.get('relation_count', 0)), json.dumps(p2.get('diagnostic_counts', {})),
                 '%s / %s' % (p2.get('condition_assumption_count', 0), p2.get('recurrence_assumption_count', 0)),
                 '[report](%s/report/report.md)' % row['case_id'] if row.get('report_status') == 'completed' else 'not available']
        lines.append('| ' + ' | '.join(str(c).replace('|', '\\|').replace('\n', ' ') for c in cells) + ' |')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
