"""Independent scan classification for P3-B, not a latency success count."""
from collections import Counter
import json


def project(report):
    result = dict(report.get('summary') or {})
    result['diagnostic_codes'] = dict(Counter(d[-1] for d in report.get('diagnostics', ())))
    inherited = report.get('inherited_context') or {}
    result['inherited_p1_findings'] = len(inherited.get('p1_diagnostics', ()))
    result['inherited_p2_unresolved'] = result.get('inherited_requirement_count',
        (inherited.get('p2_summary') or {}).get('unresolved_requirement_count', 0))
    return result


def outcome(row):
    if row.get('report_status') == 'failed':
        return 'report_failed'
    passes = row.get('passes') or {}
    if passes.get('region-composition', {}).get('execution_status') != 'completed':
        failed = next((s for s, v in passes.items() if v.get('execution_status') == 'failed'), None)
        return failed + '_failed' if failed else row.get('stage', 'worker_unknown')
    data = row.get('region_composition') or {}
    if data.get('diagnostic_count'):
        return 'composition_with_diagnostics'
    return 'composition_with_deferred_regions' if data.get('deferred_region_count') else 'composition_completed'


def summary(results):
    fields = ('segment_count', 'region_count', 'relation_count', 'diagnostic_count', 'assumption_count',
              'loop_completion_assumption_count', 'loop_closed_protocol_count',
              'consumed_instance_count', 'deferred_region_count', 'inherited_p1_findings', 'inherited_p2_unresolved')
    codes = Counter()
    for row in results:
        codes.update((row.get('region_composition') or {}).get('diagnostic_codes', {}))
    return dict(cases=len(results), analysis_scope='region-composition',
        outcomes=dict(Counter(outcome(r) for r in results)), diagnostic_codes=dict(codes),
        composition_executed=sum((r.get('passes') or {}).get('region-composition', {}).get('execution_status') == 'completed'
                                 for r in results),
        report_failures=sum(r.get('report_status') == 'failed' for r in results),
        totals={f: sum((r.get('region_composition') or {}).get(f, 0) for r in results) for f in fields},
        downstream='Program emission and latency not run')


def write_ledger(results, path, totals):
    lines = ['# TileOps region composition scan', '',
        'P3-B stage results. Deferred WS, inherited findings and local semantic gaps remain separate. '
        'No Program or latency claim.', '', '```json', json.dumps(totals, indent=2), '```', '',
        '| Case | Operator | Outcome | Segments | Relations | Local gaps | Deferred | Assumptions / loop completions | Inherited P1 / P2 | Report |',
        '|---|---|---|---|---|---|---|---|---|---|']
    for row in results:
        value = row.get('region_composition') or {}
        cells = [row['case_id'], row.get('op', ''), outcome(row), value.get('segment_count', 0),
                 value.get('relation_count', 0), value.get('diagnostic_count', 0),
                 value.get('deferred_region_count', 0), '%s / %s' % (value.get('assumption_count', 0),
                                                                              value.get('loop_completion_assumption_count', 0)),
                 '%s / %s' % (value.get('inherited_p1_findings', 0), value.get('inherited_p2_unresolved', 0)),
                 '[report](%s/report/report.md)' % row['case_id'] if row.get('report_status') == 'completed' else 'unavailable']
        lines.append('| ' + ' | '.join(str(c).replace('|', '\\|').replace('\n', ' ') for c in cells) + ' |')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
