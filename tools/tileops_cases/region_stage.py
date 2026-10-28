"""P3-A scan views; layout completion is distinct from upstream completeness."""
from collections import Counter
import json


def project(report):
    result = dict(report.get('summary') or {})
    result['schema'] = report.get('schema')
    result['canonical_product'] = report.get('canonical_product', 'legacy_layout')
    inherited = report.get('inherited_context') or {}
    result['inherited_p1_findings'] = len(inherited.get('p1_diagnostics', []))
    result['inherited_p2_unresolved'] = (inherited.get('p2_summary') or {}).get('unresolved_requirement_count', 0)
    return result


def outcome(row):
    if row.get('report_status') == 'failed':
        return 'report_failed'
    passes = row.get('passes') or {}
    if passes.get('region-layout', {}).get('execution_status') != 'completed':
        failed = next((s for s, value in passes.items() if value.get('execution_status') == 'failed'), None)
        return failed + '_failed' if failed else row.get('stage', 'worker_unknown')
    layout = row.get('region_layout') or {}
    if layout.get('diagnostic_count'):
        return 'layout_with_diagnostics'
    return 'layout_with_deferred_regions' if layout.get('deferred_region_count') else 'layout_completed'


def summary(results):
    fields = ('segment_count', 'empty_region_count', 'analyzed_loop_count', 'outer_loop_count', 'deferred_region_count',
              'instance_count', 'ownership_count', 'diagnostic_count', 'inherited_p1_findings',
              'inherited_p2_unresolved', 'chain_count', 'loop_record_count', 'group_count',
              'operation_bundle_count', 'context_count', 'reduction_count')
    return dict(cases=len(results), analysis_scope='region-layout',
                outcomes=dict(Counter(outcome(r) for r in results)),
                totals={f: sum((r.get('region_layout') or {}).get(f, 0) for r in results) for f in fields},
                layout_executed=sum((r.get('passes') or {}).get('region-layout', {}).get('execution_status') == 'completed'
                                    for r in results),
                report_failures=sum(r.get('report_status') == 'failed' for r in results),
                downstream='P3-B, Program emission and latency not run')


def write_ledger(results, path, totals):
    lines = ['# TileOps region layout scan', '',
             'P3-A only. Inherited findings and deferred WS do not disappear when layout completes. '
             'Canonical A emits reduction chains and loop reconstruction records. '
             'Segmentation is reserved for C. Dependency analysis, Program emission and latency have not run.', '',
             '```json', json.dumps(totals, indent=2), '```', '',
             '| Case | Operator | Outcome | Chains / operation bundles | P2 loops / outer loops | Deferred | Owned / input instances | Local gaps | Inherited P1 / P2 | Report |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for row in results:
        value = row.get('region_layout') or {}
        cells = [row['case_id'], row.get('op', ''), outcome(row),
                 '%s / %s' % (value.get('chain_count', 0), value.get('operation_bundle_count', 0)),
                 '%s / %s' % (value.get('analyzed_loop_count', 0), value.get('outer_loop_count', 0)),
                 value.get('deferred_region_count', 0),
                 '%s / %s' % (value.get('ownership_count', 0), value.get('instance_count', 0)),
                 value.get('diagnostic_count', 0),
                 '%s / %s' % (value.get('inherited_p1_findings', 0), value.get('inherited_p2_unresolved', 0)),
                 '[report](%s/report/report.md)' % row['case_id'] if row.get('report_status') == 'completed' else 'not available']
        lines.append('| ' + ' | '.join(str(c).replace('|', '\\|').replace('\n', ' ') for c in cells) + ' |')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
