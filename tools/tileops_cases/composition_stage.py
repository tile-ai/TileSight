"""Independent scan classification for P3-B, not a latency success count."""
from collections import Counter
import json


def project(report):
    result = dict(report.get('summary') or {})
    result.update(schema=report.get('schema'), canonical_product=report.get('canonical_product'))
    result['diagnostic_codes'] = dict(Counter(d[-1] for d in report.get('diagnostics', ())))
    inherited = report.get('inherited_context') or {}
    result['inherited_p1_findings'] = len(inherited.get('p1_diagnostics', ()))
    result['inherited_p2_unresolved'] = result.get('inherited_requirement_count',
        (inherited.get('p2_summary') or {}).get('unresolved_requirement_count', 0))
    return result


def outcome(row, stage='region-composition'):
    if row.get('report_status') == 'failed':
        return 'report_failed'
    passes = row.get('passes') or {}
    if passes.get(stage, {}).get('execution_status') != 'completed':
        failed = next((s for s, v in passes.items() if v.get('execution_status') == 'failed'), None)
        return failed + '_failed' if failed else row.get('stage', 'worker_unknown')
    data = row.get(stage.replace('-', '_')) or {}
    prefix = 'segments' if stage == 'region-segments' else 'composition'
    if data.get('diagnostic_count'):
        return prefix + '_with_diagnostics'
    if data.get('target_requirement_count') and not data.get('deferred_region_count'):
        return prefix + '_with_target_requirements'
    return prefix + '_with_deferred_regions' if data.get('deferred_region_count') else prefix + '_completed'


def summary(results, stage='region-composition'):
    fields = ('segment_count', 'region_count', 'relation_count', 'diagnostic_count', 'assumption_count',
              'loop_completion_assumption_count', 'evaluation_count', 'assembly_diagnostic_count',
              'consumed_instance_count', 'deferred_region_count', 'inherited_p1_findings', 'inherited_p2_unresolved',
              'chain_count', 'boundary_count', 'group_count', 'source_finding_count', 'target_requirement_count')
    codes = Counter()
    for row in results:
        codes.update((row.get(stage.replace('-', '_')) or {}).get('diagnostic_codes', {}))
    result = dict(cases=len(results), analysis_scope=stage,
        outcomes=dict(Counter(outcome(r, stage) for r in results)), diagnostic_codes=dict(codes),
        composition_executed=sum((r.get('passes') or {}).get(stage, {}).get('execution_status') == 'completed'
                                 for r in results),
        report_failures=sum(r.get('report_status') == 'failed' for r in results),
        totals={f: sum((r.get(stage.replace('-', '_')) or {}).get(f, 0) for r in results) for f in fields},
        downstream='Program emission and latency not run')
    if stage == 'region-segments':
        result['segments_executed'] = result.pop('composition_executed')
        result['downstream'] = 'P3-C assembly, Program emission and latency not run'
    return result

def write_ledger(results, path, totals, stage='region-composition'):
    lines = ['# TileOps region ' + ('segment analysis' if stage == 'region-segments' else 'composition') + ' scan', '',
        'P3-B local parsing / P3-C assembly results. Deferred WS, inherited findings and local gaps remain separate. '
        'No Program or latency claim.', '', '```json', json.dumps(totals, indent=2), '```', '',
        '| Case | Operator | Outcome | Chains / segments | Relations | Local gaps | Deferred | Assumptions / loop completions | Inherited P1 / P2 | Report |',
        '|---|---|---|---|---|---|---|---|---|---|']
    for row in results:
        value = row.get(stage.replace('-', '_')) or {}
        cells = [row['case_id'], row.get('op', ''), outcome(row, stage), value.get('chain_count', value.get('segment_count', 0)),
                 value.get('relation_count', 0), value.get('diagnostic_count', 0),
                 value.get('deferred_region_count', 0), '%s / %s' % (value.get('assumption_count', 0),
                                                                              value.get('loop_completion_assumption_count', 0)),
                 '%s / %s' % (value.get('inherited_p1_findings', 0), value.get('inherited_p2_unresolved', 0)),
                 '[report](%s/report/report.md)' % row['case_id'] if row.get('report_status') == 'completed' else 'unavailable']
        lines.append('| ' + ' | '.join(str(c).replace('|', '\\|').replace('\n', ' ') for c in cells) + ' |')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
