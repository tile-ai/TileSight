"""Merge scan evidence without changing model results; generate an audit table."""
import argparse
import csv
import json
import shutil
import statistics
from collections import Counter
from pathlib import Path


def baseline_record(row):
    """Historical model support is not a current large-case measurement."""
    if row is None:
        return {'status': 'no_representative_observation'}
    return {'status': row['disposition'], 'test_id': row['test_id'],
            'latency_s': row.get('latency_best_s'),
            'measurement_scope': 'historical_model_only_original_parameters'}


def compare_sessions(captures, prediction):
    """Only stable, validated sessions establish a prediction error."""
    active = [r for r in captures if not r.get('post_capture_exclusion')]
    valid = [r for r in active if r.get('comparison_valid')]
    result = {'session_count': len(captures), 'valid_session_count': len(valid),
              'effective_session_count': len(active), 'excluded_session_count': len(captures) - len(active),
              'status': 'not_measured' if not captures else 'insufficient_valid_sessions'}
    if len(active) != 3 or len(valid) != 3:
        return result
    sessions = [r.get('session') for r in active]
    if any(type(s) is not int for s in sessions) or set(sessions) != {1, 2, 3}:
        result['status'] = 'invalid_session_identity'
        return result
    medians = [r['cupti_median_s'] for r in valid]
    median = statistics.median(medians)
    spread = (max(medians) - min(medians)) / median
    result.update(status='valid' if spread <= .05 else 'session_drift',
                  cupti_median_s=median, between_session_spread=spread)
    if spread <= .05 and prediction is not None:
        result['signed_error_percent'] = (prediction / median - 1) * 100
        result['investigate_over_10_percent'] = abs(result['signed_error_percent']) > 10
    return result


def apply_measurement_exclusions(captures, documents):
    """Annotate reviewed exclusions; retain original samples and valid flags."""
    result = [dict(row) for row in captures]
    seen = set()
    for document in documents:
        if document.get('schema') != 'tileops-scan-measurement-exclusions/v1':
            raise ValueError('invalid measurement exclusions schema')
        for item in document['exclusions']:
            key = (document['run'], item['case_id'], item['session'])
            if key in seen or not item.get('reason'):
                raise ValueError('duplicate exclusion or missing reason')
            seen.add(key)
            matches = [r for r in result if (r.get('runtime_run'), r['case_id'], r['session']) == key]
            if len(matches) != 1:
                raise ValueError(f'exclusion must match exactly one original session: {key}')
            matches[0]['post_capture_exclusion'] = dict(item)
    return result


def phase_cost_summary(profile):
    """Describe submitted Timing, without claiming measured hardware utilization."""
    native = profile.get('tilesight_native_latency') or {}
    timing = native.get('periodic_best_order') or {}
    region = native.get('region') or {}
    phases = native.get('phase_timings') or []
    linear = bool(phases) and all(r.get('kind') in ('phase', 'sequence') for r in region.get('regions', []))
    services = Counter()
    for phase in phases:
        for resource, service, *_ in phase.get('resources', []):
            services[resource] += service
    return {'execution_kind': native.get('execution_kind'),
            'timing_record_count': len(phases),
            'resource_service_s': dict(services),
            'service_sum_scope': 'straight_line_per_work_unit' if linear else 'unweighted_timing_records_not_whole_kernel',
            'dominant_service': max(services, key=services.get) if linear and services else None,
            'dominant_service_scope': 'model_service_only_not_measured_bottleneck',
            'per_work_unit_s': timing.get('per_work_unit_s'), 'waves': timing.get('waves'),
            'full_waves': timing.get('full_waves'), 'tail_work_units': timing.get('tail_work_units'),
            'boundary_policy': timing.get('boundary_policy'),
            'assumptions': native.get('assumptions', []) + timing.get('assumptions', [])}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, nargs='+', default=[])
    parser.add_argument('--measurement-exclusions', type=Path, nargs='+', default=[],
                        help='Reviewed run/case/session exclusions; preserve original measurement records')
    parser.add_argument('--static-inventory', type=Path)
    parser.add_argument('--baseline', type=Path,
                        help='Prior source-only full-repository summary; linked, never reused as a new prediction')
    parser.add_argument('--scope-notes', type=Path,
                        help='Source-reviewed shared bases and multi-program wrappers; reporting only')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    inventory = json.loads(args.inventory.read_text())
    scope_notes = {}
    if args.scope_notes:
        notes = json.loads(args.scope_notes.read_text(encoding='utf-8'))
        if notes['tileops_revision'] != inventory['tileops_revision']:
            raise ValueError('scope notes and case inventory refer to different TileOps revisions')
        for group in notes['groups']:
            for name in group['kernel_classes']:
                if name in scope_notes:
                    raise ValueError(f'duplicate scope note for {name}')
                scope_notes[name] = {k: v for k, v in group.items() if k != 'kernel_classes'}
    baseline = {}
    if args.baseline:
        previous = json.loads(args.baseline.read_text(encoding='utf-8'))['payload']
        baseline = {r['kernel_class']: r for r in previous['rows']}
    rows = {}
    for run in args.runs:
        progress = json.loads((run / 'progress.json').read_text())
        for row in progress['rows']:
            row['evidence_directory'] = str(run)
            rows[row['case_id']] = row
    ordered = [rows[r['case_id']] for r in inventory['cases'] if r['case_id'] in rows]
    for row in ordered:
        row['historical_source_only'] = baseline_record(baseline.get(row['observation'].get('kernel_class')))
        run = Path(row['evidence_directory'])
        profile_path = run / (row['case_id'] + '.profile.json')
        if profile_path.exists():
            row['model_cost_explanation'] = phase_cost_summary(json.loads(profile_path.read_text(encoding='utf-8')))
        for suffix in ('.json', '.profile.json', '.tir.txt'):
            path = run / (row['case_id'] + suffix)
            if path.exists():
                shutil.copy2(path, args.output / path.name)
    counts = Counter(r['observation']['status'] for r in ordered)
    runtime_rows = []
    if len({runtime.name for runtime in args.runtime}) != len(args.runtime):
        raise ValueError('runtime directory names must be unique for evidence identity')
    for runtime in args.runtime:
        if (runtime / 'progress.json').exists():
            runtime_rows.extend(dict(r, runtime_run=runtime.name, runtime_evidence_directory=str(runtime))
                                for r in json.loads((runtime / 'progress.json').read_text())['results'])
    runtime_rows = apply_measurement_exclusions(runtime_rows,
        [json.loads(path.read_text(encoding='utf-8')) for path in args.measurement_exclusions])
    for row in ordered:
        captures = [r for r in runtime_rows if r['case_id'] == row['case_id']]
        row['measurement_sessions'] = captures
        row['comparison'] = compare_sessions(captures, row['observation'].get('latency', {}).get('seconds'))
    classes = {r['observation']['kernel_class'] for r in ordered if r['observation'].get('kernel_class')}
    latency_classes = {r['observation']['kernel_class'] for r in ordered if r['observation'].get('latency', {}).get('seconds') is not None}
    summary = {'completed': len(ordered), 'total': len(inventory['cases']), 'statuses': dict(counts),
               'observed_kernel_classes': len(classes), 'latency_kernel_classes': len(latency_classes),
               'uncovered_test_entries': inventory['uncovered_test_entries'], 'rows': ordered}
    if args.static_inventory:
        static = json.loads(args.static_inventory.read_text())
        coverage = []
        for kernel in static['kernels']:
            actual = [r for r in ordered if r['observation'].get('kernel_class') == kernel['kernel_class']]
            expected = [r['case_id'] for r in ordered if kernel['kernel_class'] in r['expected_kernel_classes']]
            planned = [r['case_id'] for r in inventory['cases'] if kernel['kernel_class'] in r['expected_kernel_classes']]
            note = scope_notes.get(kernel['kernel_class'])
            status = ('observed' if actual else 'fixture_not_observed' if expected else
                      'pending_fixture' if planned else 'source_review_only' if note else 'no_large_fixture_selected')
            coverage.append({'kernel_class': kernel['kernel_class'], 'op_classes': kernel['op_classes'],
                             'historical_source_only': baseline_record(baseline.get(kernel['kernel_class'])),
                             'static_extern_candidate': kernel['static_extern_candidate'],
                             'actual_case_ids': [r['case_id'] for r in actual], 'expected_case_ids': expected,
                             'planned_case_ids': planned, 'scope_note': note, 'status': status})
        summary['full_kernel_inventory'] = coverage
    (args.output / 'progress.json').write_text(json.dumps(summary, indent=2))
    with (args.output / 'model-table.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['case_id', 'kernel', 'observed_op_classes', 'test', 'parameters',
                         'resolved_kernel_parameters', 'kernel_config', 'input_arguments', 'primfunc_sha256',
                         'large_size_metric', 'large_size_value', 'historical_model_status', 'historical_test',
                         'status', 'prediction_us', 'process_exit', 'cupti_us', 'signed_error_percent',
                         'comparison_status', 'valid_session_count', 'between_session_spread',
                         'model_resource_hint', 'model_assumptions'])
        for r in ordered:
            o = r['observation']
            latency = o.get('latency', {}).get('seconds')
            writer.writerow([r['case_id'], o.get('kernel_class'),
                             json.dumps(sorted({b['op_class'] for b in o.get('build_observations', []) if b.get('op_class')})),
                             r['nodeid'], json.dumps(r['parameters']),
                             json.dumps(o.get('parameters')), json.dumps(o.get('config')),
                             json.dumps(o.get('arguments')), o.get('primfunc_sha256', ''),
                             r['size_evidence']['metric'], r['size_evidence']['value'],
                             r['historical_source_only']['status'], r['historical_source_only'].get('test_id', ''), o['status'],
                             latency * 1e6 if latency is not None else '', r['process_status'],
                             r['comparison'].get('cupti_median_s', 0)*1e6 or '',
                             r['comparison'].get('signed_error_percent', ''), r['comparison']['status'],
                             r['comparison']['valid_session_count'], r['comparison'].get('between_session_spread', ''),
                             r.get('model_cost_explanation', {}).get('dominant_service') or '',
                             json.dumps(r.get('model_cost_explanation', {}).get('assumptions', []))])
    text = ['# TileOps 大参数扫描结果', '',
            f"已记录 {len(ordered)} / {len(inventory['cases'])} 个测例，实际触达 {len(classes)} 种 kernel，{len(latency_classes)} 种得到模型时间。", '',
            '本表不表示全仓完成。未选择、未触达、模型不完整和实测失败均在 JSON 中单列。', '',
            '三次 session 均有效且中位数漂移不超过 5% 才形成正式误差；10% 仅为调查标记。', '',
            'CSV 中 observed_op_classes 只记录实际观察到的 Op，静态所属候选在 JSON 全仓清单中；',
            'model_resource_hint 仅表示直线程序中模型服务时间最大项，不是实测瓶颈或完整流水约束结论。', '',
            '| Case ID | Kernel | 模型状态 / 比较状态 | 模型 µs | CUPTI µs | 误差 |',
            '| --- | --- | --- | ---: | ---: | ---: |']
    for row in ordered:
        o = row['observation']
        p = o.get('latency', {}).get('seconds')
        c = row['comparison']
        actual = c.get('cupti_median_s')
        error = c.get('signed_error_percent') if c['status'] == 'valid' else None
        fields = [row['case_id'], o.get('kernel_class', row['case_id']).split('.')[-1], o['status'] + ' / ' + c['status'],
                  f'{p*1e6:.3f}' if p is not None else '—', f'{actual*1e6:.3f}' if actual is not None else '—',
                  f'{error:+.2f}%' if error is not None else '—']
        text.append('| ' + ' | '.join(fields) + ' |')
    (args.output / 'report-cn.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k not in ('rows', 'uncovered_test_entries')}))
