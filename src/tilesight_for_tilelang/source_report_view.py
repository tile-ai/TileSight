"""Presentation-only source-profile bridge to the existing HTML/CSV UI.

No cost calculation, device query, physical inference or legacy profiling.
Missing diagnostics and traffic evidence stay missing; raw evidence is retained.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

SCHEMA = 'tilesight-tilelang-source-profile/v1'


def validate_source_report_payload(value: dict[str, Any]) -> dict[str, Any]:
    """Check the envelope and displayed timings, without rerunning analysis."""
    payload = json.loads(json.dumps(value, allow_nan=False))
    if payload.get('schema_version') != SCHEMA:
        raise ValueError('unsupported source report schema')
    if payload.get('status') not in {'complete', 'semantic_incomplete', 'projection_unsupported', 'failed'}:
        raise ValueError('invalid source report status')
    if payload['status'] == 'failed':
        if not isinstance(payload.get('error'), dict):
            raise ValueError('failed source report requires error evidence')
        return payload
    for key in ('entry', 'semantic_summary', 'tilesight_native_latency', 'tilesight_periodic', 'results'):
        if not isinstance(payload.get(key), dict):
            raise ValueError(f'source report requires {key}')
    native = payload['tilesight_native_latency']
    selection = payload['results'].get('kernel_body_latency', {}).get('selected_order', 'periodic_best_order')
    if selection not in {'periodic_best_order', 'periodic_worst_order'}:
        raise ValueError('unknown source latency selection')
    best = native.get(selection)
    if best is not None and payload['results'].get('kernel_body_latency', {}).get('seconds') != best.get('kernel_body_s'):
        raise ValueError('source report result disagrees with native kernel time')

    def duration(number):
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or number < 0:
            raise ValueError('source report timing must be finite and nonnegative')

    for scenario in ('periodic_best_order', 'periodic_worst_order'):
        if native.get(scenario) is not None:
            for key in ('kernel_body_s', 'per_work_unit_s', 'resident_group_s', 'tail_wave_s'):
                if native[scenario].get(key) is not None:
                    duration(native[scenario][key])
    for phase in native.get('phase_timings', []):
        duration(phase['latency_s'])
        for _, service, offset in phase['resources']:
            duration(service)
            duration(offset)
    for loop in payload['tilesight_periodic'].get('loops', []):
        for key in ('best_ii_s', 'worst_ii_s'):
            if loop.get(key) is not None:
                duration(loop[key])
        for _, bound in loop.get('lower_bounds_s', []):
            duration(bound)
        for _, start in loop.get('best_phase_starts_s', []):
            duration(start)
        for phase in loop.get('phases', []):
            if phase.get('latency_s') is not None:
                duration(phase['latency_s'])
            for resource in phase.get('resources', []):
                duration(resource['service_time_s'])
                duration(resource.get('offset_s', 0))
    return payload


def build_source_report_view(payload: dict[str, Any]):
    """Map existing evidence into shared tables; do not invent diagnoses."""
    from .report_view import ReportTable, ReportViewModel, TimelineEntry, TimelineResourceLane, _presentation_tables

    tables, timeline = [], []

    def add(name, columns, rows):
        tables.append(ReportTable(name, tuple(columns), tuple(tuple(r) for r in rows)))

    entry = payload.get('entry', {})
    native = payload.get('tilesight_native_latency', {})
    kernel = entry.get('kernel_id') or entry.get('prim_func_name') or 'TileLang kernel'
    add('summary', ('field', 'value'), [
        ('schema_version', SCHEMA), ('overall_status', payload['status']),
        ('prim_func', kernel), ('device_name', 'H200（模型目标，非本机查询）'),
        ('tilesight_revision', native.get('upstream_revision')), ('source_report', True), ('entry', entry)])
    overview = [('kernel', 'kernel_id', kernel, None, None, 'source entry')]
    best = native.get(payload.get('results', {}).get('kernel_body_latency', {}).get('selected_order', 'periodic_best_order'))
    if best:
        add('native_grid', ('request_id', 'total_s', 'kernel_body_s', 'sm_count',
            'active_physical_ctas', 'effective_resident_ctas_per_sm', 'waves',
            'tail_work_units', 'tail_factor'), [(
            'native.full_kernel', best['kernel_body_s'], best['kernel_body_s'],
            None, None, None, best.get('waves'), best.get('tail_work_units', 0), best.get('tail_factor'))])
        add('scale_unit_timings', ('request_id', 'scale_unit', 'modeled_latency_s', 'basis'), [
            ('native.full_kernel', scale, best[key], 'TileSight native result; launch excluded')
            for scale, key in [('work_unit', 'per_work_unit_s'), ('resident_group', 'resident_group_s'),
                               ('tail_wave', 'tail_wave_s'), ('kernel_body', 'kernel_body_s')]
            if best.get(key) is not None])
    periodic_rows = []
    for loop in payload.get('tilesight_periodic', {}).get('loops', []):
        bounds = dict(loop.get('lower_bounds_s', []))
        ii = loop.get('best_ii_s')
        # A bound need not be tight. Missing bounds must not become zeros.
        if ii is not None and all(k in bounds for k in ('resource', 'recurrence', 'credit')):
            periodic_rows.append((loop['annotation_id'], loop['resolved_region_id'], ii,
                loop.get('best_ii_s'), loop.get('worst_ii_s'), bounds['resource'],
                bounds['recurrence'], bounds['credit'], '', loop.get('search_complete'), loop.get('orderings_explored')))
        starts = dict(loop.get('best_phase_starts_s', []))
        if ii is not None and ii > 0:
            for phase in loop.get('phases', []):
                pid = phase['phase_id']
                if pid in starts and phase.get('latency_s') is not None:
                    timeline.append(TimelineEntry(loop['annotation_id'], loop['resolved_region_id'],
                        pid, starts[pid], phase['latency_s'], ii,
                        tuple(TimelineResourceLane(r['resource'], r.get('offset_s', 0), r['service_time_s'])
                              for r in phase.get('resources', []))))
    add('periodic_regions', ('request_id', 'region_id', 'selected_ii_s', 'best_ii_s', 'worst_ii_s',
        'resource_ii_s', 'recurrence_ii_s', 'credit_ii_s', 'limiting_bound', 'search_complete', 'orderings_explored'), periodic_rows)
    phases = native.get('phase_timings', [])
    add('phase_timings', ('phase_id', 'occurrence_id', 'role', 'latency_s', 'resources', 'operation_status', 'memory_status'), [
        (p['source_phase_id'], p['occurrence_id'], p['role'], p['latency_s'], p['resources'], p['operation_status'], p['memory_status']) for p in phases])
    positive = sorted((p for p in phases if p['latency_s'] > 0), key=lambda p: (-p['latency_s'], p['occurrence_id']))
    add('hotspots', ('request_id', 'rank', 'phase_id', 'modeled_latency_s', 'work_kinds', 'resource_kinds'), [
        ('native.full_kernel', i, p['source_phase_id'], p['latency_s'],
         ' / '.join(r[0] for r in p['resources']) or p['role'], [r[0] for r in p['resources']])
        for i, p in enumerate(positive, 1)])
    add('diagnoses', ('request_id', 'kind', 'status', 'scope_kind', 'scope_id', 'summary'), [
        ('native.full_kernel', kind, 'not_evaluated', 'kernel', kernel,
         '当前源代码分析结果尚未提供此项诊断；不能将模型计算成功视为没有问题。')
        for kind in ('pipeline_bottleneck', 'transfer_anomaly', 'cache_utilization', 'compute_io_overlap', 'load_imbalance', 'model_deviation')])
    assumptions = list(native.get('assumptions', [])) + list((best or {}).get('assumptions', []))
    values = payload.get('value_analysis') or {}
    assumptions.extend(values.get('assumptions', []))
    if values:
        add('workload_values', ('fact_id', 'field', 'region_id', 'expression_id', 'original_value',
                               'selected_value', 'selection_policy', 'lower', 'upper', 'evidence_ids', 'input_ids'),
            [(r.get('fact_id'), r.get('field'), r.get('region_id'), r.get('expression_id'), r.get('original_value'),
              r.get('selected_value'), r.get('selection_policy'), r.get('lower'), r.get('upper'),
              json.dumps(r.get('evidence_ids', [])), json.dumps(r.get('input_ids', []))) for r in values.get('resolutions', [])])
    assumptions.extend(['阶段时间是模型值，不是运行时阶段实测；零值不代表实际执行没有成本。',
        '时间范围来自资源顺序搜索，不是误差置信区间；默认采用最短周期，不根据实测择优。',
        '本报告不重新执行缓存分析；源报告未序列化的命中率不能从资源耗时反推。',
        '源报告未提供完整的操作到阶段对应明细；不把 phase ID 冒充原始 Tile 操作。'])
    add('assumptions', ('index', 'description'), list(enumerate(assumptions, 1)))
    add('evidence', ('source_field', 'value'), sorted(payload.items()))
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    return ReportViewModel(SCHEMA, payload['status'], hashlib.sha256(canonical.encode()).hexdigest(),
        _presentation_tables(tables, overview), tuple(timeline))
