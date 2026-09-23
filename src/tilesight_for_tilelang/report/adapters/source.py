"""Data-only source-profile tables with shared diagnostic policy.

No cost calculation, device query, physical inference or legacy profiling.
Missing traffic and scheduling evidence stay explicit; raw evidence is retained.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from tilesight_for_tilelang.contracts.results.source import SCHEMA, validate_source_report_payload




def build_source_report_view(payload: dict[str, Any], *, thresholds=None):
    """Map existing evidence into shared tables; do not invent diagnoses."""
    from ..view import ReportTable, ReportViewModel, TimelineEntry, TimelineResourceLane, _presentation_tables

    tables, timeline = [], []

    def add(name, columns, rows):
        tables.append(ReportTable(name, tuple(columns), tuple(tuple(r) for r in rows)))

    entry = payload.get('entry', {})
    from ..analysis import build_analysis, schedules
    analysis = build_analysis(payload, thresholds=thresholds)
    execution = analysis['execution']
    residency = execution['residency']
    grid = execution['grid']
    native = payload.get('tilesight_native_latency', {})
    kernel = entry.get('kernel_id') or entry.get('prim_func_name') or 'TileLang kernel'
    add('summary', ('field', 'value'), [
        ('schema_version', SCHEMA), ('overall_status', payload['status']),
        ('analysis_mode', payload.get('report_context', {}).get('mode', 'model')),
        ('prim_func', kernel), ('device_name', 'H200 (model target, not queried from this machine)'),
        ('tilesight_revision', native.get('upstream_revision')), ('source_report', True), ('entry', entry)])
    selection = payload.get('analysis_path')
    if selection is not None:
        add('analysis_path', ('field', 'value'), [('scope', 'baseline_model_path_selection')] + [
            (key, value) for key, value in selection.items() if key != 'attempts'])
        columns = ('path', 'status', 'stage', 'reason_code', 'reason', 'wall_seconds', 'kernel_body_s')
        add('analysis_attempts', columns, [
            tuple(attempt.get(key) for key in columns) for attempt in selection.get('attempts', [])])
    if payload.get('report_context'):
        add('report_context', ('field', 'value'), sorted(payload['report_context'].items()))
    overview = [('kernel', 'kernel_id', kernel, None, None, 'source entry')]
    best = native.get(payload.get('results', {}).get('kernel_body_latency', {}).get('selected_order', 'periodic_best_order'))
    if best:
        add('native_grid', ('request_id', 'total_s', 'kernel_body_s', 'sm_count',
            'active_physical_ctas', 'effective_resident_ctas_per_sm', 'waves',
            'tail_work_units', 'tail_factor'), [(
            'native.full_kernel', best['kernel_body_s'], best['kernel_body_s'],
            execution['sm_count'],
            grid.get('active_physical_ctas'), residency.get('modeled_ctas_per_sm'),
            best.get('waves'), best.get('tail_work_units', 0), best.get('tail_factor'))])
        add('scale_unit_timings', ('request_id', 'scale_unit', 'modeled_latency_s', 'basis'), [
            ('native.full_kernel', scale, best[key], 'TileSight native result; launch excluded')
            for scale, key in [('work_unit', 'per_work_unit_s'), ('resident_group', 'resident_group_s'),
                               ('tail_wave', 'tail_wave_s'), ('kernel_body', 'kernel_body_s')]
            if best.get(key) is not None])
    periodic_rows = []
    for loop in payload.get('tilesight_periodic', {}).get('loops', []):
        bounds = dict(loop.get('lower_bounds_s', []))
        ii = loop.get(analysis['scenario'] + '_ii_s')
        # A bound need not be tight. Missing bounds must not become zeros.
        if ii is not None and all(k in bounds for k in ('resource', 'recurrence', 'credit')):
            periodic_rows.append((loop['annotation_id'], loop['resolved_region_id'], ii,
                loop.get('best_ii_s'), loop.get('worst_ii_s'), bounds['resource'],
                bounds['recurrence'], bounds['credit'], '', loop.get('search_complete'), loop.get('orderings_explored')))
        starts = dict(loop.get(analysis['scenario'] + '_phase_starts_s', []))
        if ii is not None and ii > 0:
            for phase in loop.get('phases', []):
                pid = phase['phase_id']
                if pid in starts and phase.get('latency_s') is not None:
                    timeline.append(TimelineEntry(loop['annotation_id'], loop['resolved_region_id'],
                        pid, starts[pid], phase['latency_s'], ii,
                        tuple(TimelineResourceLane(r['resource'], r.get('offset_s', 0), r['service_time_s'])
                              for r in phase.get('resources', []))))
    for schedule in schedules(payload, analysis['scenario']):
        if schedule['region_id'] == 'source_pipeline' and schedule['ii_s'] is not None:
            periodic_rows.append((schedule['id'], schedule['region_id'], schedule['logical_ii_s'],
                payload['tilesight_periodic']['source_pipeline'].get('best_logical_ii_s'), (schedule['worst_ii_s'] / schedule['width'] if schedule['width'] else None),
                None, None, None, '', schedule['search_complete'], None))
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
        ('native.full_kernel', f['kind'], f['status'], f['scope'], f['scope'], f['summary']) for f in analysis['findings']])
    add('diagnosis_details', ('id', 'kind', 'rule_id', 'rule_version', 'status', 'scope', 'summary', 'metrics', 'source', 'phase_ids', 'missing'),
        [tuple(f.get(c) for c in ('id', 'kind', 'rule_id', 'rule_version', 'status', 'scope', 'summary', 'metrics', 'source', 'phase_ids', 'missing')) for f in analysis['findings']])
    add('diagnosis_policy', ('version', 'thresholds', 'basis'),
        [(analysis['policy']['version'], analysis['policy']['thresholds'], analysis['policy']['basis'])])
    facts = payload.get('report_facts', {})
    transfers = facts.get('transfer_modeling', {})
    for name, records in [('tile_operations', facts.get('operations', [])),
                          ('operation_accesses', facts.get('accesses', [])),
                          ('operation_buffers', facts.get('buffers', [])),
                          ('phase_definitions', facts.get('phases', [])),
                          ('phase_dependencies', facts.get('dependencies', [])),
                          ('transfer_modeling', transfers.get('selections', []))]:
        if records:
            columns = sorted({k for record in records for k in record})
            add(name, columns, [tuple(record.get(c) for c in columns) for record in records])
    memory = analysis['memory']
    add('memory_summary', ('scope', 'metric', 'value'),
        [('cache_problem', k, v) for k, v in memory.get('cache_traffic', {}).items()] +
        [('cache_problem', k, v) for k, v in memory.get('cache_aggregate', {}).items()])
    accesses = [a for p in memory.get('phases', []) for a in p.get('cache_accesses', [])]
    if accesses:
        columns = sorted({k for a in accesses for k in a})
        add('phase_cache_accesses', columns, [tuple(a.get(c) for c in columns) for a in accesses])
    add('execution_environment', ('field', 'value'), sorted(residency.items()))
    assumptions = list(native.get('assumptions', [])) + list((best or {}).get('assumptions', []))
    values = payload.get('value_analysis') or {}
    assumptions.extend(values.get('assumptions', []))
    assumptions.extend(transfers.get('assumptions', []))
    if values:
        add('workload_values', ('fact_id', 'field', 'region_id', 'expression_id', 'original_value',
                               'selected_value', 'selection_policy', 'lower', 'upper', 'evidence_ids', 'input_ids'),
            [(r.get('fact_id'), r.get('field'), r.get('region_id'), r.get('expression_id'), r.get('original_value'),
              r.get('selected_value'), r.get('selection_policy'), r.get('lower'), r.get('upper'),
              json.dumps(r.get('evidence_ids', [])), json.dumps(r.get('input_ids', []))) for r in values.get('resolutions', [])])
    assumptions.extend(['Phase durations are modeled, not measured; a zero value does not imply zero execution cost.',
        'Timing ranges come from resource-order search, not statistical confidence intervals. The shortest period is selected by default, not by agreement with measurements.',
        'This report does not rerun cache analysis. Hit rates absent from the source report cannot be inferred from resource service times.'])
    if not facts.get('operations'):
        assumptions.append('This input has no operation-to-phase mapping; phase IDs are not presented as original tile operations.')
    add('assumptions', ('index', 'description'), list(enumerate(assumptions, 1)))
    add('evidence', ('source_field', 'value'), sorted(payload.items()))
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    return ReportViewModel(SCHEMA, payload['status'], hashlib.sha256(canonical.encode()).hexdigest(),
        _presentation_tables(tables, overview), tuple(timeline))
