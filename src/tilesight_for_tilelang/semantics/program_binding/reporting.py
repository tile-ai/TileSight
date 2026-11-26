"""Render the exact detached table consumed by the staged backend."""
import csv
import html
import json
from pathlib import Path


def write_staged_bundle(profile, directory):
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    payload = profile.payload()
    (target / 'report.json').write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')
    rows = []
    for op in profile.table.operations if profile.table else ():
        if hasattr(op, 'primitive'):
            primitive = op.primitive
            rows.append((op.instance_id, 'primitive', primitive.kind, op.actor,
                         'primitive_spec', json.dumps({k:v for k,v in vars(primitive).items()
                                                       if k != 'kind'}, default=str), '',
                         'closed', ''))
        else:
            for q in op.quantities or (None,):
                rows.append((op.instance_id, op.family, op.name, op.actor,
                             q.metric if q else '', q.value if q else '', q.unit if q else '',
                             op.disposition, '; '.join(op.issues)))
    fields = ('Instance', 'Family', 'Operation', 'Issuer', 'Quantity', 'Value', 'Unit', 'Disposition', 'Issues')
    with (target / 'operations.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream); writer.writerow(fields); writer.writerows(rows)
    estimate = payload['estimate']
    summary = f"Kernel latency: {estimate['kernel_body_s'] * 1e6:.6f} us; residency: {estimate['residency']} CTA/SM." if estimate else 'No complete latency result.'
    if estimate and payload.get('cluster_accounting'):
        summary = f"Kernel latency: {estimate['kernel_body_s'] * 1e6:.6f} us; fixed one cluster per cluster slot."
    if any(g['ii'] is not None and g['ii'].get('search_complete') is False
           for region in payload['scheduling'] for g in region['groups']):
        summary += ' Candidate schedule; search incomplete.'
    def dump(value):
        return '<pre>' + html.escape(json.dumps(value, indent=2)) + '</pre>'
    rendered = ''.join('<tr>' + ''.join('<td>' + html.escape(str(x)) + '</td>' for x in row) + '</tr>' for row in rows)
    page = '<!doctype html><meta charset="utf-8"><title>Staged model report</title>'
    page += '<style>body{font:14px system-ui;margin:32px}table{border-collapse:collapse;width:100%}td,th{padding:6px;border:1px solid #ddd;overflow-wrap:anywhere}pre{white-space:pre-wrap;overflow-wrap:anywhere}td:first-child{max-width:360px}</style>'
    page += '<h1>Staged model report</h1><p>' + html.escape(summary) + '</p>'
    page += '<p>Schedule backend: ' + html.escape(payload.get('schedule_backend', 'tilesight')) + '</p>'
    if payload.get('cluster_accounting'):
        page += '<h2>Cluster counting approximation</h2>' + dump(payload['cluster_accounting'])
        page += '<p>Temporal schedules describe a representative CTA. Work and traffic totals include all physical CTAs. '
        page += 'Remote access and synchronization add no extra cost; CTA occupancy counters do not override cluster residency.</p>'
    if payload.get('residency_decision'):
        page += '<h2>Baseline residency model</h2>' + dump(payload['residency_decision'])
        page += '<p>Declared allocations estimate simultaneous resource use; register bytes are a proxy, '
        page += 'not compiled register usage or measured occupancy. NCU overrides appear separately below.</p>'
    if payload.get('approximation'):
        page += '<h2>Coarse approximation (also applies to joint results)</h2>' + dump(payload['approximation'])
    if profile.binding and profile.binding.timelines:
        (target / 'event-timelines.json').write_text(json.dumps(profile.binding.timelines), encoding='utf-8')
        page += '<p><a href="event-timelines.json">Launch, execute, done and exclusive resource reservations</a>. '
        page += 'Finite FIFO model; no optimal-period or completed-search claim.</p>'
    if payload.get('model_route') == 'frontend':
        page += '<p>Route: S1-S7 / detached table / Program / joint Context.</p>'
        page += '<h2>Frontend analysis</h2>' + dump(payload.get('frontend', {}))
    else:
        page += '<p>Route: structure → selection → workload → P1 → P2 → P3 → detached table → Program/analyze.</p>'
    page += '<p>Table SHA-256: ' + html.escape(payload['table_digest'] or 'unavailable') + '</p>'
    page += '<h2>Runtime association identity</h2>' + dump(payload.get('identity', {}))
    if payload.get('observation'):
        record = payload['observation']
        page += '<h2>NCU measurement and joint analysis</h2>' + dump(record)
        page += ('<p>Measured duration is comparison-only. Cluster residency stays fixed at one.</p>'
                 if payload.get('cluster_accounting') else
                 '<p>Measured duration is comparison-only. Residency uses occupancy limits, not measured dynamic occupancy.</p>')
        with (target / 'joint-comparison.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=('quantity', 'unit', 'baseline', 'measured', 'joint'))
            writer.writeheader(); writer.writerows(record.get('comparison_rows', ()))
        (target / 'joint.json').write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')
    page += '<h2>Pass execution</h2>' + dump(payload['passes'])
    page += '<h2>Periodic scheduling bounds and search status</h2>' + dump(payload['scheduling'])
    if payload.get('pipeline_output'):
        output = payload['pipeline_output']
        (target / 'pipeline-output.json').write_text(json.dumps(output, indent=2, allow_nan=False), encoding='utf-8')
        page += '<h2>Unified P2 output</h2><p><a href="pipeline-output.json">Pipeline plans, source ownership and findings</a></p>'
        page += dump(output['summary'])
    if payload.get('ws_task_counts'):
        counts = payload['ws_task_counts']
        (target / 'ws-task-counts.json').write_text(json.dumps(counts, indent=2, allow_nan=False), encoding='utf-8')
        page += '<h2>WS intra-CTA task counts</h2><p><a href="ws-task-counts.json">Per-task operation counts and averages</a></p>'
        page += '<p>Outer-task variation within the existing representative CTA. CTA selection and barrier counts are unchanged.</p>'
        page += dump(dict(status=counts['status'], timing_binding=counts['timing_binding'],
                         scopes=[dict(scope_id=s['scope_id'], operations=len(s['operations']),
                                      nonuniform_operations=sum(o['nonuniform'] is True for o in s['operations']),
                                      operations_with_findings=sum(bool(o['issues']) for o in s['operations']))
                                 for s in counts['scopes']]))
    page += '<h2>Source workload binding</h2>' + dump(payload['workload'])
    if payload.get('ws_workload', {}).get('scopes'):
        ws_work = payload['ws_workload']
        (target / 'ws-workload.json').write_text(json.dumps(ws_work, indent=2, allow_nan=False), encoding='utf-8')
        page += '<h2>WS workload ledger</h2><p><a href="ws-workload.json">Per-operation totals and task averages</a></p>'
        page += dump([dict(scope_id=s['scope_id'], status=s['status'], rows=len(s['rows']),
                           sources=len(s['sources']), issues=s['issues']) for s in ws_work['scopes']])
    page += '<h2>Instance projection</h2>' + dump(payload['instance_projection'])
    if payload.get('tile_work_binding'):
        tile_work = payload['tile_work_binding']
        (target / 'tile-work-binding.json').write_text(
            json.dumps(tile_work, indent=2, allow_nan=False), encoding='utf-8')
        page += '<h2>Post-P3 tile-work binding</h2><p><a href="tile-work-binding.json">Closed primitive side table and requirements</a></p>'
        page += dump(dict(status=tile_work['execution_status'],
                          operations=len(tile_work['operations']),
                          requirements=tile_work['requirements'],
                          assumptions=tile_work['assumptions']))
    if payload.get('ws_projection'):
        (target / 'ws-projection.json').write_text(json.dumps(payload['ws_projection'], indent=2, allow_nan=False), encoding='utf-8')
        page += '<h2>WS execution projection</h2><p><a href="ws-projection.json">Event mapping, workload allocation and completion endpoints</a></p>'
        page += dump([dict(scope_id=p['scope_id'], status=p['status'],
            representation=p['representation'], timing_projection=p['timing_projection'],
            requirements=p['requirements'], summary=p['summary'],
            projection_assumptions=p.get('projection_assumptions', [])) for p in payload['ws_projection']])
    page += '<h2>Unresolved fields and backend failures</h2>' + dump({'requirements':payload['requirements'], 'failure':payload['failure']})
    page += '<h2>Modeling assumptions</h2>' + dump(payload['assumptions'])
    page += '<h2>Final per-invocation quantities</h2><table><tr>' + ''.join('<th>'+f+'</th>' for f in fields) + '</tr>' + rendered + '</table>'
    if profile.table:
        page += '<h2>Program structure</h2>' + dump(payload['program_table']['root'])
        page += '<h2>Inherited findings and sequence evidence</h2>' + dump(payload['program_table']['ledger'])
    (target / 'report.html').write_text(page, encoding='utf-8')
    if profile.binding and profile.binding.result:
        from tilesight.modeling.program import perfetto
        trace = perfetto.perfetto_trace(profile.binding.result)
        trace['adapter_program_table_digest'] = profile.table.digest
        trace['adapter_operation_ids'] = dict(profile.binding.operation_ids)
        trace['adapter_model_assumptions'] = payload['assumptions']
        trace['adapter_model_route'] = payload['model_route']
        trace['adapter_approximation'] = payload.get('approximation')
        trace['adapter_projection_assumptions'] = [dict(scope_id=p['scope_id'],
            assumptions=p.get('projection_assumptions', [])) for p in payload['ws_projection']]
        (target / 'trace.perfetto.json').write_text(json.dumps(trace), encoding='utf-8')
    return payload
