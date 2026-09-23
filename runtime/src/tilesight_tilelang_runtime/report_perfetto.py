"""NCU report markers and optional joint model traces. No synthetic GPU timeline."""
from .contracts import digest


def build_runtime_trace(report):
    """Kernel totals and questions are zero-time display markers, not events."""
    if report.get('schema_version') != 'tilesight-runtime-report/v2':
        raise ValueError('expected a runtime report v2')
    events = [
        {'ph': 'M', 'pid': 1, 'tid': 1, 'name': 'process_name', 'args': {'name': 'NCU observations (no Phase timeline)'}},
        {'ph': 'M', 'pid': 1, 'tid': 1, 'name': 'thread_name', 'args': {'name': 'Kernel metrics'}},
    ]
    def marker(track, category, name, value):
        events.append({'ph': 'i', 's': 't', 'pid': 1, 'tid': track, 'ts': 0,
                       'cat': category, 'name': name,
                       'args': {**value, 'display_anchor_only': True, 'not_execution_timestamp': True}})
    for key, metric in sorted(report['observation']['metrics'].items()):
        marker(1, 'runtime.metric', key, metric)
    for track, question in enumerate(report['questions'], start=2):
        events.append({'ph': 'M', 'pid': 1, 'tid': track, 'name': 'thread_name',
                       'args': {'name': 'NCU / Diagnostics / ' + question['question'] + ' (not execution events)'}})
        marker(track, 'runtime.diagnosis', question['question'], question)
    marker(1, 'runtime.report', 'Scope, comparison and provenance', {
        'mode': report['mode'], 'capture_status': report['status'], 'comparison': report['comparison'],
        'cache_rates': report['cache_rates'], 'diagnostic_configuration': report['diagnostic_configuration'],
        'observation_digest': digest(report['observation']), 'source_index_scope': report['source_index_scope'],
        'capture': report['observation']['request'], 'provenance': report['observation']['provenance'],
        'timeline_status': 'not_observed', 'note': 'No measured Phase time, no duration-based scaling of model phases'})
    return {'traceEvents': events, 'displayTimeUnit': 'ns', 'tilesight': {
        'schema_version': 'runtime-perfetto-report/v1', 'mode': 'runtime', 'coverage': 'metrics_and_diagnoses_only'}}


def attach_runtime_evidence(trace, report):
    """Append observation-only tracks to a freshly exported JOINT model trace."""
    metadata = trace['tilesight']
    if metadata.get('report_context', {}).get('mode') != 'joint':
        raise ValueError('runtime evidence requires a joint model trace')
    offset = max(e.get('tid', 0) for e in trace['traceEvents']) + 1
    for event in build_runtime_trace(report)['traceEvents']:
        if event.get('name') == 'process_name':
            continue
        trace['traceEvents'].append(dict(event, tid=event['tid'] + offset))
    metadata['observation_digest'] = digest(report['observation'])
    metadata['comparison'] = report['comparison']
    return trace
