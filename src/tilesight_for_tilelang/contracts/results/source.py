"""Authoritative source-profile wire version and structural result checks."""
from __future__ import annotations
import json
import math
from typing import Any, Literal, TypedDict

SOURCE_PROFILE_SCHEMA_VERSION = "tilesight-tilelang-source-profile/v1"
SourceProfileStatus = Literal["complete", "semantic_incomplete", "projection_unsupported"]


class SemanticSummaryPayload(TypedDict):
    operations: int
    accesses: int
    loops: int
    phases: int
    dependencies: int
    carries: int
    pipeline_buffers: int
    periodic_regions: int


class SourceResultsPayload(TypedDict):
    periodic_ii: list[dict[str, Any]]
    kernel_body_latency: dict[str, Any]


class SourceProfilePayload(TypedDict):
    """Full Python model payload; nested evidence uses its existing version."""
    schema_version: str
    status: SourceProfileStatus
    entry: dict[str, Any]
    semantic_summary: SemanticSummaryPayload
    source_dag: dict[str, Any]
    report_facts: dict[str, Any]
    work_observability: dict[str, Any]
    value_analysis: dict[str, Any] | None
    original_source_dag: dict[str, Any] | None
    source_normalization: dict[str, Any] | None
    semantic_values: dict[str, Any]
    source_binding_context: dict[str, Any] | None
    compiled_execution: dict[str, Any] | None
    execution_region_plan: dict[str, Any] | None
    tilesight_periodic: dict[str, Any]
    tilesight_native_latency: dict[str, Any]
    tilesight_composite: dict[str, Any]
    results: SourceResultsPayload


class SourceProfileDocument(SourceProfilePayload, total=False):
    """CLI may add a digest without changing the underlying model payload."""
    digest: str
    report_context: dict[str, Any]
    analysis_path: dict[str, Any]


class SourceFailurePayload(TypedDict):
    schema_version: str
    status: Literal["failed"]
    error: dict[str, Any]

SCHEMA = SOURCE_PROFILE_SCHEMA_VERSION

def validate_source_report_payload(value: dict[str, Any]) -> dict[str, Any]:
    """Check the envelope and displayed timings, without rerunning analysis."""
    payload = json.loads(json.dumps(value, allow_nan=False))
    if payload.get('schema_version') != SCHEMA:
        raise ValueError('unsupported source report schema')
    if payload.get('status') not in {'complete', 'semantic_incomplete', 'projection_unsupported', 'failed'}:
        raise ValueError('invalid source report status')
    if 'analysis_path' in payload:
        from ..analysis_path import AnalysisPathSelection
        selection = AnalysisPathSelection.from_payload(payload['analysis_path'])
        # Joint timing is a recost of this exact baseline, not a second attempt.
        # Baseline path selection remains provenance; it is not joint latency.
        if payload.get('report_context', {}).get('mode') != 'joint':
            seconds = payload.get('results', {}).get('kernel_body_latency', {}).get('seconds')
            if selection.selected_path is not None and seconds != selection.attempts[-1].kernel_body_s:
                raise ValueError('report latency differs from selected path result')
            if selection.selected_path is None and payload.get('status') == 'complete':
                raise ValueError('complete report requires a selected analysis path')
    if payload['status'] == 'failed':
        if not isinstance(payload.get('error'), dict):
            raise ValueError('failed source report requires error evidence')
        return payload
    for key in ('entry', 'semantic_summary', 'tilesight_native_latency', 'tilesight_periodic', 'results'):
        if not isinstance(payload.get(key), dict):
            raise ValueError(f'source report requires {key}')
    native = payload['tilesight_native_latency']
    from ..source.transfer_modeling import TransferModelingPlan
    recorded = payload.get('report_facts', {}).get('transfer_modeling')
    consumed = [p['transfer_modeling'] for p in (native, payload['tilesight_periodic']) if 'transfer_modeling' in p]
    if recorded is not None or consumed:
        if recorded is None or not consumed:
            raise ValueError('source report transfer modeling consumption missing')
        choice = TransferModelingPlan.from_payload(recorded)
        if any(TransferModelingPlan.from_payload(p) != choice for p in consumed):
            raise ValueError('source report transfer modeling consumption mismatch')
        # Inspect only the existing cost/synchronization evidence, never rerun
        # selection or infer a missing certificate from a displayed assumption.
        from ..source.synchronization import SourceSynchronizationPlan
        pending = [payload['tilesight_periodic'].get('source_pipeline', {}), native.get('source_pipeline', {})]
        while pending:
            node = pending.pop()
            if isinstance(node, list):
                pending.extend(node)
            elif isinstance(node, dict):
                if node.get('schema_version') == 'source-pipeline-official-cost/v1':
                    sync = SourceSynchronizationPlan.from_payload(node['synchronization'])
                    if sync.transfer_modeling != choice:
                        raise ValueError('source report cost synchronization choice mismatch')
                    selected = {s.operation_id:s for s in choice.active}
                    expected = {(a.source_fact_id,a.phase_id) for a in sync.actions if a.source_fact_id in selected}
                    records = node.get('transfer_cost_consumption', [])
                    if {(r['operation_id'],r['phase_id']) for r in records} != expected or len(records) != len(expected):
                        raise ValueError('source report transfer cost consumption missing')
                    for r in records:
                        s = selected[r['operation_id']]
                        if (r['selection_digest'] != choice.digest() or r['transport'] != s.transport
                                or r['completion_protocol'] != s.completion_protocol):
                            raise ValueError('source report transfer cost consumption mismatch')
                pending.extend(v for k,v in node.items() if k in {'costs','classes','class_schedules','schedule'})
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
