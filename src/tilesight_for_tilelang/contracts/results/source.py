"""Authoritative source-profile wire version and structural result checks."""
from __future__ import annotations
import json
import math
from typing import Any

SOURCE_PROFILE_SCHEMA_VERSION = "tilesight-tilelang-source-profile/v1"

SCHEMA = SOURCE_PROFILE_SCHEMA_VERSION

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
