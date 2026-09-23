"""Shared display notices; do not infer program structure from kernel names."""


def pipeline_notice(payload, *, has_placement=None):
    periodic = payload.get('tilesight_periodic') or {}
    loops = periodic.get('loops') or []
    pipeline = periodic.get('source_pipeline')
    if payload.get('status') == 'failed':
        return {'status': 'analysis_failed', 'title': 'Analysis failed; no loop schedule is available',
                'description': 'This does not imply that the program has no loops; inspect the original error.'}
    if not loops and not pipeline:
        return {'status': 'no_periodic_scope', 'title': 'No analyzable loop pipeline',
                'description': 'This result has no periodic pipeline analysis scope; this does not imply that the source has no loops. Finite phase costs, kernel duration and diagnoses remain available. No timeline is drawn without exported phase start times.'}
    if has_placement is False:
        return {'status': 'placement_unavailable', 'title': 'Loop pipeline timeline unavailable: missing phase start times',
                'description': 'A loop analysis structure exists, but no schedule can be displayed. This does not imply that there is no loop pipeline; inspect the coverage and missing-evidence reasons.'}
    return {'status': 'available', 'title': 'Local loop pipeline',
            'description': 'Shows a local periodic model schedule, not a full-grid or measured timeline.'}
