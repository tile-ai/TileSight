"""Publish an HTML diagnosis overview and Perfetto execution views."""
from pathlib import Path
import tempfile
import shutil

from .analysis import build_analysis
from .io import atomic_write_json, atomic_write_bytes
from .perfetto import build_perfetto_trace
from .renderers import _exclusive_target_lock, _publish_directory, render_report_tables
from .summary import render_source_summary
from tilesight_for_tilelang.contracts.results.source import validate_source_report_payload


def render_report_bundle(payload, directory, *, thresholds=None, iterations=4, overwrite=False):
    """One diagnosis document, CSV, lightweight HTML and one trace per scope.

    Unknown finite phase placement is preserved as a metadata-only trace.
    A joint input uses the new native/periodic result, never the baseline schedule.
    """
    if payload.get('schema_version') == 'tilesight-joint-result/v1':
        from .joint import joint_source_payload
        payload = joint_source_payload(payload)
    payload = validate_source_report_payload(payload)
    analysis = build_analysis(payload, thresholds=thresholds)
    periodic = payload.get('tilesight_periodic', {})
    choices = [dict(loop_id=loop['annotation_id']) for loop in periodic.get('loops', [])]
    pipeline = periodic.get('source_pipeline')
    if pipeline:
        schedule_id = (pipeline.get('report_schedule') or {}).get('schedule_id')
        if schedule_id:
            choices.append(dict(schedule_id=schedule_id))
        elif not choices:
            choices.append({})
    if not choices:
        choices = [{}]
    destination = Path(directory).expanduser().resolve()
    with _exclusive_target_lock(destination, boundary='report.bundle'):
        staging = Path(tempfile.mkdtemp(prefix=f'.{destination.name}.staging-', dir=destination.parent))
        try:
            traces = []
            for number, selector in enumerate(choices):
                trace = build_perfetto_trace(payload, scenario=analysis['scenario'], iterations=iterations,
                                            thresholds=thresholds, **selector)
                name = f'{analysis["mode"]}-{analysis["scenario"]}-{number:02d}.trace.json'
                atomic_write_json(staging / name, trace)
                metadata = trace['tilesight']
                traces.append(dict(file=name, label=f'{analysis["mode"]} / {next(iter(selector.values()), "finite/no periodic placement")}',
                                   coverage=metadata['coverage'], phase_slices=metadata['phase_slices'],
                                   coverage_reason=metadata['coverage_reason'], selector=selector))
            atomic_write_json(staging / 'model.json', payload)
            atomic_write_json(staging / 'analysis.json', analysis)
            atomic_write_json(staging / 'index.json', {'schema_version': 'perfetto-report-bundle/v1',
                'mode': analysis['mode'], 'primary': 'report.html', 'execution_view': 'perfetto', 'traces': traces, 'analysis': 'analysis.json',
                'summary': 'report.html', 'tables': 'tables', 'model': 'model.json'})
            render_report_tables(payload, staging / 'tables', thresholds=thresholds)
            atomic_write_bytes(staging / 'report.html', render_source_summary(payload, analysis=analysis, traces=traces).encode('utf-8'))
            _publish_directory(staging, destination, overwrite=overwrite)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    return destination
