"""One path record across HTML/Perfetto; joint failures never relabel baseline."""

import copy
import json

import pytest

from tests.test_perfetto_primary_report import source
from tilesight_for_tilelang.contracts.analysis_path import AnalysisPathAttempt, AnalysisPathSelection
from tilesight_for_tilelang.contracts.results.source import validate_source_report_payload
from tilesight_for_tilelang.report import build_perfetto_trace, render_report_bundle
from tilesight_for_tilelang.report.joint import joint_source_payload


def high_source():
    payload = source()
    latency = payload['results']['kernel_body_latency']['seconds']
    attempts = (AnalysisPathAttempt('middle-ir', 'unsupported', 'prepare', 'MIDDLE_MODULE_UNSUPPORTED', 'reason\nline2'),
                AnalysisPathAttempt('high-ir', 'complete', 'native', kernel_body_s=latency))
    payload['analysis_path'] = AnalysisPathSelection('auto', 'high-ir', attempts, 'a'*64, 'b'*64,
                                                    ('high-ir',), ('source-level estimate',)).payload()
    return payload


def test_path_in_html_and_perfetto_is_same_record(tmp_path):
    payload = high_source()
    dest = render_report_bundle(payload, tmp_path / 'report')
    html = (dest / 'report.html').read_text(encoding='utf-8')
    assert 'High-IR fallback estimate' in html
    assert 'MIDDLE_MODULE_UNSUPPORTED' in html
    trace = build_perfetto_trace(payload, iterations=1)
    assert trace['tilesight']['analysis_path'] == payload['analysis_path']
    assert json.loads((dest / 'model.json').read_text(encoding='utf-8'))['analysis_path'] == payload['analysis_path']


@pytest.mark.parametrize('status', ['not_eligible', 'failed'])
def test_joint_unavailable_exports_only_explicit_baseline(tmp_path, status):
    baseline = high_source()
    result = {'schema_version': 'tilesight-joint-result/v1', 'status': status, 'baseline': baseline,
              'reason_code': 'RUNTIME_ASSOCIATION_UNPROVED', 'reason': 'no matching compiled kernel'}
    original = copy.deepcopy(result)
    payload = joint_source_payload(result)
    assert payload['report_context']['mode'] == 'model'
    assert payload['report_context']['requested_mode'] == 'joint'
    assert payload['report_context']['joint_latency_available'] is False
    assert payload['tilesight_native_latency'] == baseline['tilesight_native_latency']
    dest = render_report_bundle(result, tmp_path / 'report')
    assert 'Joint result unavailable' in (dest / 'report.html').read_text(encoding='utf-8')
    trace = build_perfetto_trace(result)
    assert any(e.get('cat') == 'report.joint_status' for e in trace['traceEvents'])
    assert trace['tilesight']['report_context']['mode'] == 'model'
    assert result == original


def test_report_cannot_publish_other_path_latency():
    payload = high_source()
    payload['analysis_path']['attempts'][-1]['kernel_body_s'] *= 2
    with pytest.raises(ValueError, match='selected path'):
        validate_source_report_payload(payload)
