"""Existing local diagnostics are visible without introducing execution policy."""
import copy
import csv
import json
import pytest
from types import SimpleNamespace

from tilesight_for_tilelang.api import Profile
from tilesight_for_tilelang.progress import AnalysisProgress, fact
from tilesight_for_tilelang.report import write_bundle, render_html, _trace_issues
from tilesight_for_tilelang.semantics.contracts import InterpretationGap, SourceRef


def profile_with_gaps():
    progress = AnalysisProgress(stage='complete')
    progress.interpretations['source'] = {'nodes': [
        {'source': 'stmt:copy<unknown>', 'occurrence': [[i, 'then']],
         'gaps': ['unresolved <address>'], 'domain': {'gaps': []}}
        for i in range(2)], 'traversal_complete': True}
    progress.interpretations['queues'] = {'gaps': [fact(InterpretationGap(
        'queue:1', 'sync', 'completion', 'wait not associated',
        (SourceRef(('wait',)),), affected_outputs=('latency', 'timeline')))]}
    progress.interpretations['ordinary'] = {'cells': [
        {'summary': {'gaps': ['nested region relationship']}}]}
    return Profile('partial', {'file': 'sample.py', 'function': 'build', 'target_arch': 'sm_90a'},
                   progress=progress)


def test_local_issues_are_visible_in_all_formats_without_interruption(tmp_path):
    profile = profile_with_gaps()
    before = copy.deepcopy(profile.progress.interpretations)
    paths = write_bundle(profile, tmp_path)
    payload = json.loads(paths['json'].read_text(encoding='utf-8'))
    issues = payload['analysis_progress']['issues']
    assert len(issues) == 4
    assert issues[0]['occurrence'] != issues[1]['occurrence']
    assert issues[0]['evidence_path'] != issues[1]['evidence_path']
    assert issues[0]['message'] == issues[1]['message'] == 'unresolved <address>'
    assert issues[0]['affected_outputs'] is None
    assert issues[2]['sources'] == ['stmt:wait']
    assert issues[2]['affected_outputs'] == ['latency', 'timeline']
    assert issues[3]['source'] is None
    assert [g['stage'] for g in issues] == [
        'source_interpretation', 'source_interpretation', 'queue_interpretation', 'ordinary_interpretation']
    rendered = paths['html'].read_text(encoding='utf-8')
    assert 'Parsing and interpretation diagnostics' in rendered
    assert 'unresolved &lt;address&gt;' in rendered and 'stmt:copy&lt;unknown&gt;' in rendered
    assert 'unspecified' in rendered
    with paths['table:analysis_gaps'].open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert [r['message'] for r in rows] == [g['message'] for g in issues]
    assert [r['evidence_path'] for r in rows] == [g['evidence_path'] for g in issues]
    assert rows[0]['affected_outputs'] == 'unspecified'
    trace = json.loads(paths['perfetto'].read_text(encoding='utf-8'))
    assert trace['adapter_analysis_issues'] == issues
    assert trace['diagnostic_only'] is True
    assert all(e['ph'] in ('M', 'i') and 'dur' not in e for e in trace['traceEvents'])
    assert profile.progress.interruption is None
    assert profile.progress.interpretations == before
    assert profile.status == 'partial' and 'estimate' not in payload


@pytest.mark.parametrize('coverage_state', [False, None])
def test_existing_schedule_and_status_unchanged_with_local_issues(tmp_path, coverage_state):
    profile = profile_with_gaps()
    profile.status = 'complete'
    original = [{'ph': 'X', 'pid': -1, 'tid': 5, 'ts': 10, 'dur': 12, 'name': 'load'},
                {'ph': 'X', 'pid': 1, 'tid': 7, 'ts': 15, 'dur': 20, 'name': 'mma'}]
    # Exercise the bundle's actual scheduled-result branch without a GPU/backend.
    payload = profile.payload()
    payload['source_coverage'] = {'source_semantics_complete': coverage_state,
        'prediction_basis': 'represented_program', 'limitations': ['unmapped effect']}
    wrapped = SimpleNamespace(payload=lambda: payload, result=object(), emitted=None,
        tilesight=SimpleNamespace(sight=SimpleNamespace(perfetto=SimpleNamespace(
            perfetto_trace=lambda _: {'traceEvents': copy.deepcopy(original)}))))
    paths = write_bundle(wrapped, tmp_path)
    trace = json.loads(paths['perfetto'].read_text(encoding='utf-8'))
    assert trace['traceEvents'][:len(original)] == original
    markers = trace['traceEvents'][len(original):]
    assert all(e['pid'] not in (-1, 1) for e in markers)
    assert all(e['ph'] != 'X' and 'dur' not in e for e in markers)
    assert trace.get('diagnostic_only') is not True
    assert trace['adapter_analysis_issues'] == payload['analysis_progress']['issues']
    assert trace['adapter_prediction_qualifications'][0]['code'] == 'Qualified prediction'
    assert trace['adapter_source_coverage'] == payload['source_coverage']
    message = trace['adapter_prediction_qualifications'][0]['message']
    assert ('not fully covered' if coverage_state is False else 'not been assessed') in message
    assert json.loads(paths['json'].read_text())['status'] == 'complete'
    assert profile.progress.interruption is None


def test_no_issues_adds_no_warning_or_trace(tmp_path):
    profile = Profile('partial', {'file': 'x.py', 'function': 'f', 'target_arch': 'sm_90a'})
    paths = write_bundle(profile, tmp_path)
    assert 'perfetto' not in paths and 'table:analysis_gaps' not in paths
    assert 'Parsing and interpretation diagnostics' not in paths['html'].read_text()
    trace = {'traceEvents': [{'ph': 'X', 'pid': 1, 'name': 'mma'}]}
    before = copy.deepcopy(trace)
    _trace_issues(trace, [])
    assert trace == before


@pytest.mark.parametrize('state', [False, None, True])
def test_html_prediction_qualification_does_not_use_historical_status(state):
    profile = profile_with_gaps()
    profile.progress.interrupt({'code': 'OLD', 'message': 'historical diagnostic'})
    payload = profile.payload()
    payload['estimate'] = {'resident_ctas_per_sm': 1, 'kernel_body_s': 1e-6,
                           'waves_single_cta': 1, 'composition': 'single_cta'}
    payload['source_coverage'] = {'source_semantics_complete': state, 'limitations': []}
    rendered = render_html(payload)
    assert 'Estimated kernel time' in rendered
    assert 'No complete latency or execution timeline is available' not in rendered
    assert ('Qualified prediction' in rendered) == (state is not True)
    if state is None:
        assert 'has not been assessed' in rendered


def test_interruption_keeps_its_stage_and_unvisited_syntax():
    progress = AnalysisProgress(stage='source_collection')
    progress.structure = [{'source': 'stmt:later', 'kind': 'evaluate', 'attributes': {}, 'children': []}]
    progress.interrupt({'code': 'UNKNOWN', 'message': 'not registered'}, SourceRef(('call',)))
    progress.enter('reporting')
    payload = progress.payload()
    assert payload['issues'][0]['stage'] == 'source_collection'
    assert payload['issues'][0]['source'] == 'stmt:call'
    assert payload['issues'][0]['affected_outputs'] is None
    assert payload['source_structure'][0]['collection_state'] == 'unvisited'


def test_target_only_gaps_reach_all_reports(tmp_path):
    profile = Profile('partial', {'file': 'x.py', 'function': 'f', 'target_arch': 'sm_90a'})
    profile.progress.target_snapshot(attribution={
        'protocol': {'gaps': ['unmapped completion'], 'partition_gaps': ['role partition']},
        'operand_bindings': {'gaps': ['unmapped operand']},
        'ordinary_data': {'gaps': ['unmapped endpoint']}})
    paths = write_bundle(profile, tmp_path)
    payload = json.loads(paths['json'].read_text())
    issues = payload['analysis_progress']['issues']
    assert len(issues) == 4
    assert [row['stage'] for row in issues] == ['protocol_supplementation'] * 2 + ['ordinary_projection'] * 2
    assert all(row['evidence_path'].startswith('target/attribution/') for row in issues)
    assert all(row['source'] is None for row in issues)
    assert 'unmapped endpoint' in paths['html'].read_text()
    assert 'unmapped operand' in paths['table:analysis_gaps'].read_text()
    assert json.loads(paths['perfetto'].read_text())['adapter_analysis_issues'] == issues
