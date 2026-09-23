"""Report policies and exports must preserve actual model numbers and provenance."""
import copy
import csv
import json

import pytest

from tests.test_report_perfetto import schedule, slices
from tilesight_for_tilelang.report import build_analysis, build_perfetto_trace, render_report_bundle
from tilesight_for_tilelang.report.joint import joint_source_payload


def source():
    p = schedule()
    loop = p['tilesight_periodic']['loops'][0]
    loop['phases'][1].update(latency_s=1e-6, resources=[dict(resource='ddr', service_time_s=1e-6)])
    loop['best_phase_starts_s'] = [['p', 0], ['q', .5e-6]]
    loop['worst_phase_starts_s'] = [['p', 0], ['q', 1.5e-6]]
    p['report_facts'] = {'operations': [{'id': 'op', 'kind': 'matmul', 'phase_ids': ['p']}],
        'memory_cost': {'cache_status': 'approximate', 'cache_aggregate': {'l1_5_hit_rate': .1, 'l2_hit_rate_of_l1_5_misses': .8},
            'cache_traffic': {'payload_read_bytes': 100, 'payload_write_bytes': 0, 'transaction_amplification_bytes': 50}}}
    p['tilesight_native_latency']['source_pipeline'] = {
        'source_residency': {'modeled_ctas_per_sm': 2},
        'grid_summaries': [{'candidate': 'periodic_best', 'grid': {'work_units': 10, 'active_work_units': 8, 'waves': 2},
                           'provenance': [['primary_wave_context', {'physical_sm_count': 4}]]}]}
    return p


def by_kind(a, name):
    return [f for f in a['findings'] if f['kind'] == name]


def test_six_rules_have_explicit_scope_and_shared_evidence():
    p = source()
    original = copy.deepcopy(p)
    a = build_analysis(p)
    assert len({f['kind'] for f in a['findings']}) == 6
    assert by_kind(a, 'cache_utilization')[0]['status'] == 'detected'
    assert by_kind(a, 'cache_utilization')[1]['status'] == 'not_detected'
    assert by_kind(a, 'transfer_anomaly')[0]['metrics']['ratio'] == .5
    assert by_kind(a, 'load_imbalance')[0]['metrics']['slot_fill'] == .625
    assert by_kind(a, 'model_deviation')[0]['status'] == 'not_applicable'
    assert all('source' in f and 'missing' in f and 'rule_version' in f for f in a['findings'])
    trace = build_perfetto_trace(p, iterations=1)
    assert trace['tilesight']['analysis'] == a
    assert [e['args']['id'] for e in trace['traceEvents'] if e.get('cat') == 'report.diagnosis'] == [f['id'] for f in a['findings']]
    assert next(e for e in slices(trace) if e['args']['phase_id'] == 'p')['args']['semantic_operations'][0]['id'] == 'op'
    assert p == original


def test_overlap_uses_offsets_period_wrap_and_selected_scenario():
    p = source()
    a = build_analysis(p)
    assert by_kind(a, 'compute_io_overlap')[0]['metrics']['overlap_fraction'] == pytest.approx(1.)
    worst = build_analysis(p, scenario='worst')
    assert by_kind(worst, 'compute_io_overlap')[0]['metrics']['overlap_fraction'] == pytest.approx(0.)
    assert build_perfetto_trace(p, scenario='worst')['tilesight']['analysis'] == worst
    p['tilesight_periodic']['loops'][0]['best_phase_starts_s'] = []
    assert by_kind(build_analysis(p), 'compute_io_overlap')[0]['status'] == 'insufficient_evidence'


@pytest.mark.parametrize('overrides', [{'fake': .1}, {'low_cache_hit_rate': True}, {'low_cache_hit_rate': -1},
                                    {'low_cache_hit_rate': float('nan')}, {'resource_pressure': 2}])
def test_bad_thresholds_rejected(overrides):
    with pytest.raises(ValueError):
        build_analysis(source(), thresholds=overrides)


def test_bundle_uses_same_policy_in_all_formats(tmp_path):
    p = source()
    output = render_report_bundle(p, tmp_path / 'report', thresholds={'low_cache_hit_rate': .05})
    analysis = json.loads((output / 'analysis.json').read_text(encoding='utf-8'))
    index = json.loads((output / 'index.json').read_text(encoding='utf-8'))
    trace = json.loads((output / index['traces'][0]['file']).read_text(encoding='utf-8'))
    assert trace['tilesight']['analysis'] == analysis
    with (output / 'tables/diagnosis_details.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert [r['id'] for r in rows] == [f['id'] for f in analysis['findings']]
    assert all(r['status'] == f['status'] for r,f in zip(rows,analysis['findings']))
    assert json.loads((output / 'model.json').read_text(encoding='utf-8')) == p
    html = (output / 'report.html').read_text(encoding='utf-8')
    assert index['traces'][0]['file'] in html
    assert '&lt;script&gt;' in html
    assert '<svg' not in html and 'phase_starts_s' not in html
    with pytest.raises(Exception):
        render_report_bundle(p, output)


def joint(p):
    native = copy.deepcopy(p['tilesight_native_latency'])
    periodic = copy.deepcopy(p['tilesight_periodic'])
    periodic['loops'][0]['best_phase_starts_s'][0][1] = 9e-6
    return {'schema_version': 'tilesight-joint-result/v1', 'baseline': p,
            'joint': {'tilesight_native_latency': native, 'tilesight_periodic': periodic,
                      'memory_cost': p['report_facts']['memory_cost'],
                      'kernel_body_latency_s': native['periodic_best_order']['kernel_body_s']},
            'applied_memory': True, 'applied_execution': True, 'selection': []}


def test_joint_uses_new_starts_not_baseline_and_rejects_wrong_duration():
    j = joint(source())
    original = copy.deepcopy(j)
    trace = build_perfetto_trace(j, iterations=1)
    assert next(e for e in slices(trace) if e['args']['phase_id'] == 'p')['ts'] == 9
    assert trace['tilesight']['report_context']['mode'] == 'joint'
    assert joint_source_payload(j)['tilesight_composite'] == {}
    assert j == original
    j['joint']['kernel_body_latency_s'] = 123
    with pytest.raises(ValueError, match='disagrees'):
        build_perfetto_trace(j)


def test_joint_tables_preserve_mode_and_feedback_context(tmp_path):
    j = joint(source())
    output = render_report_bundle(joint_source_payload(j), tmp_path / 'joint')
    with (output / 'tables/report_context.csv').open(encoding='utf-8-sig') as stream:
        rows = {row['field']: row['value'] for row in csv.DictReader(stream)}
    assert rows['mode'] == 'joint'
    assert rows['applied_execution'].lower() == 'true'
    assert rows['applied_memory'].lower() == 'true'
    assert rows['timing_kind'] == 'model_prediction_after_observation_feedback'


def test_finite_evidence_has_no_invented_phase_timestamps():
    p = source()
    p['tilesight_periodic'] = {}
    trace = build_perfetto_trace(p)
    assert not slices(trace)
    assert trace['tilesight']['coverage'] == 'metadata_only'
    assert by_kind(trace['tilesight']['analysis'], 'pipeline_bottleneck')[0]['status'] == 'information'


def test_joint_html_distinguishes_baseline_path_eligibility_from_feedback():
    from tilesight_for_tilelang.report.summary import render_source_summary
    p = source()
    p['analysis_path'] = {'selected_path': 'high-ir', 'requested_path': 'high-ir',
                          'runtime_eligibility': 'not_eligible'}
    p['report_context'] = {'mode': 'joint', 'applied_execution': True, 'applied_memory': True}
    page = render_source_summary(p, analysis=build_analysis(p))
    assert 'Association eligibility at model preparation: not_eligible' in page
    assert 'Observations are associated with this joint analysis' in page
    assert 'execution environment yes; memory demand yes' in page
    p['report_context'] = {'mode': 'model', 'joint_latency_available': False}
    page = render_source_summary(p, analysis=build_analysis(p))
    assert 'Observations are associated with this joint analysis' not in page
    assert 'Joint result unavailable' in page


def test_serial_boundary_selects_its_grid_without_family_classification():
    p = source()
    p['tilesight_native_latency']['periodic_best_order']['boundary_policy'] = 'source_program_order_serial'
    p['tilesight_native_latency']['source_pipeline']['grid_summaries'][0]['candidate'] = 'source_program_order_serial'
    assert build_analysis(p)['execution']['sm_count'] == 4


def test_runtime_trace_contains_no_duration_events():
    from tilesight_tilelang_runtime.report_perfetto import build_runtime_trace, attach_runtime_evidence
    r = {'schema_version': 'tilesight-runtime-report/v2', 'mode': 'runtime', 'status': 'partial',
         'observation': {'metrics': {'duration_s': {'value': .001, 'status': 'available'}}, 'request': {}, 'provenance': {}},
         'questions': [{'question': 'cache', 'status': 'insufficient_evidence'}],
         'comparison': None, 'cache_rates': [], 'diagnostic_configuration': {}, 'source_index_scope': 'capture_process'}
    assert all(e['ph'] in ('M','i') for e in build_runtime_trace(r)['traceEvents'])
    t = build_perfetto_trace(joint(source()), iterations=1)
    before = copy.deepcopy(slices(t))
    attach_runtime_evidence(t, r)
    assert slices(t) == before
    with pytest.raises(ValueError):
        attach_runtime_evidence(build_perfetto_trace(source()), r)


def test_report_fact_json_boundary_normalizes_frozen_nested_attributes():
    from tilesight_for_tilelang.contracts.core import KernelEntry
    from tilesight_for_tilelang.model.api import _model_json_parameters
    entry = KernelEntry(file='example.py', function='build', factory_args={'layout': {'shape': [16, 32]}})
    result = _model_json_parameters({'operations': [{'attributes': entry.factory_args}]})
    assert json.loads(json.dumps(result)) == {'operations': [{'attributes': {'layout': {'shape': [16, 32]}}}]}
    assert entry.factory_args['layout']['shape'] == (16, 32)


def test_joint_cost_identity_check_is_schedule_scoped():
    j = joint(source())
    j['joint']['tilesight_native_latency']['operation_cost_digest'] = 'new'
    j['joint']['tilesight_periodic']['operation_cost_digest'] = 'old'
    with pytest.raises(ValueError, match='cost identity'):
        joint_source_payload(j)
    j['joint']['tilesight_periodic'] = {'loops': [], 'operation_cost_digest': 'not_applicable'}
    assert joint_source_payload(j)['tilesight_native_latency']['operation_cost_digest'] == 'new'


def test_html_category_overview_preserves_mixed_statuses_and_folded_details(tmp_path):
    from html.parser import HTMLParser
    from tilesight_for_tilelang.report.summary import render_source_summary

    class Categories(HTMLParser):
        def __init__(self):
            super().__init__()
            self.cards = []

        def handle_starttag(self, tag, attrs):
            values = dict(attrs)
            if tag == 'details' and 'data-kind' in values:
                self.cards.append(values)

    p = source()
    a = build_analysis(p)
    # A category containing unknown evidence must not look unconditionally green.
    cache = by_kind(a, 'cache_utilization')
    cache[0]['status'] = 'insufficient_evidence'
    cache[0]['summary'] = '<script>unsafe</script>'
    html = render_source_summary(p, analysis=a)
    parser = Categories()
    parser.feed(html)
    assert len(parser.cards) == 6
    card = next(c for c in parser.cards if c['data-kind'] == 'cache_utilization')
    assert card['class'] == 'category insufficient_evidence' and 'open' not in card
    assert 'Checked, not triggered 1' in html and 'Insufficient evidence 1' in html
    assert '<script>unsafe</script>' not in html and '&lt;script&gt;unsafe&lt;/script&gt;' in html
    assert 'Diagnosis metrics' in html and 'Evidence and related operations' in html and 'Assumptions and scope' in html
    assert all(('open' in c) == ('detected' == c['class'].split()[-1]) for c in parser.cards)
    output = render_report_bundle(p, tmp_path / 'overview')
    index = json.loads((output / 'index.json').read_text(encoding='utf-8'))
    assert index['primary'] == 'report.html' and index['execution_view'] == 'perfetto'


def test_diagnosis_tracks_do_not_stack_zero_time_markers():
    trace = build_perfetto_trace(source())
    findings = [e for e in trace['traceEvents'] if e.get('cat') == 'report.diagnosis']
    assert len({e['tid'] for e in findings}) == len(findings)
    assert all(e['ts'] == 0 and e['ph'] == 'i' and e['args']['not_execution_timestamp'] for e in findings)
    assert [e['args']['id'] for e in findings] == [f['id'] for f in trace['tilesight']['analysis']['findings']]


def test_runtime_html_json_and_trace_reuse_exact_questions(tmp_path):
    from tests.test_ncu_runtime import raw_csv, request
    from tilesight_tilelang_runtime.importer import import_csv
    from tilesight_tilelang_runtime.report import build_report, export_report
    csv_path = tmp_path / 'input.csv'
    csv_path.write_text(raw_csv([(0, 'gpu__time_duration.sum', 'nsecond', 1000)]), encoding='utf-8')
    report = build_report(import_csv(csv_path, request()))
    before = copy.deepcopy(report)
    html_path = export_report(report, tmp_path / 'runtime')
    a = json.loads((html_path.parent / 'analysis.json').read_text(encoding='utf-8'))
    trace = json.loads((html_path.parent / 'runtime.trace.json').read_text(encoding='utf-8'))
    markers = [e for e in trace['traceEvents'] if e.get('cat') == 'runtime.diagnosis']
    assert a['questions'] == report['questions']
    assert len(markers) == len({e['tid'] for e in markers}) == 6
    for q, event in zip(report['questions'], markers):
        assert all(event['args'][k] == v for k, v in q.items())
    html = html_path.read_text(encoding='utf-8')
    assert html.count('data-question=') == 6
    assert '1.000 µs' in html and 'Not compared' in html and '<svg' not in html
    assert report == before


def test_finite_report_explains_absence_without_hiding_costs(tmp_path):
    p = source()
    p['tilesight_periodic'] = {'loops': []}
    directory = render_report_bundle(p, tmp_path / 'finite')
    html = (directory / 'report.html').read_text(encoding='utf-8')
    trace = json.loads(next(directory.glob('*.trace.json')).read_text(encoding='utf-8'))
    assert 'No analyzable loop pipeline' in html and 'this does not imply that the source has no loops' in html
    assert 'Modeled kernel-body duration' in html
    assert trace['tilesight']['pipeline_notice']['status'] == 'no_periodic_scope'
    notice = next(e for e in trace['traceEvents'] if e.get('cat') == 'report.pipeline_status')
    assert notice['ph'] == 'i' and notice['args']['not_execution_timestamp']
    p['tilesight_periodic'] = source()['tilesight_periodic']
    p['tilesight_periodic']['loops'][0]['best_phase_starts_s'] = []
    trace = build_perfetto_trace(p)
    assert trace['tilesight']['pipeline_notice']['status'] == 'placement_unavailable'
    assert 'No analyzable loop pipeline' != trace['tilesight']['pipeline_notice']['title']


def test_auxiliary_endpoints_and_control_nodes_leave_main_pipeline():
    from tests.test_report_source_schedule import source_schedule
    trace = build_perfetto_trace(source_schedule())
    nodes = [e for e in trace['traceEvents'] if e.get('cat') == 'model.phase_completion']
    assert all(e['pid'] == (1 if e['args']['workload_owner'] else 2) for e in nodes)
    anchors = [e for e in trace['traceEvents'] if e.get('cat') == 'model.dependency_endpoint']
    assert anchors and all(e['pid'] == 2 and e['dur'] == 0 for e in anchors)
    assert all(e['pid'] == 2 for e in trace['traceEvents'] if e['ph'] in ('s', 'f'))
    auxiliary = next(e for e in trace['traceEvents'] if e['name'] == 'process_name' and e['pid'] == 2)
    assert 'Auxiliary information' in auxiliary['args']['name']
