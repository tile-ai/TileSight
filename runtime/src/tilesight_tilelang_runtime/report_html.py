"""Standalone observation report UI; no model imports or diagnostic rules."""
from html import escape
import json

from .associate import metric


def render_runtime_overview(report, trace_links):
    def esc(value):
        return escape(str(value), quote=True)

    def detail(title, value):
        return ('<details><summary>' + esc(title) + '</summary><pre>' +
                escape(json.dumps(value, ensure_ascii=False, indent=2)) + '</pre></details>')

    def time(value):
        return 'Not provided' if value is None else f'{value * 1e6:,.3f} µs'

    def percent(value):
        return 'Not compared' if value is None else f'{value:+.2%}'

    observation = report['observation']
    comparison = report.get('comparison') or {}
    observed = metric(observation, 'duration_s')
    values = [('Model-only prediction', time(comparison.get('baseline_s'))),
              ('NCU measurement', time(comparison.get('ncu_duration_s', observed))),
              ('Joint prediction', time(comparison.get('joint_s'))),
              ('Model-only relative difference', percent(comparison.get('baseline_relative_difference'))),
              ('Joint prediction relative difference', percent(comparison.get('joint_relative_difference')))]
    labels = {'diagnostic_hint': 'Diagnostic hint', 'observed_difference': 'Observed difference or additional traffic',
              'invalid_evidence': 'Inconsistent counter evidence', 'not_triggered': 'Checked, not triggered',
              'insufficient_evidence': 'Insufficient evidence', 'not_compared': 'Not compared', 'compared': 'Numerical comparison available'}
    # Presentation only: compared is neutral, not a second error-threshold rule.
    styles = {'diagnostic_hint': 'detected', 'observed_difference': 'detected',
              'invalid_evidence': 'insufficient_evidence', 'not_triggered': 'not_detected',
              'insufficient_evidence': 'insufficient_evidence', 'not_compared': 'insufficient_evidence',
              'compared': 'information'}
    priority = {'detected': 0, 'insufficient_evidence': 1, 'information': 2, 'not_detected': 3}
    sections = []
    for question in report['questions']:
        state = styles.get(question['status'], 'insufficient_evidence')
        metrics = {k: observation['metrics'].get(k) for k in question['metric_keys']}
        evidence = {'scope': question['scope'], 'rules': question['rules'],
                    'missing_metric_keys': question['missing_metric_keys']}
        content = (f'<details class="category {state}" data-question="{esc(question["id"])}"' +
                   (' open' if state == 'detected' else '') + '><summary>' + esc(question['question']) +
                   f' <span>{esc(labels.get(question["status"], question["status"]))}</span></summary>' +
                   '<p>' + esc(question['interpretation']) + '</p>' +
                   detail('Diagnosis metrics', metrics) + detail('Evidence and rules', evidence) +
                   detail('Assumptions and scope', {'scope': question['scope'],
                          'note': 'NCU kernel-level observations are not phase measurements; diagnostic hints do not prove a cause.',
                          'configuration': report['diagnostic_configuration']}) + '</details>')
        sections.append((priority[state], content))
    sections.sort(key=lambda item: item[0])
    facts = {'target': observation.get('launch'), 'request': observation['request'],
             'provenance': observation['provenance'], 'cache_rates': report['cache_rates'],
             'source_index_scope': report['source_index_scope']}
    adoption = ''
    if report['joint_result'] and report['joint_result'].get('status') == 'not_eligible':
        adoption = detail('Joint not eligible; baseline retained without numerical comparison', {
            key: report['joint_result'].get(key) for key in ('model_status', 'joint_status', 'reason_code', 'reason')})
    elif report['joint_result']:
        joint = report['joint_result']
        adoption = ('<h2>Joint prediction: adopted observations</h2><p>The six diagnostic categories on this page use NCU observations. '
                    '<a href="joint-model/report.html">View model diagnoses and pipeline traces updated with observations</a> Both sets of findings are preserved separately.</p>' +
                    detail('Adoption records and execution conditions', {'selection': joint['selection'], 'execution': joint['joint']['execution']}) +
                    detail('Memory-demand allocation and scope', joint['joint']['memory_cost'].get('observed_demand_evidence', [])))
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1"><title>TileSight Observation Diagnostic Report</title>'
            '<style>body{font:16px system-ui;max-width:1120px;margin:32px auto;padding:0 20px;color:#18212f;background:#fafbfd}'
            'details{margin:12px 0;padding:14px;border:1px solid #d9dee6;border-radius:8px;background:white}'
            'summary{cursor:pointer;font-weight:600}summary span{font-size:13px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}'
            '.detected{border-color:#c73d3d}.detected>summary{color:#ae2525}.not_detected{border-color:#348452}.not_detected>summary{color:#287344}'
            '.insufficient_evidence{color:#616975}.metrics{display:flex;flex-wrap:wrap;gap:12px}.metrics div{padding:16px;background:white;border:1px solid #d9dee6;border-radius:8px;flex:1;min-width:150px}'
            'dt{font-size:14px;color:#596474}dd{font-size:23px;margin:8px 0 0}a{color:#145ac0}nav a{margin-right:16px}</style></head><body>' +
            f'<h1>TileSight {esc("Joint " if report["mode"] == "joint" else "Runtime ")}Diagnostic Report</h1>' +
            '<nav><a href="#diagnoses">Six diagnostic categories</a><a href="#execution">Perfetto view</a><a href="#configuration">Case and capture conditions</a></nav>' +
            '<dl class="metrics">' + ''.join(f'<div><dt>{esc(k)}</dt><dd>{esc(v)}</dd></div>' for k, v in values) + '</dl>' +
            f'<p>Capture status: {esc(report["status"])}. Missing is not zero; screening hints are not proven causes; aggregate observations are not measured phase durations.</p>' +
            '<p>Relative difference is (prediction - measurement) / measurement. No comparison does not imply zero error. Joint predictions use observations and are not independent accuracy validation.</p>' +
            (detail('Timing scope and comparison conditions', comparison) if comparison else '') +
            '<h2 id="diagnoses">Six diagnostic categories: NCU observations</h2><p>Red indicates diagnostic hints, green checked rules that did not trigger, and gray insufficient evidence. Numerical differences alone are not classified as faults.</p>' +
            ''.join(s[1] for s in sections) + adoption +
            '<h2 id="execution">Perfetto view</h2><p><a href="https://ui.perfetto.dev">Perfetto</a>. Runtime tracks contain observations only; joint pipelines are model predictions.</p><ul>' +
            ''.join('<li>' + link + '</li>' for link in trace_links) + '</ul>' +
            '<h2 id="configuration">Case and capture conditions</h2>' + detail('Inputs, provenance and capture environment', facts) + '</body></html>')
