"""Offline diagnosis overview. Timing visualization belongs to Perfetto."""
from html import escape
import json

from .analysis import KINDS, STATUS, build_analysis, selected_native
from .presentation import pipeline_notice


def _details(title, value):
    return ('<details><summary>' + escape(title) + '</summary><pre>' +
            escape(json.dumps(value, ensure_ascii=False, indent=2)) + '</pre></details>')


def render_source_summary(payload, *, analysis=None, traces=()):
    """Render existing findings; do not introduce a second diagnostic policy."""
    analysis = analysis if analysis is not None else build_analysis(payload)
    mode = analysis['mode']
    selected = selected_native(payload)
    context = payload.get('report_context') or {}
    comparison = context.get('comparison') or {}
    seconds = payload.get('results', {}).get('kernel_body_latency', {}).get('seconds')

    def time(value):
        return 'Not provided' if value is None else f'{value * 1e6:,.3f} µs'

    def percent(value):
        return 'Not compared' if value is None else f'{value:+.2%}'

    def esc(value):
        return escape(str(value), quote=True)

    assumptions = (payload.get('tilesight_native_latency', {}).get('assumptions', []) +
                   selected.get('assumptions', []))
    assumptions = list(dict.fromkeys(assumptions))
    assumptions.extend(payload.get('report_facts', {}).get('transfer_modeling', {}).get('assumptions', []))
    order = ('detected', 'insufficient_evidence', 'information', 'not_detected', 'not_applicable')
    groups = []
    for kind, title in KINDS.items():
        rows = [f for f in analysis['findings'] if f['kind'] == kind]
        # Display priority only. Every individual status remains visible.
        state = next((s for s in order if any(f['status'] == s for f in rows)), 'insufficient_evidence')
        badges = ' · '.join(f'{STATUS[s]} {sum(f["status"] == s for f in rows)}'
                            for s in order if any(f['status'] == s for f in rows))
        cards = []
        for finding in rows:
            phase_ids = finding['phase_ids']
            operations = [op for op in payload.get('report_facts', {}).get('operations', [])
                          if set(op.get('phase_ids', ())) & set(phase_ids)]
            evidence = {k: finding[k] for k in ('rule_id', 'rule_version', 'scope', 'source', 'phase_ids', 'missing')}
            evidence['operations'] = operations
            cards.append(f'<article id="{esc(finding["id"])}" class="finding {esc(finding["status"])}">'
                         f'<p class="badge">{esc(STATUS[finding["status"]])}</p>'
                         f'<p>{esc(finding["summary"])}</p>' +
                         (f'<p class="scope">Related phases: {esc(", ".join(phase_ids))}</p>' if phase_ids else '') +
                         _details('Diagnosis metrics', finding['metrics']) + _details('Evidence and related operations', evidence) +
                         _details('Assumptions and scope', {'scope': finding['scope'], 'assumptions': assumptions,
                                                  'policy': analysis['policy']}) + '</article>')
        if not rows:
            cards.append('<p>No diagnosis is available for this category; it cannot be treated as normal.</p>')
        opened = ' open' if state == 'detected' else ''
        groups.append((order.index(state), f'<details class="category {state}" data-kind="{esc(kind)}"{opened}>'
                       f'<summary>{esc(title)} <span class="badge">{esc(badges or "Insufficient evidence")}</span></summary>' +
                       ''.join(cards) + '</details>'))
    groups.sort(key=lambda item: item[0])
    timings = [('Model-only prediction', time(comparison.get('baseline_s') if mode == 'joint' else seconds)),
               ('NCU measurement', time(comparison.get('ncu_duration_s'))),
               ('Joint prediction', time(seconds) if mode == 'joint' else 'Not run'),
               ('Model-only relative difference', percent(comparison.get('baseline_relative_difference'))),
               ('Joint prediction relative difference', percent(comparison.get('joint_relative_difference')))]
    timing_html = ''.join(f'<div><dt>{esc(k)}</dt><dd>{esc(v)}</dd></div>' for k, v in timings)
    links = ''.join(f'<li><a href="{esc(t["file"])}">{esc(t["label"])}</a> — '
                    f'{esc(t["coverage"])}; {t["phase_slices"]} phase slices</li>' for t in traces)
    links = '<ul>' + links + '</ul>' if links else '<p>Export a Perfetto trace from the same result JSON.</p>'
    configuration = {'entry': payload.get('entry'), 'mode': mode,
                     'execution': analysis['execution'].get('residency'),
                     'grid': analysis['execution'].get('grid'), 'sm_count': analysis['execution'].get('sm_count')}
    notice = pipeline_notice(payload, has_placement=any(t['phase_slices'] for t in traces) if traces else None)
    notice_html = ('<section class="pipeline-notice" role="note"><strong>' + esc(notice['title']) +
                   '</strong><p>' + esc(notice['description']) + '</p></section>') if notice['status'] != 'available' else ''
    path_html = ''
    path = payload.get('analysis_path')
    if path is not None:
        labels = {'middle-ir': 'Middle-IR analysis', 'high-ir': 'High-IR estimate', None: 'No complete analysis path selected'}
        title = labels[path['selected_path']]
        if path['requested_path'] == 'auto' and path['selected_path'] == 'high-ir':
            title = 'High-IR fallback estimate'
        path_html = ('<section><strong>' + esc(title) + '</strong><p>Requested path: ' +
                     esc(path['requested_path']) + '; Association eligibility at model preparation: ' + esc(path['runtime_eligibility']) +
                     '</p>' + _details('Path attempts and evidence', path) + '</section>')
        if mode == 'joint':
            path_html += ('<section role="note"><strong>Observations are associated with this joint analysis</strong><p>'
                          'The eligibility record above describes model preparation; it does not indicate rejection of this joint analysis. '
                          'Adopted measurement feedback: execution environment ' + ('yes' if context.get('applied_execution') else 'no') +
                          '; memory demand ' + ('yes' if context.get('applied_memory') else 'no') + '.</p></section>')
    if context.get('joint_latency_available') is False:
        path_html += ('<section role="note"><strong>Joint result unavailable; showing the model-only baseline</strong><p>' +
                      esc(context.get('reason') or context.get('reason_code') or 'Joint analysis is incomplete') +
                      '</p><p>The timings and schedule shown here are not predictions updated with runtime observations.</p></section>')
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1"><title>TileSight Diagnostic Report</title>'
            '<style>body{font:16px system-ui;max-width:1120px;margin:32px auto;padding:0 20px;color:#18212f;background:#fafbfd}'
            'h1{font-size:28px}a{color:#145ac0}details,section{margin:12px 0;padding:14px;border:1px solid #d9dee6;border-radius:8px;background:white}'
            'summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}'
            '.finding{padding:8px 12px;margin-top:12px;border-left:4px solid #8794a5}.finding details{background:#fafbfd}'
            '.detected{border-color:#c73d3d}.detected>summary,.detected>.badge{color:#ae2525}'
            '.not_detected{border-color:#348452}.not_detected>summary,.not_detected>.badge{color:#287344}'
            '.insufficient_evidence,.not_applicable{color:#616975}.badge,.scope{font-size:13px}.scope{overflow-wrap:anywhere}'
            '.metrics{display:flex;flex-wrap:wrap;gap:12px}.metrics div{background:white;border:1px solid #d9dee6;border-radius:8px;padding:16px;flex:1;min-width:150px}'
            'dt{color:#596474;font-size:14px}dd{font-size:23px;margin:8px 0 0}nav{margin:18px 0}nav a{margin-right:16px}</style></head><body>'
            f'<h1>TileSight {esc({"model": "Model ", "joint": "Joint "}.get(mode, mode))}Diagnostic Report</h1>'
            '<nav><a href="#diagnoses">Six diagnostic categories</a><a href="#execution">Pipeline and resource usage</a><a href="#configuration">Case and configuration</a></nav>'
            f'<p>Modeled kernel-body duration: <strong>{time(seconds)}</strong></p><dl class="metrics">{timing_html}</dl>'
            + path_html + notice_html +
            '<p>Relative difference is (prediction - measurement) / measurement. No comparison is made without observations. Joint predictions use runtime feedback and are not independent accuracy validation.</p>' +
            (_details('Timing scope and comparison conditions', comparison) if comparison else '') +
            '<h2 id="diagnoses">Six diagnostic categories</h2><p>Red indicates a triggered rule, green a checked rule that did not trigger, and gray insufficient evidence, not run or not applicable. '
            'Findings do not prove a fault; an untriggered rule does not rule out all issues.</p>' + ''.join(g[1] for g in groups) +
            '<h2 id="execution">Pipeline and resource usage: Perfetto</h2><p><a href="https://ui.perfetto.dev">Perfetto</a>. '
            'Open a trace below to inspect phases, resources and dependencies. HTML does not duplicate the timeline.</p>' + links +
            '<p>Model and joint phase timings are predictions, not measured phase durations. A local period does not represent the full grid; periodic search need not reproduce the actual schedule. '
            'When phase start times are unavailable, only costs and diagnoses are shown; no timeline is invented.</p>' +
            '<h2 id="configuration">Case and configuration</h2>' + _details('Inputs, execution conditions and work size', configuration) +
            _details('Global assumptions and diagnostic policy', {'assumptions': assumptions, 'policy': analysis['policy']}) +
            (_details('Copy mechanisms and completion protocols (middle-IR modeling assumptions)', payload['report_facts']['transfer_modeling'])
             if payload.get('report_facts', {}).get('transfer_modeling') else '') +
            '</body></html>')
