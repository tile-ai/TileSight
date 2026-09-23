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
        return '未提供' if value is None else f'{value * 1e6:,.3f} µs'

    def percent(value):
        return '未比较' if value is None else f'{value:+.2%}'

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
                         (f'<p class="scope">关联 Phase：{esc(", ".join(phase_ids))}</p>' if phase_ids else '') +
                         _details('诊断指标', finding['metrics']) + _details('判断依据与关联操作', evidence) +
                         _details('假设与适用范围', {'scope': finding['scope'], 'assumptions': assumptions,
                                                  'policy': analysis['policy']}) + '</article>')
        if not rows:
            cards.append('<p>未提供该类别的诊断记录，不能判断为正常。</p>')
        opened = ' open' if state == 'detected' else ''
        groups.append((order.index(state), f'<details class="category {state}" data-kind="{esc(kind)}"{opened}>'
                       f'<summary>{esc(title)} <span class="badge">{esc(badges or "缺少所需信息")}</span></summary>' +
                       ''.join(cards) + '</details>'))
    groups.sort(key=lambda item: item[0])
    timings = [('纯模型预测', time(comparison.get('baseline_s') if mode == 'joint' else seconds)),
               ('NCU 实测', time(comparison.get('ncu_duration_s'))),
               ('联合预测', time(seconds) if mode == 'joint' else '未执行'),
               ('纯模型相对差异', percent(comparison.get('baseline_relative_difference'))),
               ('联合预测相对差异', percent(comparison.get('joint_relative_difference')))]
    timing_html = ''.join(f'<div><dt>{esc(k)}</dt><dd>{esc(v)}</dd></div>' for k, v in timings)
    links = ''.join(f'<li><a href="{esc(t["file"])}">{esc(t["label"])}</a> — '
                    f'{esc(t["coverage"])}；{t["phase_slices"]} 个阶段区间</li>' for t in traces)
    links = '<ul>' + links + '</ul>' if links else '<p>请从同一结果 JSON 导出 Perfetto 文件。</p>'
    configuration = {'entry': payload.get('entry'), 'mode': mode,
                     'execution': analysis['execution'].get('residency'),
                     'grid': analysis['execution'].get('grid'), 'sm_count': analysis['execution'].get('sm_count')}
    notice = pipeline_notice(payload, has_placement=any(t['phase_slices'] for t in traces) if traces else None)
    notice_html = ('<section class="pipeline-notice" role="note"><strong>' + esc(notice['title']) +
                   '</strong><p>' + esc(notice['description']) + '</p></section>') if notice['status'] != 'available' else ''
    path_html = ''
    path = payload.get('analysis_path')
    if path is not None:
        labels = {'middle-ir': '中间 IR 分析', 'high-ir': '高级 IR 估计', None: '未选出完整分析路径'}
        title = labels[path['selected_path']]
        if path['requested_path'] == 'auto' and path['selected_path'] == 'high-ir':
            title = '高级 IR 回退估计'
        path_html = ('<section><strong>' + esc(title) + '</strong><p>请求路径：' +
                     esc(path['requested_path']) + '；纯模型准备阶段的关联资格：' + esc(path['runtime_eligibility']) +
                     '</p>' + _details('路径尝试与依据', path) + '</section>')
        if mode == 'joint':
            path_html += ('<section role="note"><strong>本次联合分析已完成观测关联</strong><p>'
                          '上面的资格记录属于纯模型准备阶段，不表示本次联合分析被拒绝。'
                          '本次采用的实测反馈：执行环境 ' + ('是' if context.get('applied_execution') else '否') +
                          '；访存需求 ' + ('是' if context.get('applied_memory') else '否') + '。</p></section>')
    if context.get('joint_latency_available') is False:
        path_html += ('<section role="note"><strong>联合结果不可用，以下展示纯模型基线</strong><p>' +
                      esc(context.get('reason') or context.get('reason_code') or '联合分析未完成') +
                      '</p><p>这里的时间和流水不是观测回灌后的联合预测。</p></section>')
    return ('<!doctype html><html lang="zh"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1"><title>TileSight 问题分析报告</title>'
            '<style>body{font:16px system-ui;max-width:1120px;margin:32px auto;padding:0 20px;color:#18212f;background:#fafbfd}'
            'h1{font-size:28px}a{color:#145ac0}details,section{margin:12px 0;padding:14px;border:1px solid #d9dee6;border-radius:8px;background:white}'
            'summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}'
            '.finding{padding:8px 12px;margin-top:12px;border-left:4px solid #8794a5}.finding details{background:#fafbfd}'
            '.detected{border-color:#c73d3d}.detected>summary,.detected>.badge{color:#ae2525}'
            '.not_detected{border-color:#348452}.not_detected>summary,.not_detected>.badge{color:#287344}'
            '.insufficient_evidence,.not_applicable{color:#616975}.badge,.scope{font-size:13px}.scope{overflow-wrap:anywhere}'
            '.metrics{display:flex;flex-wrap:wrap;gap:12px}.metrics div{background:white;border:1px solid #d9dee6;border-radius:8px;padding:16px;flex:1;min-width:150px}'
            'dt{color:#596474;font-size:14px}dd{font-size:23px;margin:8px 0 0}nav{margin:18px 0}nav a{margin-right:16px}</style></head><body>'
            f'<h1>TileSight {esc({"model": "模型", "joint": "联合"}.get(mode, mode))}问题分析报告</h1>'
            '<nav><a href="#diagnoses">六类问题</a><a href="#execution">流水与资源占用</a><a href="#configuration">测例与配置</a></nav>'
            f'<p>kernel 主体模型时间：<strong>{time(seconds)}</strong></p><dl class="metrics">{timing_html}</dl>'
            + path_html + notice_html +
            '<p>预测与实测差异为（预测 − 实测）/ 实测；未提供观测时不进行比较。联合预测使用观测回灌，不是独立精度验证。</p>' +
            (_details('时间口径与比较条件', comparison) if comparison else '') +
            '<h2 id="diagnoses">六类问题分析</h2><p>红色为规则触发，绿色为已检查未触发，灰色为证据不足或未执行、不适用。'
            '分析结果不等于已证明存在问题；未触发也不代表排除了所有问题。</p>' + ''.join(g[1] for g in groups) +
            '<h2 id="execution">流水与资源占用：Perfetto</h2><p><a href="https://ui.perfetto.dev">Perfetto 工具</a>。'
            '打开下列 trace 文件查看阶段、资源和依赖；HTML 不重复绘制流水。</p>' + links +
            '<p>模型及联合阶段时间都是预测，不是运行时阶段实测。局部周期不代表完整 grid 执行，周期搜索不一定达到实际调度周期。'
            '没有阶段起点时，只展示成本与诊断，不伪造时间线。</p>' +
            '<h2 id="configuration">测例与配置</h2>' + _details('输入、执行条件与工作规模', configuration) +
            _details('全局假设与诊断策略', {'assumptions': assumptions, 'policy': analysis['policy']}) +
            (_details('Copy 机制与完成协议（中间层模型假设）', payload['report_facts']['transfer_modeling'])
             if payload.get('report_facts', {}).get('transfer_modeling') else '') +
            '</body></html>')
