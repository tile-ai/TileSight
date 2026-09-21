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
        return '未提供' if value is None else f'{value * 1e6:,.3f} µs'

    def percent(value):
        return '未比较' if value is None else f'{value:+.2%}'

    observation = report['observation']
    comparison = report.get('comparison') or {}
    observed = metric(observation, 'duration_s')
    values = [('纯模型预测', time(comparison.get('baseline_s'))),
              ('NCU 实测', time(comparison.get('ncu_duration_s', observed))),
              ('联合预测', time(comparison.get('joint_s'))),
              ('纯模型相对差异', percent(comparison.get('baseline_relative_difference'))),
              ('联合预测相对差异', percent(comparison.get('joint_relative_difference')))]
    labels = {'diagnostic_hint': '有诊断线索', 'observed_difference': '观测到差异或额外流量',
              'invalid_evidence': '计数证据不一致', 'not_triggered': '已检查规则未触发',
              'insufficient_evidence': '证据不足', 'not_compared': '尚未比较', 'compared': '已展示数值差异'}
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
                   detail('诊断指标', metrics) + detail('判断依据与规则', evidence) +
                   detail('假设与适用范围', {'scope': question['scope'],
                          'note': 'NCU kernel 汇总观测不是 Phase 实测；诊断线索不等于确定原因。',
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
        adoption = ('<h2>联合预测：观测采用情况</h2><p>本页六类问题依据 NCU 观测；'
                    '<a href="joint-model/report.html">查看回灌后的模型诊断与流水入口</a>。两类结论分别保留，不互相覆盖。</p>' +
                    detail('采用记录与执行条件', {'selection': joint['selection'], 'execution': joint['joint']['execution']}) +
                    detail('访存分配及适用范围', joint['joint']['memory_cost'].get('observed_demand_evidence', [])))
    return ('<!doctype html><html lang="zh"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1"><title>TileSight 观测问题分析报告</title>'
            '<style>body{font:16px system-ui;max-width:1120px;margin:32px auto;padding:0 20px;color:#18212f;background:#fafbfd}'
            'details{margin:12px 0;padding:14px;border:1px solid #d9dee6;border-radius:8px;background:white}'
            'summary{cursor:pointer;font-weight:600}summary span{font-size:13px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}'
            '.detected{border-color:#c73d3d}.detected>summary{color:#ae2525}.not_detected{border-color:#348452}.not_detected>summary{color:#287344}'
            '.insufficient_evidence{color:#616975}.metrics{display:flex;flex-wrap:wrap;gap:12px}.metrics div{padding:16px;background:white;border:1px solid #d9dee6;border-radius:8px;flex:1;min-width:150px}'
            'dt{font-size:14px;color:#596474}dd{font-size:23px;margin:8px 0 0}a{color:#145ac0}nav a{margin-right:16px}</style></head><body>' +
            f'<h1>TileSight {esc("联合" if report["mode"] == "joint" else "运行时")}问题分析报告</h1>' +
            '<nav><a href="#diagnoses">六类问题</a><a href="#execution">Perfetto 视图</a><a href="#configuration">测例与采集条件</a></nav>' +
            '<dl class="metrics">' + ''.join(f'<div><dt>{esc(k)}</dt><dd>{esc(v)}</dd></div>' for k, v in values) + '</dl>' +
            f'<p>采集状态：{esc(report["status"])}。缺失不是零；筛查线索不是确定原因；汇总观测不是 Phase 实测时间。</p>' +
            '<p>相对差异为（预测 − 实测）/ 实测。未比较不代表零误差；联合预测使用了观测，不是独立精度验证。</p>' +
            (detail('时间口径与比较条件', comparison) if comparison else '') +
            '<h2 id="diagnoses">六类问题：NCU 观测</h2><p>红色表示诊断线索，绿色表示已检查未触发；证据不足显示灰色。数值对比本身不判定为故障。</p>' +
            ''.join(s[1] for s in sections) + adoption +
            '<h2 id="execution">Perfetto 视图</h2><p><a href="https://ui.perfetto.dev">Perfetto 工具</a>。运行时轨道只有观测记录，联合流水是模型预测。</p><ul>' +
            ''.join('<li>' + link + '</li>' for link in trace_links) + '</ul>' +
            '<h2 id="configuration">测例与采集条件</h2>' + detail('输入、来源与采集环境', facts) + '</body></html>')
