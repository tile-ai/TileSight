'''Human-oriented HTML projection for validated report view models.'''

from __future__ import annotations

import json
from html import escape
from typing import Any

from tilesight_for_tilelang.contracts.report import ReportTable, ReportViewModel
from tilesight_for_tilelang.contracts.runtime.results import RUNTIME_RESULT_SCHEMA_VERSION


def _cell(value: Any) -> str:
    if value is None:
        return ''
    if type(value) is bool:
        return 'true' if value else 'false'
    if isinstance(value, (tuple, list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return str(value)


def _table(view: ReportViewModel, name: str) -> ReportTable | None:
    return next((item for item in view.tables if item.name == name), None)


def _records(table: ReportTable | None) -> list[dict[str, Any]]:
    if table is None:
        return []
    return [dict(zip(table.columns, row, strict=True)) for row in table.rows]


def _duration(value: Any) -> str:
    if value is None or value == '':
        return '未计算'
    seconds = float(value)
    if seconds >= 1.0e-3:
        return f'{seconds * 1.0e3:.3f} ms'
    if seconds >= 1.0e-7:
        return f'{seconds * 1.0e6:.3f} μs'
    return f'{seconds * 1.0e9:.3f} ns'


def _bytes(value: Any) -> str:
    if value is None or value == '':
        return '未计算'
    amount = float(value)
    if amount >= 1024.0**3:
        return f'{amount / 1024.0**3:.3f} GiB'
    if amount >= 1024.0**2:
        return f'{amount / 1024.0**2:.3f} MiB'
    if amount >= 1024.0:
        return f'{amount / 1024.0:.3f} KiB'
    return f'{amount:.0f} B'


def _percent(value: Any) -> str:
    if value is None or value == '':
        return '未计算'
    return f'{100.0 * float(value):.1f}%'


_TABLE_TITLES = {
    'summary': '报告追溯信息',
    'overview': '报告概览',
    'requests': '模型请求',
    'tile_operations': 'Tile 操作与元数据',
    'transfer_modeling': 'Copy 机制与完成协议（中间层模型假设）',
    'tile_operation_accesses': 'Tile 操作的访存',
    'tile_operation_buffers': 'Tile 操作的缓冲区',
    'tile_operation_phase_bindings': 'Tile 操作与阶段的对应关系',
    'phases': '流水阶段',
    'phase_timings': '阶段耗时',
    'resources': '阶段资源用量',
    'actors': '执行者顺序',
    'regions': '程序区域',
    'dependencies': '阶段依赖',
    'carries': '跨轮依赖',
    'pipeline_buffers': '流水缓冲区',
    'resource_orders': '资源执行顺序',
    'periodic_regions': '周期流水结果',
    'native_grid': '完整网格结果',
    'hotspots': '热点阶段排序',
    'hardware_hierarchy': '硬件资源汇总',
    'scale_unit_timings': '不同执行尺度的耗时',
    'memory_traffic': '分层内存流量',
    'cache_accesses': '缓存访问',
    'diagnoses': '诊断结果',
    'diagnosis_metrics': '诊断指标',
    'evidence': '证据',
    'assumptions': '假设与限制',
    'diagnostics': '程序诊断信息',
    'table_catalog': '表格目录',
}


_DIAGNOSIS_TITLES = {
    'pipeline_bottleneck': '流水线限制',
    'transfer_anomaly': '跨层搬运量',
    'cache_utilization': '缓存利用率',
    'compute_io_overlap': '计算与访存重叠',
    'load_imbalance': '负载利用率',
    'model_deviation': '模型与实测偏差',
}


_WORK_TITLES = {
    'contraction': '矩阵乘或张量收缩',
    'transfer': '数据搬运',
    'pointwise': '逐元素计算',
    'reduction': '归约',
    'opaque': '未展开操作',
    'copy': '数据搬运',
    'fill': '初始化',
    'evaluate': '计算',
}


_AUDIT_GROUPS = (
    ('输入、版本与范围', ('summary', 'requests', 'table_catalog')),
    (
        '程序事实与对应关系',
        (
            'tile_operation_accesses',
            'transfer_modeling',
            'tile_operation_buffers',
            'tile_operation_phase_bindings',
            'phases',
            'actors',
            'regions',
            'dependencies',
            'carries',
            'pipeline_buffers',
            'resource_orders',
        ),
    ),
    (
        '成本与硬件证据',
        ('phase_timings', 'resources', 'hardware_hierarchy'),
    ),
    (
        '诊断依据',
        ('diagnoses', 'diagnosis_metrics', 'evidence', 'assumptions', 'diagnostics'),
    ),
)


def _friendly_scope(row: dict[str, Any]) -> str:
    request = {
        'native.full_kernel': '完整 kernel',
        'periodic.primary': '稳态循环',
    }.get(_cell(row['request_id']), _cell(row['request_id']))
    scope = {
        'kernel': 'kernel',
        'periodic_region': '周期区域',
        'sm_wave': 'SM 尾波',
        'cta': 'CTA 内部',
    }.get(_cell(row['scope_kind']), _cell(row['scope_kind']))
    return f'{request} · {scope}'


def _friendly_summary(value: Any) -> str:
    return (
        _cell(value)
        .replace('recurrence', '跨轮依赖')
        .replace('credit', '缓冲容量')
        .replace('resource', '硬件资源')
    )


def _raw_table(table: ReportTable) -> str:
    heading = ''.join(f'''<th>{escape(name)}</th>''' for name in table.columns)
    body = ''.join(
        '<tr>'
        + ''.join(f'''<td>{escape(_cell(value))}</td>''' for value in row)
        + '</tr>'
        for row in table.rows
    )
    if not body:
        body = f'''<tr><td class='empty' colspan='{len(table.columns)}'>无数据</td></tr>'''
    title = escape(_TABLE_TITLES.get(table.name, table.name))
    return (
        f'''<div class='raw-table {escape(table.name)}'><h4>{title}</h4>'''
        f'''<div class='table-wrap'><table><thead><tr>{heading}</tr></thead>'''
        f'''<tbody>{body}</tbody></table></div></div>'''
    )


def _summary(view: ReportViewModel) -> dict[str, Any]:
    table = _table(view, 'summary')
    return {} if table is None else dict(table.rows)


def _overview(view: ReportViewModel) -> str:
    summary = _summary(view)
    overview = _records(_table(view, 'overview'))
    native = _records(_table(view, 'native_grid'))
    periodic = _records(_table(view, 'periodic_regions'))
    kernel_id = next(
        (
            item['value']
            for item in overview
            if item['metric'] == 'kernel_id' and item['value']
        ),
        summary.get('prim_func') or 'TileLang kernel',
    )
    total = native[0]['total_s'] if native else None
    selected_ii = periodic[0]['selected_ii_s'] if periodic else None
    limiting = periodic[0]['limiting_bound'] if periodic else None
    limiting_text = {
        'resource': '硬件资源',
        'recurrence': '跨轮依赖',
        'pipeline_credit': '流水缓冲容量',
    }
    limits = (
        '、'.join(limiting_text.get(item, item) for item in str(limiting).split('|'))
        if limiting
        else '未计算'
    )
    device = summary.get('device_name') or '设备信息不可用'
    clock = summary.get('calibration_sm_clock_mhz')
    clock_state = summary.get('calibration_clock_lock_state')
    chips = [
        device,
        summary.get('calibration_target_arch'),
        f'''SM {clock} MHz''' if clock else None,
        '锁频' if clock_state == 'locked' else clock_state,
        f'''TileLang {summary.get('tilelang_version')}'''
        if summary.get('tilelang_version')
        else None,
    ]
    chip_html = ''.join(
        f'''<span class='chip'>{escape(_cell(value))}</span>'''
        for value in chips
        if value
    )
    status_text = '完整' if view.overall_status == 'complete' else view.overall_status
    source_only = bool(summary.get('source_report'))
    total_label = 'kernel 主体模型时间' if source_only else '完整 kernel 模型时间'
    total_foot = '不含 launch 与主机调度' if source_only else ('完整网格结果' if native else '本次未计算')
    return f'''
    <header id='overview'>
      <span class='prototype'>自动生成 · 模型分析</span>
      <h1>{escape(_cell(kernel_id))} 性能分析报告</h1>
      <p class='subtitle'>单个 TileLang kernel · {escape(_cell(device))}</p>
      <div class='chips'>{chip_html}</div>
      <div class='notice'><strong>结果性质：</strong>以下时间是 TileSight 模型估计，不是运行时实测。本报告没有运行时观测时，不评估模型与实测的偏差。</div>
      <div class='metrics'>
        {_metric(total_label, _duration(total), total_foot)}
        {_metric('稳态启动间隔（II）', _duration(selected_ii), '下一轮最早开始时间')}
        {_metric('主要流水限制', limits, '由资源、依赖和缓冲容量共同比较')}
        {_metric('报告完整性', status_text, '所有缺失和近似仍在报告中明确标记', 'complete' if view.overall_status == 'complete' else '')}
      </div>
    </header>'''


def _metric(label: str, value: str, foot: str, css_class: str = '') -> str:
    return f'''<article class='metric'><div class='label'>{escape(label)}</div><div class='value {css_class}'>{escape(value)}</div><div class='foot'>{escape(foot)}</div></article>'''


def _diagnoses(view: ReportViewModel) -> str:
    rows = _records(_table(view, 'diagnoses'))
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {
        'detected': {},
        'insufficient': {},
        'not_detected': {},
    }
    for row in rows:
        status = row['status']
        outcome = (
            'detected'
            if status == 'detected'
            else 'not_detected'
            if status == 'not_detected'
            else 'insufficient'
        )
        groups[outcome].setdefault(row['kind'], []).append(row)

    def cards(outcome: str) -> str:
        rendered = []
        for kind, values in groups[outcome].items():
            scopes = '；'.join(
                dict.fromkeys(
                    _friendly_scope(item)
                    for item in values
                )
            )
            summaries = ' '.join(
                dict.fromkeys(_friendly_summary(item['summary']) for item in values)
            )
            title = _DIAGNOSIS_TITLES.get(kind, kind)
            status_text = {
                'detected': '确凿问题',
                'insufficient': '证据不足或未执行',
                'not_detected': '未发现',
            }[outcome]
            rendered.append(
                f'''<article class='diagnosis-card {outcome}'>'''
                f'''<div class='diagnosis-head'><h3>{escape(title)}</h3>'''
                f'''<span class='status-tag'>{status_text}</span></div>'''
                f'''<p class='diagnosis-scope'>{escape(scopes)}</p>'''
                f'''<p>{escape(summaries)}</p></article>'''
            )
        return ''.join(rendered)

    detected = cards('detected') or '<p class=empty>没有模型明确标记的问题。</p>'
    insufficient = cards('insufficient')
    not_detected = cards('not_detected')
    details = ''
    if insufficient:
        details += (
            f'''<details class='diagnosis-group insufficient'><summary>'''
            f'''证据不足或未执行（{len(groups['insufficient'])} 类）</summary>'''
            f'''<div class='diagnosis-grid'>{insufficient}</div></details>'''
        )
    if not_detected:
        details += (
            f'''<details class='diagnosis-group not-detected'><summary>'''
            f'''未发现问题（{len(groups['not_detected'])} 类）</summary>'''
            f'''<div class='diagnosis-grid'>{not_detected}</div></details>'''
        )
    return (
        f'''<section class='section' id='findings'><h2>发现的性能问题</h2>'''
        f'''<p class='section-lead'>相同问题在不同分析范围中的结果合并展示；原始记录保留在审计附录。</p>'''
        f'''<div class='diagnosis-grid'>{detected}</div>{details}</section>'''
    )


def _bound_name(value: str) -> str:
    return {
        'resource': '硬件资源',
        'recurrence': '跨轮依赖',
        'pipeline_credit': '流水缓冲容量',
    }.get(value, value)


def _bar(label: str, value: float, maximum: float, *, limiting: bool) -> str:
    width = 0.0 if maximum <= 0.0 else min(100.0, 100.0 * value / maximum)
    css = 'bar limit' if limiting else 'bar'
    return f'''<div class='bar-row'><span>{escape(label)}</span><div class='bar-track'><div class='{css}' style='width:{width:.3f}%'></div></div><span class='bar-value'>{escape(_duration(value))}</span></div>'''


def _scale_panel(view: ReportViewModel) -> str:
    rows = _records(_table(view, 'scale_unit_timings'))
    labels = {
        'work_unit': '单个工作单元',
        'resident_group': '同一常驻组',
        'tail_wave': '最后一个波次',
        'kernel_body': 'kernel 主体',
        'kernel_total': '完整 kernel',
    }
    body = ''.join(
        f'''<div class='key-value'><span>{escape(labels.get(row['scale_unit'], row['scale_unit']))}</span><b>{escape(_duration(row['modeled_latency_s']))}</b></div>'''
        for row in rows
    )
    if not body:
        body = '<p class=empty>本次没有完整网格时间。</p>'
    return f'''<article class='panel'><h3>不同执行尺度的时间</h3><p>从单个工作单元到完整 kernel 的模型时间。</p>{body}</article>'''


def _periodic_panel(view: ReportViewModel) -> str:
    rows = _records(_table(view, 'periodic_regions'))
    if not rows:
        return '''<article class='panel'><h3>稳态流水限制</h3><p class='empty'>本次没有周期流水结果。</p></article>'''
    blocks = []
    for row in rows:
        values = {
            'resource': float(row['resource_ii_s']),
            'recurrence': float(row['recurrence_ii_s']),
            'pipeline_credit': float(row['credit_ii_s']),
        }
        maximum = max(values.values())
        limiting = set(str(row['limiting_bound']).split('|'))
        bars = ''.join(
            _bar(_bound_name(name), value, maximum, limiting=name in limiting)
            for name, value in values.items()
        )
        search = (
            f'''探索 {row['orderings_explored']} 个符合已知约束的执行顺序。'''
            if row['orderings_explored'] is not None
            else '执行顺序数量未知。'
        )
        blocks.append(
            f'''<div class='periodic-block'><p class='scope'>{escape(_cell(row['request_id']))} · {escape(_cell(row['region_id']))}</p>{bars}<p>{escape(search)}</p></div>'''
        )
    description = (
        '以下是资源、依赖和缓冲容量下界，不一定达到实际调度周期；最终 II 由 TileSight 调度搜索给出。'
        if _summary(view).get('source_report')
        else '最长的限制决定最终启动间隔，红色为实际限制项。'
    )
    return f'''<article class='panel'><h3>稳态流水限制</h3><p>{description}</p>{''.join(blocks)}</article>'''


def _hotspot_panel(view: ReportViewModel) -> str:
    hotspot_table = _table(view, 'hotspots')
    rows = _records(hotspot_table)
    if not rows:
        return '''<article class='panel'><h3>最耗时的阶段</h3><p class='empty'>没有阶段时间。</p></article>'''
    selected: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for row in rows:
        request_id = _cell(row['request_id'])
        counts[request_id] = counts.get(request_id, 0) + 1
        if counts[request_id] <= 5:
            selected.append(row)
    maximum = max(float(row['modeled_latency_s']) for row in selected)
    body = ''.join(
        f'''<div class='bar-row'><span title='{escape(_cell(row['phase_id']))}'>{escape(_WORK_TITLES.get(_cell(row['work_kinds']), _cell(row['work_kinds'])))}</span><div class='bar-track'><div class='bar hotspot' style='width:{100.0 * float(row['modeled_latency_s']) / maximum:.3f}%'></div></div><span class='bar-value'>{escape(_duration(row['modeled_latency_s']))}</span></div>'''
        for row in selected
    )
    return (
        '''<article class='panel'><h3>最耗时的阶段</h3>'''
        '''<p>每个分析范围最多显示五项；阶段可能重叠，不能直接相加得到 kernel 总时间。</p>'''
        f'''{body}<details class='inline-detail'><summary>查看全部热点阶段</summary>{_raw_table(hotspot_table)}</details></article>'''
    )


def _grid_panel(view: ReportViewModel) -> str:
    rows = _records(_table(view, 'native_grid'))
    if not rows:
        return '''<article class='panel'><h3>网格与 SM 利用率</h3><p class='empty'>本次没有完整网格结果。</p></article>'''
    body = []
    for row in rows:
        tail_text = (
            _percent(row['tail_factor'])
            if int(row['tail_work_units']) > 0
            else '无尾波'
        )
        body.append(
            f'''<p class='scope'>{escape(_cell(row['request_id']))}</p>'''
            f'''<div class='key-value'><span>SM 数量</span><b>{escape(_cell(row['sm_count']))}</b></div>'''
            f'''<div class='key-value'><span>物理 CTA 数量</span><b>{escape(_cell(row['active_physical_ctas']))}</b></div>'''
            f'''<div class='key-value'><span>每 SM 常驻 CTA</span><b>{escape(_cell(row['effective_resident_ctas_per_sm']))}</b></div>'''
            f'''<div class='key-value'><span>执行波次数</span><b>{escape(_cell(row['waves']))}</b></div>'''
            f'''<div class='key-value'><span>尾波利用率</span><b>{escape(tail_text)}</b></div>'''
        )
    return f'''<article class='panel'><h3>网格与 SM 利用率</h3><p>分析 CTA 在 SM 之间的分配，不代表 CTA 内线程负载。</p>{''.join(body)}</article>'''


def _memory_panel(view: ReportViewModel) -> str:
    traffic = _records(_table(view, 'memory_traffic'))
    accesses = _records(_table(view, 'cache_accesses'))
    memory_statuses = {
        _cell(row['value'])
        for row in _records(_table(view, 'overview'))
        if row['metric'] == 'memory_status'
    }
    status_text = '、'.join(
        {
            'cache_complete': '完整',
            'cache_approximate': '近似',
            'cache_fallback': '使用基础成本',
            'cache_failed': '失败',
        }.get(item, item)
        for item in sorted(memory_statuses)
    )
    if not traffic and not accesses:
        return '''<article class='panel wide'><h3>访存与缓存</h3><p class='empty'>缓存和分层内存证据不足。</p></article>'''
    traffic_rows = ''.join(
        '<tr>'
        f'''<td>{escape(_cell(row['request_id']))}</td>'''
        f'''<td>{escape(_bytes(row['payload_read_bytes']))}</td>'''
        f'''<td>{escape(_bytes(row['payload_write_bytes']))}</td>'''
        f'''<td>{escape(_bytes(row['l2_request_bytes']))}</td>'''
        f'''<td>{escape(_bytes(float(row['ddr_read_bytes']) + float(row['ddr_write_bytes'])))}</td>'''
        '</tr>'
        for row in traffic
    )
    access_rows = ''.join(
        '<tr>'
        f'''<td>{escape(_cell(row['request_id']))}</td>'''
        f'''<td>{escape(_cell(row['access_name']))}</td>'''
        f'''<td>{escape(_percent(row['l1_5_hit_rate']))}</td>'''
        f'''<td>{escape(_percent(row['l2_hit_rate']))}</td>'''
        f'''<td>{escape(_percent(row['ddr_miss_rate']))}</td>'''
        '</tr>'
        for row in accesses
    )
    return f'''
    <article class='panel wide'><h3>访存与缓存</h3>
      <p>逻辑数据量、预测分层流量和逐访问命中率。缓存分析状态：{escape(status_text or '未知')}；假设保留在审计附录。</p>
      <div class='memory-grid'>
        <div class='table-wrap'><table><thead><tr><th>分析范围</th><th>逻辑读取</th><th>逻辑写入</th><th>L2 请求</th><th>显存读写</th></tr></thead><tbody>{traffic_rows}</tbody></table></div>
        <div class='table-wrap'><table><thead><tr><th>分析范围</th><th>访问</th><th>L1.5 命中</th><th>L2 命中</th><th>到达显存</th></tr></thead><tbody>{access_rows}</tbody></table></div>
      </div>
    </article>'''


def _results(view: ReportViewModel) -> str:
    return f'''
    <section class='section' id='results'><h2>性能分析结果</h2>
      <p class='section-lead'>先展示影响最终时间的结果，再提供程序结构和完整证据。</p>
      <div class='result-grid'>{_scale_panel(view)}{_periodic_panel(view)}{_hotspot_panel(view)}{_grid_panel(view)}{_memory_panel(view)}</div>
    </section>'''


def _operation_kind(row: dict[str, Any]) -> str:
    kind = _cell(row['operation_kind'])
    primitive = _cell(row['primitive_identity'])
    if primitive:
        return f'''{_WORK_TITLES.get(kind, kind)} · {primitive}'''
    return _WORK_TITLES.get(kind, kind)


def _resource_text(value: Any) -> str:
    resources = set(_cell(value).split('|'))
    if any(item.startswith('memory.') for item in resources):
        return '分层内存'
    names = {
        'tensor': 'Tensor Core',
        'memory_copy': '片上搬运',
        'scalar_cuda': 'CUDA Core',
        'sfu': '特殊函数单元',
        'tma': 'TMA',
    }
    return '、'.join(names.get(item, item) for item in resources if item)


def _program(view: ReportViewModel) -> str:
    operations = _records(_table(view, 'tile_operations'))
    preferred = [
        row for row in operations if row['request_id'] == 'native.full_kernel'
    ]
    source = preferred or operations
    unique: dict[str, dict[str, Any]] = {}
    for row in source:
        unique.setdefault(_cell(row['operation_id']), row)
    rows = ''.join(
        '<tr>'
        f'''<td><code>{escape(_cell(row['operation_id']))}</code></td>'''
        f'''<td>{escape(_operation_kind(row))}</td>'''
        f'''<td>{escape(_cell(row['logical_shape']))}</td>'''
        f'''<td>{escape(_resource_text(row['resource_kinds']))}</td>'''
        f'''<td>{escape(_cell(row['phase_relation']))}</td>'''
        '</tr>'
        for row in unique.values()
    )
    if not rows:
        rows = '''<tr><td colspan='5' class='empty'>没有可展示的 Tile 操作。</td></tr>'''
    timeline = _timeline_detail(view)
    return f'''
    <section class='section' id='program'><h2>程序结构</h2>
      <p class='section-lead'>这一层说明模型实际分析了哪些操作，不把操作顺序误写成尚未证明的依赖。</p>
      <div class='table-wrap'><table><thead><tr><th>Tile 操作</th><th>语义</th><th>逻辑形状</th><th>主要资源</th><th>与阶段的关系</th></tr></thead><tbody>{rows}</tbody></table></div>
      {timeline}
    </section>'''


def _timeline_detail(view: ReportViewModel) -> str:
    if not view.timeline:
        return '''<details class='inline-detail'><summary>稳态流水时间线</summary><p class='empty'>没有可绘制的周期时间线。</p></details>'''
    entries = []
    for item in view.timeline:
        left = 100.0 * (item.start_s % item.period_s) / item.period_s
        width = min(100.0, 100.0 * item.duration_s / item.period_s)
        label = f'''{item.request_id} · {item.phase_id}'''
        entries.append(
            f'''<div class='timeline-row'><div><code>{escape(label)}</code><br><span>{escape(_duration(item.duration_s))}</span></div><div class='timeline-track'><div class='timeline-bar' style='left:{left:.3f}%;width:{width:.3f}%'></div></div></div>'''
        )
    return f'''<details class='inline-detail'><summary>稳态流水时间线</summary><div class='timeline'>{''.join(entries)}</div></details>'''


def _audit(view: ReportViewModel) -> str:
    groups = []
    for title, names in _AUDIT_GROUPS:
        tables = ''.join(
            _raw_table(table)
            for name in names
            if (table := _table(view, name)) is not None
        )
        groups.append(
            f'''<details class='audit-group'><summary>{escape(title)}</summary><div class='audit-body'>{tables}</div></details>'''
        )
    return f'''<section class='section audit' id='audit'><h2>审计附录</h2><p class='section-lead'>完整字段默认折叠，但没有从 HTML 中删除。</p>{''.join(groups)}</section>'''


_STYLE = '''
:root{--ink:#17202a;--muted:#667085;--line:#d0d5dd;--paper:#fff;--accent:#2563eb}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{font-family:system-ui,sans-serif;color:var(--ink);margin:0;background:#f5f7fa;line-height:1.5}
.shell{display:grid;grid-template-columns:220px minmax(0,1fr);max-width:1560px;margin:auto}
nav{position:sticky;top:0;height:100vh;background:#fbfcfd;border-right:1px solid var(--line);padding:28px 19px}
nav strong{display:block;margin-bottom:24px}nav small{display:block;color:var(--muted);font-weight:400}
nav a{display:block;padding:8px 10px;color:#344054;text-decoration:none;border-radius:7px}nav a:hover{background:#edf1f6}
main{min-width:0;padding:32px 36px 70px}h1{font-size:31px;margin:11px 0 3px}h2{margin:0 0 17px;font-size:22px}h3{margin:0 0 8px}
.prototype{display:inline-block;color:#6d28d9;background:#f3edff;border:1px solid #ded0ff;border-radius:99px;padding:4px 10px;font-size:12px;font-weight:700}
.subtitle,.section-lead,.scope,.foot,.empty{color:var(--muted)}.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:16px}.chip{background:white;border:1px solid var(--line);border-radius:99px;padding:5px 10px;font-size:12px}
.notice{margin-top:18px;padding:12px 14px;border-left:4px solid #a15c00;background:#fff7e6;color:#694100;border-radius:6px}
.metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:13px;margin-top:20px}
.metric,.section,.panel{background:var(--paper);border:1px solid var(--line);border-radius:11px}.metric,.panel{padding:16px}
.metric .label{color:var(--muted);font-size:13px}.metric .value{font-size:24px;font-weight:750;margin-top:6px}.metric .foot{font-size:12px;margin-top:3px}.metric .complete{color:#16803b}
.section{margin-top:27px;padding:21px}.section-lead{margin:-8px 0 18px;font-size:14px}
.diagnosis-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:11px}
.diagnosis-card{border:1px solid var(--line);border-left:5px solid #64748b;border-radius:8px;padding:13px;background:#f8fafc}
.diagnosis-card.detected{border-left-color:#dc2626;background:#fff2f2}.diagnosis-card.not_detected{border-left-color:#16a34a;background:#f0fdf4}
.diagnosis-head{display:flex;justify-content:space-between;gap:10px}.status-tag{font-size:11px;font-weight:700;border-radius:99px;padding:3px 8px;background:#e8ecf1;white-space:nowrap}
.detected .status-tag{color:#c62828;background:#ffdfdf}.not_detected .status-tag{color:#16803b;background:#ddf5e5}
.diagnosis-card p{margin:5px 0 0}.diagnosis-scope{font:12px ui-monospace,monospace;overflow-wrap:anywhere}
details{margin-top:12px;border:1px solid var(--line);border-radius:8px;background:#f7f8fa}summary{cursor:pointer;padding:12px 14px;font-weight:700}details .diagnosis-grid{padding:0 14px 14px}
.result-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.wide{grid-column:1/-1}.panel>p{color:var(--muted);font-size:13px}
.key-value{display:grid;grid-template-columns:1fr auto;padding:7px 0;border-bottom:1px solid #edf0f4}.key-value span{color:var(--muted)}
.bar-row{display:grid;grid-template-columns:130px minmax(90px,1fr) 86px;gap:9px;align-items:center;margin:11px 0;font-size:13px}.bar-track{height:10px;background:#edf0f4;border-radius:99px;overflow:hidden}.bar{height:100%;background:#2563eb;border-radius:99px}.bar.limit{background:#c62828}.bar.hotspot{background:#7c3aed}.bar-value{text-align:right;font-variant-numeric:tabular-nums}
.periodic-block+.periodic-block{border-top:1px solid var(--line);margin-top:15px;padding-top:10px}.memory-grid{display:grid;gap:14px}
.table-wrap{overflow:auto}table{width:100%;border-collapse:collapse;font-size:13px}th,td{padding:8px 9px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}th{background:#f6f8fa;color:#475467;position:sticky;top:0}
.inline-detail{margin-top:15px}.raw-table{margin:10px 0 22px}.raw-table h4{margin:0 0 8px}.audit-group{background:white}.audit-body{padding:0 14px 14px}.audit-body .raw-table:last-child{margin-bottom:0}
.timeline{padding:0 14px 14px}.timeline-row{display:grid;grid-template-columns:minmax(240px,1fr) 3fr;gap:10px;align-items:center;margin:9px 0;font-size:12px}.timeline-track{height:17px;background:#e5e7eb;border-radius:4px;position:relative;overflow:hidden}.timeline-bar{height:100%;background:#2563eb;position:absolute}
code{font-family:ui-monospace,Consolas,monospace;font-size:12px}.footer{font-size:12px;color:var(--muted);margin-top:20px}
@media(max-width:980px){.shell{display:block}nav{display:none}main{padding:24px 18px 50px}.metrics,.result-grid{grid-template-columns:1fr 1fr}}
@media(max-width:620px){.metrics,.result-grid{grid-template-columns:1fr}.timeline-row{grid-template-columns:1fr}.wide{grid-column:auto}}
'''


def render_html_document(view: ReportViewModel) -> str:
    if view.schema_version == RUNTIME_RESULT_SCHEMA_VERSION:
        from .html_runtime import render_runtime_html_document

        return render_runtime_html_document(view)
    digest = escape(view.report_digest or '无')
    return f'''<!doctype html>
<html lang='zh-CN'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'>
<meta http-equiv='Content-Security-Policy' content='default-src &#39;none&#39;; style-src &#39;unsafe-inline&#39;; img-src data:'>
<title>TileSight for TileLang 性能分析报告</title><style>{_STYLE}</style></head>
<body><div class='shell'>
<nav><strong>TileSight for TileLang<small>性能分析报告</small></strong>
<a href='#overview'>报告概览</a><a href='#findings'>性能问题</a>
<a href='#results'>性能分析结果</a><a href='#program'>程序结构</a>
<a href='#audit'>审计附录</a></nav>
<main>{_overview(view)}{_diagnoses(view)}{_results(view)}{_program(view)}{_audit(view)}
<p class='footer'>报告摘要：<code>{digest}</code>。页面由已经校验的 JSON 报告生成，不重新分析 kernel。</p>
</main></div></body></html>'''


__all__ = ['render_html_document']
