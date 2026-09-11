"""Runtime-only wording over the same escaped report tables and CSS."""
from __future__ import annotations

from html import escape

from tilesight_for_tilelang.contracts.report import ReportViewModel
from .html import _STYLE, _raw_table


def render_runtime_html_document(view: ReportViewModel) -> str:
    status = escape(view.overall_status)
    digest = escape(view.report_digest or "无")
    notice = (
        "以下为已有采集证据；本页面没有运行 kernel，也不提供模型预测。"
        if view.overall_status == "complete"
        else "本结果没有可报告的完成测量；空样本不表示零耗时。"
    )
    tables = "".join(_raw_table(table) for table in view.tables)
    return f'''<!doctype html>
<html lang='zh-CN'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'>
<meta http-equiv='Content-Security-Policy' content='default-src &#39;none&#39;; style-src &#39;unsafe-inline&#39;; img-src data:'>
<title>TileSight for TileLang 实测证据</title><style>{_STYLE}</style></head>
<body><main><h1>实测证据</h1><p>状态：<strong>{status}</strong></p>
<p class='notice'>{notice}</p><section class='section'>{tables}</section>
<p class='footer'>报告摘要：<code>{digest}</code>。时间单位为秒；未从持续时间样本推造 phase 时间线。</p>
</main></body></html>'''
