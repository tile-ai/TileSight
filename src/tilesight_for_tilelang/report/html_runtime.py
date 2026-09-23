"""Runtime-only wording over the same escaped report tables and CSS."""
from __future__ import annotations

from html import escape

from tilesight_for_tilelang.contracts.report import ReportViewModel
from .html import _STYLE, _raw_table


def render_runtime_html_document(view: ReportViewModel) -> str:
    status = escape(view.overall_status)
    digest = escape(view.report_digest or "None")
    notice = (
        "Previously captured evidence is shown below. This page neither executes the kernel nor provides model predictions."
        if view.overall_status == "complete"
        else "This result contains no completed measurements to report; empty samples do not indicate zero duration."
    )
    tables = "".join(_raw_table(table) for table in view.tables)
    return f'''<!doctype html>
<html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'>
<meta http-equiv='Content-Security-Policy' content='default-src &#39;none&#39;; style-src &#39;unsafe-inline&#39;; img-src data:'>
<title>TileSight for TileLang Measured evidence</title><style>{_STYLE}</style></head>
<body><main><h1>Measured evidence</h1><p>Status: <strong>{status}</strong></p>
<p class='notice'>{notice}</p><section class='section'>{tables}</section>
<p class='footer'>Report digest: <code>{digest}</code>. Durations are in seconds; no phase timeline is inferred from duration samples.</p>
</main></body></html>'''
