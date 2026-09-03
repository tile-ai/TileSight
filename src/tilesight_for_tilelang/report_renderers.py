"""Safe CSV-directory and standalone-HTML renderers for model reports."""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from hashlib import sha256
from html import escape
from pathlib import Path
from typing import Any

from .cli_contracts import atomic_write_bytes, canonical_json
from .errors import ARTIFACT_INVALID
from .report_view import (
    ReportTable,
    ReportViewModel,
    _validated_payload,
    build_report_view_model,
)


class ReportRenderError(RuntimeError):
    def __init__(self, message: str, *, boundary: str) -> None:
        super().__init__(message)
        self.code = ARTIFACT_INVALID
        self.boundary = boundary


@contextmanager
def _exclusive_target_lock(destination: Path, *, boundary: str):
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.with_name(f".{destination.name}.lock")
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise ReportRenderError(
            f"another writer owns the report target: {destination}",
            boundary=boundary,
        ) from error
    os.close(descriptor)
    try:
        yield
    finally:
        try:
            lock.unlink()
        except FileNotFoundError:
            pass


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if type(value) is bool:
        return "true" if value else "false"
    if isinstance(value, (tuple, list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return str(value)


def _safe_csv_cell(value: Any) -> str:
    text = _cell(value)
    if isinstance(value, str) and text.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + text
    return text


def _csv_bytes(table: ReportTable) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(table.columns)
    writer.writerows(tuple(_safe_csv_cell(value) for value in row) for row in table.rows)
    return stream.getvalue().encode("utf-8-sig")


def _publish_directory(staging: Path, destination: Path, *, overwrite: bool) -> None:
    backup = destination.with_name(f".{destination.name}.backup")
    if backup.exists():
        raise ReportRenderError(
            f"stale report backup exists: {backup}", boundary="report.tables"
        )
    moved_old = False
    try:
        if destination.exists():
            if not overwrite:
                raise ReportRenderError(
                    f"report directory already exists: {destination}",
                    boundary="report.tables",
                )
            if not destination.is_dir():
                raise ReportRenderError(
                    f"table target is not a directory: {destination}",
                    boundary="report.tables",
                )
            os.replace(destination, backup)
            moved_old = True
        os.replace(staging, destination)
        if moved_old:
            shutil.rmtree(backup)
    except Exception:
        if moved_old and not destination.exists() and backup.exists():
            os.replace(backup, destination)
        raise


def render_report_tables(
    value: Any, directory: str | Path, *, overwrite: bool = False
) -> Path:
    """Write deterministic CSV tables plus canonical JSON and an index."""

    payload = _validated_payload(value)
    view = build_report_view_model(payload)
    destination = Path(directory).expanduser().resolve()
    with _exclusive_target_lock(destination, boundary="report.tables"):
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{destination.name}.staging-", dir=destination.parent
            )
        )
        try:
            files: dict[str, bytes] = {
                "report.json": canonical_json(payload).encode("utf-8"),
                **{f"{table.name}.csv": _csv_bytes(table) for table in view.tables},
            }
            tables_by_name = {
                f"{table.name}.csv": table for table in view.tables
            }
            index = {
                "schema": "tilesight-for-tilelang-report-tables/1",
                "report_schema": view.schema_version,
                "report_digest": view.report_digest,
                "files": [
                    {
                        "name": name,
                        "sha256": sha256(data).hexdigest(),
                        "rows": (
                            None
                            if name == "report.json"
                            else len(tables_by_name[name].rows)
                        ),
                        "columns": (
                            None
                            if name == "report.json"
                            else list(tables_by_name[name].columns)
                        ),
                    }
                    for name, data in sorted(files.items())
                ],
            }
            files["index.json"] = canonical_json(index).encode("utf-8")
            for name, data in files.items():
                (staging / name).write_bytes(data)
            _publish_directory(staging, destination, overwrite=overwrite)
        except ReportRenderError:
            raise
        except Exception as error:
            raise ReportRenderError(str(error), boundary="report.tables") from error
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    return destination


def _html_table(table: ReportTable) -> str:
    heading = "".join(f"<th scope=\"col\">{escape(name)}</th>" for name in table.columns)
    rows = "".join(
        "<tr>" + "".join(f"<td>{escape(_cell(value))}</td>" for value in row) + "</tr>"
        for row in table.rows
    )
    if not rows:
        rows = f'<tr><td colspan="{len(table.columns)}" class="empty">无数据</td></tr>'
    return (
        f'<section><h2>{escape(table.name.replace("_", " ").title())}</h2>'
        f'<div class="table-wrap"><table><thead><tr>{heading}</tr></thead>'
        f"<tbody>{rows}</tbody></table></div></section>"
    )


def _timeline(view: ReportViewModel) -> str:
    if not view.timeline:
        return '<section><h2>流水时间线</h2><p class="empty">没有可绘制的周期调度时间线。</p></section>'
    rows = []
    for item in view.timeline:
        left = 100.0 * (item.start_s % item.period_s) / item.period_s
        width = min(100.0, 100.0 * item.duration_s / item.period_s)
        label = f"{item.request_id} / {item.region_id} / {item.phase_id}"
        resource_rows = []
        for service in item.resources:
            service_left = (
                100.0
                * ((item.start_s + service.offset_s) % item.period_s)
                / item.period_s
            )
            service_width = min(
                100.0, 100.0 * service.service_time_s / item.period_s
            )
            resource_rows.append(
                '<div class="timeline-resource-row">'
                f'<div class="timeline-resource-name">{escape(service.resource)}</div>'
                '<div class="timeline-track">'
                f'<div class="timeline-resource-bar" style="left:{service_left:.6f}%;'
                f'width:{service_width:.6f}%" title="{escape(service.resource)}"></div>'
                "</div></div>"
            )
        rows.append(
            '<div class="timeline-row">'
            f'<div class="timeline-label">{escape(label)}</div>'
            '<div class="timeline-track">'
            f'<div class="timeline-bar" style="left:{left:.6f}%;width:{width:.6f}%" '
            f'title="{escape(label)}"></div></div>'
            "</div>"
            f'<div class="timeline-resources">{"".join(resource_rows)}</div>'
        )
    return "<section><h2>流水时间线</h2>" + "".join(rows) + "</section>"


def _diagnosis_cards(view: ReportViewModel) -> str:
    table = next((item for item in view.tables if item.name == "diagnoses"), None)
    if table is None or not table.rows:
        return '<section><h2>性能问题</h2><p class="empty">没有诊断结果。</p></section>'
    positions = {name: index for index, name in enumerate(table.columns)}
    cards = []
    for row in table.rows:
        status = _cell(row[positions["status"]])
        severity = _cell(row[positions["severity"]])
        cards.append(
            f'<article class="diagnosis-card {escape(severity)}">'
            f'<h3>{escape(_cell(row[positions["kind"]]))}</h3>'
            f'<p class="diagnosis-status">{escape(status)}</p>'
            f'<p>{escape(_cell(row[positions["summary"]]))}</p>'
            "</article>"
        )
    return '<section><h2>性能问题</h2><div class="diagnosis-grid">' + "".join(cards) + "</div></section>"


def render_report_html(
    value: Any, path: str | Path, *, overwrite: bool = False
) -> Path:
    """Write one escaped, offline HTML file from the shared view model."""

    payload = _validated_payload(value)
    view = build_report_view_model(payload)
    destination = Path(path).expanduser().resolve()
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:">
<title>TileSight for TileLang 性能报告</title>
<style>
:root{{--ink:#17202a;--muted:#667085;--line:#d0d5dd;--paper:#fff;--accent:#2563eb}}
*{{box-sizing:border-box}} body{{font-family:system-ui,sans-serif;color:var(--ink);margin:0;background:#f5f7fa}}
main{{max-width:1440px;margin:auto;padding:24px}} h1{{margin-bottom:4px}} h2{{margin-top:32px}}
.meta{{color:var(--muted)}} section{{background:var(--paper);padding:18px;margin:16px 0;border:1px solid var(--line);border-radius:10px}}
.table-wrap{{overflow:auto}} table{{border-collapse:collapse;width:100%;font-size:13px}} th,td{{border-bottom:1px solid var(--line);padding:7px;text-align:left;vertical-align:top;white-space:nowrap}}
th{{position:sticky;top:0;background:#eef2ff}} .empty{{color:var(--muted)}}
.diagnosis-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px}}
.diagnosis-card{{border:1px solid var(--line);border-left:5px solid #64748b;border-radius:7px;padding:12px}}
.diagnosis-card.warning{{border-left-color:#d97706}} .diagnosis-card.critical{{border-left-color:#dc2626}}
.diagnosis-card h3{{margin:0 0 6px}} .diagnosis-status{{font-weight:700;color:var(--muted)}}
.timeline-row{{display:grid;grid-template-columns:minmax(220px,1fr) 3fr;gap:10px;align-items:center;margin:8px 0;font-size:12px}}
.timeline-track{{height:18px;background:#e5e7eb;border-radius:4px;position:relative;overflow:hidden}} .timeline-bar{{height:100%;background:var(--accent);position:absolute}}
.timeline-resources{{margin:0 0 14px 230px}} .timeline-resource-row{{display:grid;grid-template-columns:160px 1fr;gap:10px;margin:3px 0;font-size:11px}} .timeline-resource-bar{{height:100%;background:#16a34a;position:absolute}}
@media print{{body{{background:white}} section{{break-inside:avoid;border-color:#aaa}}}}
</style></head><body><main>
<h1>TileSight for TileLang 性能报告</h1>
<p class="meta">状态：{escape(view.overall_status)}　格式：{escape(view.schema_version)}　报告摘要：{escape(view.report_digest or "无")}</p>
{_diagnosis_cards(view)}
{_timeline(view)}
{''.join(_html_table(table) for table in view.tables)}
</main></body></html>"""
    with _exclusive_target_lock(destination, boundary="report.html"):
        if destination.exists() and not overwrite:
            raise ReportRenderError(
                f"HTML report already exists: {destination}", boundary="report.html"
            )
        if destination.exists() and destination.is_dir():
            raise ReportRenderError(
                f"HTML target is a directory: {destination}", boundary="report.html"
            )
        try:
            atomic_write_bytes(destination, html.encode("utf-8"))
        except Exception as error:
            raise ReportRenderError(str(error), boundary="report.html") from error
    return destination


__all__ = ["ReportRenderError", "render_report_html", "render_report_tables"]
