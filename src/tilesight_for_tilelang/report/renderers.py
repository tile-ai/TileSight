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
from pathlib import Path
from typing import Any

from .io import atomic_write_bytes, canonical_json
from tilesight_for_tilelang.contracts.errors import ARTIFACT_INVALID
from .html import render_html_document
from .view import ReportTable, _validated_payload, build_report_view_model


class ReportRenderError(RuntimeError):
    def __init__(self, message: str, *, boundary: str) -> None:
        super().__init__(message)
        self.code = ARTIFACT_INVALID
        self.boundary = boundary


@contextmanager
def _exclusive_target_lock(destination: Path, *, boundary: str):
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.with_name(f'.{destination.name}.lock')
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise ReportRenderError(
            f'another writer owns the report target: {destination}',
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
        return ''
    if type(value) is bool:
        return 'true' if value else 'false'
    if isinstance(value, (tuple, list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return str(value)


def _safe_csv_cell(value: Any) -> str:
    text = _cell(value)
    if isinstance(value, str) and text.startswith(('=', '+', '-', '@', '\t', '\r')):
        return "'" + text
    return text


def _csv_bytes(table: ReportTable) -> bytes:
    stream = io.StringIO(newline='')
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(table.columns)
    writer.writerows(tuple(_safe_csv_cell(value) for value in row) for row in table.rows)
    return stream.getvalue().encode('utf-8-sig')


def _publish_directory(staging: Path, destination: Path, *, overwrite: bool) -> None:
    backup = destination.with_name(f'.{destination.name}.backup')
    if backup.exists():
        raise ReportRenderError(
            f'stale report backup exists: {backup}', boundary='report.tables'
        )
    moved_old = False
    try:
        if destination.exists():
            if not overwrite:
                raise ReportRenderError(
                    f'report directory already exists: {destination}',
                    boundary='report.tables',
                )
            if not destination.is_dir():
                raise ReportRenderError(
                    f'table target is not a directory: {destination}',
                    boundary='report.tables',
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
    value: Any, directory: str | Path, *, overwrite: bool = False, thresholds=None
) -> Path:
    """Write deterministic CSV tables plus canonical JSON and an index."""

    payload = _validated_payload(value)
    view = build_report_view_model(payload, thresholds=thresholds)
    destination = Path(directory).expanduser().resolve()
    with _exclusive_target_lock(destination, boundary='report.tables'):
        staging = Path(
            tempfile.mkdtemp(
                prefix=f'.{destination.name}.staging-', dir=destination.parent
            )
        )
        try:
            files: dict[str, bytes] = {
                'report.json': canonical_json(payload).encode('utf-8'),
                **{f'{table.name}.csv': _csv_bytes(table) for table in view.tables},
            }
            tables_by_name = {f'{table.name}.csv': table for table in view.tables}
            index = {
                'schema': 'tilesight-for-tilelang-report-tables/1',
                'report_schema': view.schema_version,
                'report_digest': view.report_digest,
                'files': [
                    {
                        'name': name,
                        'sha256': sha256(data).hexdigest(),
                        'rows': (
                            None
                            if name == 'report.json'
                            else len(tables_by_name[name].rows)
                        ),
                        'columns': (
                            None
                            if name == 'report.json'
                            else list(tables_by_name[name].columns)
                        ),
                    }
                    for name, data in sorted(files.items())
                ],
            }
            files['index.json'] = canonical_json(index).encode('utf-8')
            for name, data in files.items():
                (staging / name).write_bytes(data)
            _publish_directory(staging, destination, overwrite=overwrite)
        except ReportRenderError:
            raise
        except Exception as error:
            raise ReportRenderError(str(error), boundary='report.tables') from error
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    return destination


def render_report_html(
    value: Any, path: str | Path, *, overwrite: bool = False, thresholds=None
) -> Path:
    """Write one escaped, offline HTML file from the shared view model."""

    payload = _validated_payload(value)
    view = build_report_view_model(payload, thresholds=thresholds)
    destination = Path(path).expanduser().resolve()
    with _exclusive_target_lock(destination, boundary='report.html'):
        if payload['schema_version'] == 'tilesight-tilelang-source-profile/v1':
            from .summary import render_source_summary
            from .analysis import build_analysis
            html = render_source_summary(payload, analysis=build_analysis(payload, thresholds=thresholds))
        else:
            html = render_html_document(view)
        if destination.exists() and not overwrite:
            raise ReportRenderError(
                f'HTML report already exists: {destination}', boundary='report.html'
            )
        if destination.exists() and destination.is_dir():
            raise ReportRenderError(
                f'HTML target is a directory: {destination}', boundary='report.html'
            )
        try:
            atomic_write_bytes(destination, html.encode('utf-8'))
        except Exception as error:
            raise ReportRenderError(str(error), boundary='report.html') from error
    return destination


__all__ = ['ReportRenderError', 'render_report_html', 'render_report_tables']
