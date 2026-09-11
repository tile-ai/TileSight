"""M4 mechanical rendering relocation and explicit legacy-input facades."""
import ast
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2] / "src" / "tilesight_for_tilelang"


def definition(text, name):
    node = next(n for n in ast.parse(text).body if getattr(n, "name", None) == name)
    start = min([node.lineno, *[d.lineno for d in getattr(node, "decorator_list", ())]]) - 1
    return "".join(text.splitlines(keepends=True)[start:node.end_lineno])


def remove(text, names):
    lines = text.splitlines(keepends=True)
    nodes = [n for n in ast.parse(text).body if getattr(n, "name", None) in names]
    for node in reversed(nodes):
        start = min([node.lineno, *[d.lineno for d in getattr(node, "decorator_list", ())]]) - 1
        del lines[start:node.end_lineno]
    return "".join(lines)


def write(path, text):
    target = ROOT / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text.rstrip() + "\n", encoding="utf-8")


if (ROOT / "report/view.py").exists():
    raise SystemExit("refuse to replay M4 over an existing report implementation")
view = (ROOT / "report_view.py").read_text(encoding="utf-8")
legacy_normalize = definition(view, "_validated_payload")
view = remove(view, {"_validated_payload"})
view = view.replace("from .contracts.report", "from tilesight_for_tilelang.contracts.report")
view = view.replace("from .public_contracts import AdapterProfileReport", "from tilesight_for_tilelang.contracts.results.profile import AdapterProfileReport")
view = view.replace("from .report_validation import require_valid_report, require_valid_report_payload", "from tilesight_for_tilelang.contracts.results.validation import require_structural_report, require_structural_report_payload\nfrom tilesight_for_tilelang.contracts.results.source import SOURCE_PROFILE_SCHEMA_VERSION, validate_source_report_payload")
view = view.replace("from .source_report_view import", "from .adapters.source import")
view += '''\n\ndef _validated_payload(value: Any) -> dict[str, Any]:
    """Validate report data only; never import or execute a model."""
    if isinstance(value, dict) and value.get('schema_version') == SOURCE_PROFILE_SCHEMA_VERSION:
        return validate_source_report_payload(value)
    if type(value) is AdapterProfileReport:
        return require_structural_report(value)
    return require_structural_report_payload(value)
'''
write("report/view.py", view)
write("report_view.py", '''"""Legacy input compatibility over the data-only report package."""
from typing import Any
from .contracts.results.profile import AdapterProfileReport
from .model.validation.profile import require_valid_report, require_valid_report_payload
from .report import view as _view
from .report.view import ReportTable, ReportViewModel, TimelineEntry, TimelineResourceLane

''' + legacy_normalize + '''

def build_report_view_model(value: Any) -> ReportViewModel:
    return _view.build_report_view_model(_validated_payload(value))

def __getattr__(name):
    return getattr(_view, name)

__all__ = _view.__all__
''')

source = (ROOT / "source_report_view.py").read_text(encoding="utf-8")
source = source.replace("from .contracts.results.source", "from tilesight_for_tilelang.contracts.results.source")
source = source.replace("from .report_view import", "from ..view import")
write("report/adapters/source.py", source)
write("report/adapters/__init__.py", '"""Data-to-view adapters; no model execution."""')

html = (ROOT / "report_html.py").read_text(encoding="utf-8")
html = html.replace("from .report_view import", "from tilesight_for_tilelang.contracts.report import")
write("report/html.py", html)

cli = (ROOT / "cli_contracts.py").read_text(encoding="utf-8")
document_json = definition(cli, "canonical_json").replace("def canonical_json(", "def canonical_document_json(")
write("contracts/codec/documents.py", '"""Pretty document JSON, distinct from compact digest JSON."""\nfrom typing import Any\nimport json\n\n' + document_json)
io = '"""Atomic report/document publication independent of CLI control."""\nfrom __future__ import annotations\nimport os\nimport tempfile\nfrom pathlib import Path\nfrom typing import Any\nfrom tilesight_for_tilelang.contracts.codec.documents import canonical_document_json as canonical_json\n\n'
io += definition(cli, "atomic_write_json") + "\n\n" + definition(cli, "atomic_write_bytes")
write("report/io.py", io)
cli = remove(cli, {"canonical_json", "atomic_write_json", "atomic_write_bytes"})
cli = cli.replace("from .errors import FALLBACK_ERROR_CODES", "from .errors import FALLBACK_ERROR_CODES\nfrom .contracts.codec.documents import canonical_document_json as canonical_json\nfrom .report.io import atomic_write_json, atomic_write_bytes")
write("cli_contracts.py", cli)

renderers = (ROOT / "report_renderers.py").read_text(encoding="utf-8")
renderers = renderers.replace("from .cli_contracts import", "from .io import")
renderers = renderers.replace("from .errors import", "from tilesight_for_tilelang.contracts.errors import")
renderers = renderers.replace("from .report_html import", "from .html import")
renderers = renderers.replace("from .report_view import", "from .view import")
write("report/renderers.py", renderers)
write("report_renderers.py", '''"""Legacy object/strict-artifact inputs, delegating all rendering to report."""
from pathlib import Path
from typing import Any
from .report import renderers as _renderers
from .report.renderers import ReportRenderError

def render_report_tables(value: Any, directory: str | Path, *, overwrite: bool = False) -> Path:
    from .report_view import _validated_payload
    return _renderers.render_report_tables(_validated_payload(value), directory, overwrite=overwrite)

def render_report_html(value: Any, path: str | Path, *, overwrite: bool = False) -> Path:
    from .report_view import _validated_payload
    return _renderers.render_report_html(_validated_payload(value), path, overwrite=overwrite)

def __getattr__(name):
    return getattr(_renderers, name)

__all__ = _renderers.__all__
''')

terminal = (ROOT / "cli_render.py").read_text(encoding="utf-8")
terminal = terminal.replace("from .cli_contracts import canonical_json", "from tilesight_for_tilelang.contracts.codec.documents import canonical_document_json as canonical_json")
write("report/terminal.py", terminal)
for old, new in (("source_report_view", "report.adapters.source"), ("report_html", "report.html"), ("cli_render", "report.terminal")):
    write(old + ".py", '"""Compatibility alias for ' + new + '."""\nfrom importlib import import_module\nimport sys\nsys.modules[__name__] = import_module("tilesight_for_tilelang.' + new + '")')
write("report/__init__.py", '''"""Data-only tables, HTML and CSV; pass profile.payload(), not a live model."""
from .view import build_report_view_model
from .renderers import ReportRenderError, render_report_html, render_report_tables
__all__ = ["build_report_view_model", "ReportRenderError", "render_report_html", "render_report_tables"]
''')
