"""Report consumers use frozen data without importing model machinery."""
from __future__ import annotations

import ast
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_report_import_edges_stay_inside_data_and_presentation():
    directory = ROOT / "src/tilesight_for_tilelang/report"
    for path in directory.rglob("*.py"):
        relative = path.relative_to(ROOT / "src").with_suffix("")
        package = ".".join(relative.parts[:-1])
        if path.name == "__init__.py":
            package = ".".join(relative.parts[:-1])
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                name = "." * node.level + (node.module or "")
                names = [importlib.util.resolve_name(name, package) if node.level else name]
            for name in names:
                if name.startswith("tilesight_for_tilelang"):
                    assert name.startswith(("tilesight_for_tilelang.contracts.", "tilesight_for_tilelang.report.")), (path, name)


def test_cold_report_files_preserve_frozen_inputs_without_model_imports():
    script = r'''
import hashlib, json, sys, tempfile
from dataclasses import asdict
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root / "src"))
from tilesight_for_tilelang.report import build_report_view_model, render_report_html, render_report_tables
fixtures = root / "tests/fixtures/refactor"
payloads = json.loads((fixtures / "source-reports.json").read_text(encoding="utf-8"))
def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()).hexdigest()
with tempfile.TemporaryDirectory(prefix="refactor-report-") as scratch:
    for name, payload in payloads.items():
        view = build_report_view_model(payload)
        # The Perfetto-first redesign intentionally changes presentation bytes.
        # Frozen input data, numerical evidence, determinism and import isolation remain contracts.
        assert digest(asdict(view)) == digest(asdict(build_report_view_model(payload))), name
        assert view.report_digest == digest(payload), name
        html = render_report_html(payload, Path(scratch) / (name + ".html"))
        duplicate = render_report_html(payload, Path(scratch) / (name + "-copy.html"))
        assert html.read_bytes() == duplicate.read_bytes(), name
        directory = render_report_tables(payload, Path(scratch) / name)
        duplicate = render_report_tables(payload, Path(scratch) / (name + "-copy"))
        assert {p.name:p.read_bytes() for p in directory.glob("*.csv")} == {p.name:p.read_bytes() for p in duplicate.glob("*.csv")}, name
        rows = next(t.rows for t in view.tables if t.name == 'phase_timings')
        assert [(r[0], r[1], r[3], r[4]) for r in rows] == [(p['source_phase_id'], p['occurrence_id'], p['latency_s'], p['resources']) for p in payload.get('tilesight_native_latency', {}).get('phase_timings', [])], name
        assert json.loads((directory / "report.json").read_text(encoding="utf-8")) == payload
for name in sys.modules:
    assert not name.startswith(("tilesight_for_tilelang.model", "tilesight_for_tilelang.source_profile", "tilesight_for_tilelang.cli", "tilelang", "tvm", "tilesight.", "torch")), name
print("five views, HTML files and CSV sets match; model imports absent")
'''
    result = subprocess.run([sys.executable, "-X", "utf8", "-c", script, str(ROOT)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_source_profile_contract_tracks_producer_root_fields():
    from tilesight_for_tilelang.contracts.results.source import SourceProfilePayload

    module = ast.parse((ROOT / "src/tilesight_for_tilelang/model/api.py").read_text(encoding="utf-8"))
    profile = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "SourceTileSightProfile")
    payload = next(node for node in profile.body if isinstance(node, ast.FunctionDef) and node.name == "payload")
    returned = next(node.value for node in payload.body if isinstance(node, ast.Return))
    assert isinstance(returned, ast.Dict)
    assert {key.value for key in returned.keys} == set(SourceProfilePayload.__annotations__)
