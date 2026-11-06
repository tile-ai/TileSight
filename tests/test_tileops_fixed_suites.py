import dataclasses
import json
import sys
from types import SimpleNamespace as NS

import pytest

from tools.tileops_cases import background, core, fixture_values, run
from tools.tileops_cases.suite_registry import suite_root


def test_fixed_catalogs_are_separate_and_original_baseline_is_intact():
    old, old_snapshot = core.load_suite()
    new, new_snapshot = core.load_suite(suite_root('tileops-v0.1.0'))
    assert len(old['cases']) == 273
    assert old_snapshot['commit'] == 'ec7637d9bc886aceb861a4c99782ac9b42c614cf'
    assert new_snapshot['commit'] == 'f7e03a75943550060729167a54f8bfe2f9f242d3'
    assert len(new['cases']) >= 4
    assert new['catalog_scope'] == 'fixed_release_inventory_with_explicit_cases_and_visible_pending_configuration'


def test_worker_carries_selected_suite(tmp_path, monkeypatch):
    observed = []
    def process(command, **kwargs):
        observed.append(command)
        attempt = command[command.index('--attempt') + 1]
        (tmp_path / 'result.json').write_text(json.dumps(dict(
            attempt=attempt, case_id='probe', status='complete', suite='tileops-v0.1.0')))
    monkeypatch.setattr(run.subprocess, 'run', process)
    result = run.run_isolated('probe', tmp_path, None, 20, model_route='staged', suite_name='tileops-v0.1.0')
    assert observed[0][observed[0].index('--suite') + 1] == 'tileops-v0.1.0'
    assert result['suite'] == 'tileops-v0.1.0'


def test_provenance_fingerprints_selected_catalog():
    args = NS(suite='tileops-v0.1.0', tilesight_source_root=None,
              jobs=1, timeout=20, case=None)
    data = background.provenance(args)
    assert data['tileops_commit'] == 'f7e03a75943550060729167a54f8bfe2f9f242d3'
    assert 'tools/tileops_cases/suites/tileops-v0.1.0/cases.yaml' in data['file_sha256']
    assert 'tools/tileops_cases/cases.yaml' not in data['file_sha256']
    assert 'tools/tileops_cases/core.py' in data['file_sha256']
    for name in ('kernels.yaml', 'environment.yaml'):
        assert 'tools/tileops_cases/suites/tileops-v0.1.0/' + name in data['file_sha256']


def test_old_deferrals_do_not_leak_into_new_catalog(tmp_path, monkeypatch):
    cid = next(iter(run.DEFERRED_FULL_SCAN_CASES))
    monkeypatch.setattr(run, 'load_suite', lambda root: (
        {'cases': [dict(id=cid, op='Probe', kernel=dict(symbol='probe'))]}, {}))
    monkeypatch.setattr(run, 'run_isolated', lambda *args: dict(
        case_id=cid, status='complete', estimate_us=1))
    args = NS(suite='tileops-v0.1.0', output=tmp_path, case=None,
              jobs=1, timeout=20, tilesight_source_root=None)
    assert run.coverage(args) == 0
    data = json.loads((tmp_path / 'coverage.json').read_text())
    assert data['total_cases'] == 1
    assert data['deferred_cases'] == []


def test_snapshot_import_mixing_is_rejected(monkeypatch):
    old_file = core.ROOT / 'sources/src/tileops/__init__.py'
    monkeypatch.setitem(sys.modules, 'tileops', NS(__file__=str(old_file)))
    with pytest.raises(RuntimeError, match='another TileOps'):
        core.prepare_imports(suite_root('tileops-v0.1.0'))


def test_nested_record_binding_uses_the_selected_snapshot(monkeypatch):
    @dataclasses.dataclass
    class Record:
        value: object
    selected = suite_root('tileops-v0.1.0')
    roots = []
    def resolve(spec, root):
        roots.append(root)
        return Record
    monkeypatch.setattr(core, 'resolve_symbol', resolve)
    value = fixture_values.original_record(dict(fields=dict(
        value={'record': dict(fields=dict(value=3))})), root=selected)
    assert value == Record(Record(3))
    assert roots == [selected, selected]
