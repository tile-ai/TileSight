"""Current suite integrity contracts using one temporary source file; no GPU."""
from __future__ import annotations

import hashlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tools.tileops_cases import batch, core, run


@pytest.fixture
def small_suite(tmp_path):
    source = tmp_path / 'sources'
    source.mkdir()
    code = b'def kernel(): pass\ndef builder(): pass\n'
    (source / 'kernel.py').write_bytes(code)
    snapshot = {
        'schema_version': 'tileops-source-snapshot/v1', 'id': 'tiny',
        'commit': 'frozen-tileops', 'source_root': 'sources',
        'files': {'kernel.py': hashlib.sha256(code).hexdigest()},
    }
    case = {
        'id': 'tiny-case', 'op': 'TinyOp', 'selection': 'explicit_test',
        'target': {'architecture': 'sm_90a'}, 'applicability': 'test',
        'kernel': {'path': 'kernel.py', 'symbol': 'kernel'},
        'builder': {'path': 'kernel.py', 'symbol': 'builder', 'form': 'jit',
                    'arguments': {}, 'tir_arguments': {'block': 4}},
        'inputs': [], 'runtime_scalars': {'n': 4, 'm': 2},
        'input_values': {'n': 4, 'm': 2},
        'input_value_sources': {'n': {'kind': 'scalar'}, 'm': {'kind': 'scalar'}},
    }
    suite = {'schema_version': 'tileops-explicit-cases/v1',
             'snapshot': 'tiny', 'cases': [case]}
    (tmp_path / 'snapshot.json').write_text(json.dumps(snapshot), encoding='utf-8')
    # JSON is a YAML subset, so exercise the real suite loader without a writer helper.
    (tmp_path / 'cases.yaml').write_text(json.dumps(suite), encoding='utf-8')
    (tmp_path / 'tool.py').write_text('TOOL = 1\n', encoding='utf-8')
    assert core.load_suite(tmp_path) == (suite, snapshot)
    return tmp_path, suite, snapshot


@pytest.mark.parametrize('change', ['missing', 'added', 'bytes'])
def test_snapshot_rejects_file_set_and_byte_changes(small_suite, change):
    root, _, snapshot = small_suite
    assert core.verify_snapshot(root) == snapshot
    source = root / 'sources' / 'kernel.py'
    if change == 'missing':
        source.unlink()
    elif change == 'added':
        (source.parent / 'extra.py').write_bytes(b'extra')
    else:
        source.write_bytes(source.read_bytes() + b'# changed\n')
    message = 'snapshot bytes changed' if change == 'bytes' else 'snapshot file set changed'
    with pytest.raises(ValueError, match=message):
        core.verify_snapshot(root)


@pytest.mark.parametrize('change', [
    'input_values', 'snapshot_commit', 'snapshot_content', 'tir', 'tool', 'adapter',
])
def test_identity_tracks_each_current_input(small_suite, change):
    root, suite, snapshot = small_suite
    case, script = suite['cases'][0], 'original TIR'
    with patch.object(core, 'adapter_revision', return_value='adapter-a') as revision:
        original = core.identity(case, snapshot, script, root)['digest']
        if change == 'input_values':
            case['input_values']['n'] = 8
        elif change == 'snapshot_commit':
            snapshot['commit'] = 'another-tileops'
        elif change == 'snapshot_content':
            snapshot['files']['kernel.py'] = hashlib.sha256(b'changed source').hexdigest()
        elif change == 'tir':
            script = 'changed TIR'
        elif change == 'tool':
            (root / 'tool.py').write_text('TOOL = 2\n', encoding='utf-8')
        else:
            revision.return_value = 'adapter-b'
        assert core.identity(case, snapshot, script, root)['digest'] != original


def test_identity_is_repeatable_and_mapping_order_independent(small_suite):
    root, suite, snapshot = small_suite
    case = suite['cases'][0]
    with patch.object(core, 'adapter_revision', return_value='adapter-a'):
        original = core.identity(case, snapshot, 'TIR', root)
        assert core.identity(case, snapshot, 'TIR', root) == original
        case['input_values'] = dict(reversed(list(case['input_values'].items())))
        case['builder'] = dict(reversed(list(case['builder'].items())))
        reordered = core.identity(dict(reversed(list(case.items()))),
                                  dict(reversed(list(snapshot.items()))), 'TIR', root)
        assert reordered == original


@pytest.mark.parametrize('change', ['duplicate_case', 'snapshot_mismatch'])
def test_suite_rejects_duplicate_case_and_snapshot_mismatch(small_suite, change):
    root, suite, _ = small_suite
    if change == 'duplicate_case':
        suite['cases'].append(suite['cases'][0])
        message = 'duplicate case id'
    else:
        suite['snapshot'] = 'different'
        message = 'case/snapshot schema or identity mismatch'
    (root / 'cases.yaml').write_text(json.dumps(suite), encoding='utf-8')
    with pytest.raises(ValueError, match=message):
        core.load_suite(root)


def test_nonempty_output_is_rejected_before_spawn(tmp_path):
    args = SimpleNamespace(output=tmp_path / 'empty', case='tiny-case',
                           tilesight_source_root=None, timeout=1)
    with patch.object(run.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as spawn:
        assert run.fresh_process(args, 'model') == 0
        spawn.assert_called_once()
        spawn.reset_mock()
        args.output = tmp_path / 'existing'
        args.output.mkdir()
        marker = args.output / 'evidence.bin'
        marker.write_bytes(b'original evidence\x00\xff')
        with pytest.raises(FileExistsError, match='output directory must be empty'):
            run.fresh_process(args, 'model')
        spawn.assert_not_called()
        assert marker.read_bytes() == b'original evidence\x00\xff'
        assert list(args.output.iterdir()) == [marker]


def test_batch_existing_output_is_rejected_before_case(small_suite, tmp_path):
    root, _, _ = small_suite
    output = tmp_path / 'existing'
    output.mkdir()
    marker = output / 'evidence.bin'
    marker.write_bytes(b'original evidence\x00\xff')
    argv = ['batch', '--model-only', '--output', str(output),
            '--tilesight-source-root', str(root)]
    with patch.object(sys, 'argv', argv), \
         patch.object(batch, 'load_suite', side_effect=lambda: core.load_suite(root)), \
         patch.object(batch, 'run_case') as execute, \
         patch.object(batch.subprocess, 'run') as spawn:
        with pytest.raises(FileExistsError):
            batch.main()
        execute.assert_not_called()
        spawn.assert_not_called()
    assert marker.read_bytes() == b'original evidence\x00\xff'
    assert list(output.iterdir()) == [marker]
