"""Versioned scan entry contracts, independent of GPU or kernel family."""

import inspect
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from tilesight_for_tilelang._tileops.entry_provider import (
    SUPPORTED_TILEOPS_REVISION,
    TILEOPS_REVISION_V2,
    TileOpsEntryProviderV1,
    TileOpsEntryProviderV2,
    encode_entry_resolution,
    entry_provider_for_revision,
    validate_encoded_entry_candidate,
)
from tools import tileops_checkout
from tools.tileops_fixture_source import describe_fixture, resolve_fixture, canonical_test_id
from tools.tileops_cupti_validation import build_stable_workload_identity
from tools.run_large_tileops_cupti import validate_model_record


class Builder:
    def __init__(self):
        self.signature = inspect.signature(lambda threads_arg: None)

    def get_tir(self, **kwargs):
        assert kwargs == {'threads_arg': 128}
        result = type('PrimFunc', (), {'script': lambda self: 'source'})()
        result.attrs = {'global_symbol': 'main'}
        return result


class DirectKernel:
    def __init__(self):
        self.kernel = Builder()
        self.config = {'threads': 128}

    def forward(self):
        return self.kernel()


def test_version_descriptors_and_roundtrip():
    kernel = DirectKernel()
    old = entry_provider_for_revision(SUPPORTED_TILEOPS_REVISION)
    new = entry_provider_for_revision(TILEOPS_REVISION_V2)
    assert isinstance(old, TileOpsEntryProviderV1)
    assert isinstance(new, TileOpsEntryProviderV2)
    assert old.descriptor.unmaterialized
    assert not new.descriptor.unmaterialized
    assert not new.descriptor.split_selection
    candidate_ids = []
    for provider in (old, new):
        resolved = provider.resolve(kernel, discovering_op='test.Op', launch_group_id='test.launch')
        assert resolved.status == 'single'
        encoded = encode_entry_resolution(resolved)['candidates'][0]
        assert validate_encoded_entry_candidate(encoded, discovering_op='test.Op', launch_group_id='test.launch') == []
        assert encoded['identity_payload']['tileops_revision'] == provider.supported_revision
        candidate_ids.append(encoded['concrete_specialization_id'])
        forged = deepcopy(encoded)
        forged['identity_payload']['provider_version'] = 'unregistered'
        assert validate_encoded_entry_candidate(forged, discovering_op='test.Op', launch_group_id='test.launch')
    assert candidate_ids[0] != candidate_ids[1]


def test_unregistered_revision_rejected():
    with pytest.raises(ValueError):
        entry_provider_for_revision('f' * 40)


def test_v2_forward_rebuilt_entry_cannot_use_default_builder():
    kernel = type('GemmKernel', (), {'__module__': 'tileops.kernels.gemm.dense'})()
    kernel.kernel = Builder()
    kernel.config = {'threads': 128, 'coop2': True}
    result = entry_provider_for_revision(TILEOPS_REVISION_V2).resolve(kernel)
    assert result.status == 'opaque'
    assert result.candidates == ()
    assert result.diagnostics[0].details['reason'] == 'forward_rebuilds_entry'


def test_v2_unrelated_single_surface_is_not_execution_proof():
    class Unrelated(DirectKernel):
        def forward(self):
            return 42
    assert entry_provider_for_revision(TILEOPS_REVISION_V2).resolve(Unrelated()).status == 'opaque'
    assert entry_provider_for_revision(SUPPORTED_TILEOPS_REVISION).resolve(Unrelated()).status == 'single'


def test_dynamic_input_values_change_workload_identity():
    options = dict(kernel_class='Kernel', test_id='tests/test.py::test',
                   resolved_specialization={}, kernel_config={}, call_arguments={'positional': [], 'keyword': {}},
                   semantic_entry_identity={}, gpu_architecture='sm_90a', gpu_device_class='NVIDIA H200')
    identities = [build_stable_workload_identity(**options, model_input_values={'n': n}) for n in (8192, 16384)]
    assert identities[0]['identity_digest'] != identities[1]['identity_digest']
    assert identities[0]['model_input_values'] == {'n': 8192}
    assert build_stable_workload_identity(**options)['schema_version'].endswith('/v2')


def test_progress_case_cannot_be_mixed():
    model = {'test_id': 'test', 'latency': {'seconds': 1.0}}
    row = {'nodeid': 'test', 'observation': model}
    validate_model_record(row, deepcopy(model))
    with pytest.raises(ValueError):
        validate_model_record(row, {**model, 'latency': {'seconds': 2.0}})


@pytest.mark.parametrize('mismatch', ['revision', 'root', 'dirty', 'unsupported', 'git'])
def test_imported_checkout_not_assumed(monkeypatch, tmp_path, mismatch):
    module_path = tmp_path / 'src/tileops/__init__.py'
    monkeypatch.setattr(tileops_checkout.importlib, 'import_module', lambda _: SimpleNamespace(__file__=str(module_path)))
    monkeypatch.setenv('TILESIGHT_TILEOPS_SOURCE_ROOT', str(tmp_path / ('wrong' if mismatch == 'root' else 'src')))
    monkeypatch.setenv('TILESIGHT_TILEOPS_REVISION', 'bad' if mismatch == 'revision' else TILEOPS_REVISION_V2)

    def git(command, **kwargs):
        if mismatch == 'git':
            raise subprocess.CalledProcessError(128, command)
        if command[-1] == '--show-toplevel':
            return str(tmp_path)
        if command[-1] == 'HEAD':
            return 'f' * 40 if mismatch == 'unsupported' else TILEOPS_REVISION_V2
        return ' M changed.py' if mismatch == 'dirty' else ''

    monkeypatch.setattr(tileops_checkout.subprocess, 'check_output', git)
    with pytest.raises(tileops_checkout.TileOpsCheckoutError):
        tileops_checkout.checked_entry_provider()


def test_collection_wide_includes_new_entries_without_claiming_dispatch(tmp_path):
    collection = tmp_path / 'collection.json'
    output = tmp_path / 'selected.json'
    collection.write_text(json.dumps({'tileops_revision': TILEOPS_REVISION_V2,
                                     'tileops_test_sources_sha256': {'test_new.py': 'f' * 64},
                                     'collection_errors': [], 'tests': [
        {'nodeid': 'tests/test_new.py::test_add[big]', 'parameters': {'n_total': 8192}},
        {'nodeid': 'tests/test_new.py::test_add[small]', 'parameters': {'n_total': 64}},
    ]}))
    script = Path(__file__).resolve().parents[1] / 'tools/select_large_tileops_cases.py'
    command = [sys.executable, str(script), '--collection', str(collection), '--output', str(output),
               '--collection-wide', '--tileops-revision', TILEOPS_REVISION_V2]
    subprocess.run(command, check=True, capture_output=True)
    payload = json.loads(output.read_text())
    assert len(payload['cases']) == 1
    assert payload['cases'][0]['expected_kernel_classes'] == []
    assert payload['selection_scope'] == 'all_collected_entries'
    recipe = tmp_path / 'inputs.json'
    recipe.write_text(json.dumps({'tileops_revision': TILEOPS_REVISION_V2,
                                 'tests': {payload['cases'][0]['nodeid']: {'n': 8192}}}))
    subprocess.run(command + ['--input-values', str(recipe)], check=True, capture_output=True)
    bound = json.loads(output.read_text())['cases'][0]
    assert bound['model_input_values'] == {'n': 8192}
    assert bound['case_id'] != payload['cases'][0]['case_id']
    assert subprocess.run(command + ['--deduplicate-kernels'], capture_output=True).returncode != 0
    mismatched = json.loads(collection.read_text())
    mismatched['tileops_revision'] = SUPPORTED_TILEOPS_REVISION
    collection.write_text(json.dumps(mismatched))
    assert subprocess.run(command, capture_output=True).returncode != 0
    collection.write_text(json.dumps({'collection_errors': ['failed import'], 'tests': []}))
    assert subprocess.run(command, capture_output=True).returncode != 0


def test_fixture_root_and_digest_are_verified_across_clones(tmp_path):
    first, second = tmp_path / 'first', tmp_path / 'second'
    for root in (first, second):
        (root / 'tests').mkdir(parents=True)
        (root / 'tests/test_fixture.py').write_text('pass\n')
    source = describe_fixture(first / 'tests/test_fixture.py', tileops_root=first, adapter_root=tmp_path / 'adapter')
    assert canonical_test_id(source, 'first/tests/test_fixture.py::test[8192]') == 'tests/test_fixture.py::test[8192]'
    assert resolve_fixture(source, tileops_root=second, adapter_root=tmp_path / 'adapter') == second / 'tests/test_fixture.py'
    for changed in ({'relative_path': '../test_fixture.py'}, {'root_kind': 'unregistered'}, {'sha256': 'wrong'}):
        with pytest.raises(ValueError):
            resolve_fixture({**source, **changed}, tileops_root=second, adapter_root=tmp_path / 'adapter')
