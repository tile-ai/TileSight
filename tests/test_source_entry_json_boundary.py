"""Frozen public entries become ordinary JSON at the model API boundary."""
import json
from types import SimpleNamespace

import pytest

from tilesight_for_tilelang.contracts import canonical_json, content_digest
from tilesight_for_tilelang.contracts.core import EntryArtifact, KernelEntry
from tilesight_for_tilelang.contracts.work.facts import WorkEvidence
from tilesight_for_tilelang.model import api


VALUES = {'positions': {'shape': [2], 'values': [0, 1]},
          'flag': True, 'count': 2, 'rate': 2.0}


def entry(values=VALUES):
    return KernelEntry(file='kernel.py', function='builder', factory_args=values,
                       specialization={'config': {'shape': [128, 64]}})


def test_copy_preserves_content_types_and_isolation():
    frozen = entry().factory_args
    plain = api._model_json_parameters(frozen)
    assert canonical_json(plain) == canonical_json(frozen)
    assert content_digest(plain) == content_digest(frozen)
    assert type(plain['positions']) is dict
    assert type(plain['positions']['values']) is list
    assert [type(plain[k]) for k in ('flag', 'count', 'rate')] == [bool, int, float]
    assert json.loads(json.dumps(plain, allow_nan=False)) == VALUES
    WorkEvidence('e', ('op',), ('fact',), 'n', 'bytes', 'exact',
                 tuple(sorted(plain.items())))
    plain['positions']['values'][0] = 99
    assert frozen['positions']['values'][0] == 0
    assert VALUES['positions']['values'][0] == 0


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), object(), {1: 2}])
def test_invalid_content_is_not_stringified(bad):
    with pytest.raises(TypeError):
        api._model_json_parameters({'value': bad})


def test_primfunc_entry_normalizes_before_semantic_and_binding_work(monkeypatch):
    frozen = entry()
    class ReachedBinding(Exception):
        pass

    def build(prim, **kwargs):
        assert type(kwargs['specialization']['config']) is dict
        return SimpleNamespace(bundle=SimpleNamespace(semantic=SimpleNamespace(axes=())))

    def bind(source, **kwargs):
        params = kwargs['scalar_parameters']
        assert type(params['positions']) is dict
        assert canonical_json(params) == canonical_json(frozen.factory_args)
        WorkEvidence('e', ('op',), ('fact',), 'n', 'bytes', 'exact',
                     tuple(sorted(params.items())))
        raise ReachedBinding

    monkeypatch.setattr(api, 'build_source_dag', build)
    monkeypatch.setattr(api, 'capture_kernel_ir', lambda *a, **k: SimpleNamespace(
        middle_prim_func=object(), compile_identity_json='{"target":{"arch":"sm_90a"}}'))
    from tilesight_for_tilelang.model import input_preparation
    monkeypatch.setattr(input_preparation, 'build_source_binding_context', bind)
    with pytest.raises(ReachedBinding):
        api.profile_source_primfunc(object(), kernel_id='test',
            model_parameters=frozen.factory_args, specialization=frozen.specialization)


def test_file_entry_keeps_freezing_but_model_and_report_receive_plain_data(monkeypatch):
    from dataclasses import replace
    seen = {}
    artifact = EntryArtifact('kernel.py', 'source', 'builder', 'args', 'spec',
                             'main', 'tir', 'implicit_singleton', 'package.module')

    def resolve(frozen):
        seen['frozen'] = frozen
        assert type(frozen.factory_args['positions']) is not dict
        return SimpleNamespace(prim_func=object(), artifact=artifact, builder=None, ir_module=None)

    def profile(prim, **kwargs):
        assert type(kwargs['model_parameters']['positions']) is dict
        assert type(kwargs['specialization']['config']) is dict
        assert canonical_json(kwargs['model_parameters']) == canonical_json(VALUES)
        return api.PreparedSourceAnalysis(None, None, None, None, {}, {}, {}, None, {}, {})

    monkeypatch.setattr(api, 'resolve_kernel_entry', resolve)
    monkeypatch.setattr(api, 'prepare_source_primfunc', profile)
    # This unit tests JSON transport, not the real capture attestation boundary.
    monkeypatch.setattr(api, '_bind_prepared_request', lambda prepared, request, **kw:
                        replace(prepared, request=request, **kw))
    monkeypatch.setattr(api, 'profile_prepared_source', lambda prepared, **kw: api.SourceTileSightProfile(
        'complete', prepared.entry, None, None, None, None))
    result = api.profile_source_file('kernel.py', function='builder', factory_args=VALUES,
                                    specialization={'config': {'shape': [128, 64]}})
    json.dumps(result.entry, allow_nan=False)
    assert result.entry['factory_args'] == VALUES
    result.entry['factory_args']['positions']['values'][0] = 99
    assert seen['frozen'].factory_args['positions']['values'][0] == 0
    assert VALUES['positions']['values'][0] == 0


def test_file_invalid_parameters_fail_before_resolve(monkeypatch):
    monkeypatch.setattr(api, 'resolve_kernel_entry', lambda *_: pytest.fail('resolved invalid entry'))
    with pytest.raises(TypeError):
        api.profile_source_file('kernel.py', function='builder', factory_args={'bad': object()})


def test_frozen_input_values_keep_existing_validation_and_json_records():
    from tests.test_workload_values import fixture
    from tilesight_for_tilelang.model.values.resolver import parse_input_values, SourceValueError
    supplied = {'lengths': {'kind': 'tensor', 'shape': [2], 'values': [3, 7]}}
    frozen = entry(supplied).factory_args
    _, _, records = parse_input_values(fixture().semantic(), {}, frozen)
    json.dumps(records, allow_nan=False)
    assert canonical_json(records) == canonical_json(
        parse_input_values(fixture().semantic(), {}, supplied)[2])
    invalid = entry({'lengths': {'kind': 'tensor', 'shape': [3], 'values': [3, 7, 8]}})
    with pytest.raises(SourceValueError):
        parse_input_values(fixture().semantic(), {}, invalid.factory_args)
