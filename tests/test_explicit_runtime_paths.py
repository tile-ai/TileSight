"""IR path wiring keeps each model intact and associates only matching captures."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from tilesight_for_tilelang.contracts.analysis import ANALYSIS_REQUEST_SCHEMA_V2
from tilesight_for_tilelang.contracts.codec.source_manifest import (
    decode_source_manifest, identity_view, same_workload, validate_runtime_record,
)
from tilesight_for_tilelang.contracts.runtime.source import V5, RuntimeRecord
from tests.test_manifest_contracts import manifest_v4, observation_v4


def explicit_manifest(path):
    manifest = manifest_v4()
    manifest['schema_version'] = V5
    manifest['analysis_request'].update(schema_version=ANALYSIS_REQUEST_SCHEMA_V2, analysis_path=path)
    return manifest


@pytest.mark.parametrize('path', ['middle-ir', 'high-ir', 'auto'])
def test_explicit_path_manifest_receipt_roundtrip(path):
    manifest = explicit_manifest(path)
    assert identity_view(manifest)['analysis_path'] == path
    observation = observation_v4(manifest)
    assert observation['provenance']['driver_receipt']['schema_version'].endswith('/v5')
    validate_runtime_record(RuntimeRecord(decode_source_manifest(manifest), observation))


def test_paths_cannot_borrow_one_anothers_observations():
    high, middle = explicit_manifest('high-ir'), explicit_manifest('middle-ir')
    assert not same_workload(high, middle)
    with pytest.raises(ValueError, match='source manifest mismatch'):
        validate_runtime_record(RuntimeRecord(decode_source_manifest(high), observation_v4(middle)))
    bad = deepcopy(high)
    bad['analysis_request'].pop('analysis_path')
    with pytest.raises(ValueError):
        identity_view(bad)


def test_high_runtime_validation_does_not_attach_or_replace_model(monkeypatch):
    from tilesight_tilelang_runtime.preparation import RuntimePreparation
    from tilesight_for_tilelang.model import preparation
    from tilesight_for_tilelang.model.frontend import device_execution
    validated = []
    prim = SimpleNamespace(script=lambda: 'unchanged high source')
    snapshot = SimpleNamespace(verify=lambda: validated.append('snapshot'), source_prim_func=prim)
    source = object()
    model = SimpleNamespace(source_snapshot=snapshot, source_dag=source, parameters={}, buffer_shapes={}, capture=None)
    capture = SimpleNamespace(verify=lambda: validated.append('capture'), source_prim_func=prim)
    execution = object()
    monkeypatch.setattr(preparation, 'validate_prepared_source', lambda value: validated.append(value))
    def bind(current, graph, parameters, shapes):
        assert current is capture and graph is source
        return execution
    monkeypatch.setattr(device_execution, 'bind_device_execution', bind)
    runtime = RuntimePreparation(model, capture, execution)
    runtime.verify()
    assert model.capture is None and model.source_dag is source
    assert model in validated and 'capture' in validated and 'snapshot' in validated
    capture.source_prim_func = SimpleNamespace(script=lambda: 'changed builder')
    with pytest.raises(ValueError, match='compiler input differs'):
        runtime.verify()


@pytest.mark.parametrize('path', ['high-ir', 'middle-ir'])
def test_runtime_compiles_fresh_native_ir_not_capture_snapshot(monkeypatch, path):
    from tilesight_tilelang_runtime import preparation as module
    model = SimpleNamespace(path=path)
    snapshot = SimpleNamespace(script=lambda: 'same source')
    capture = SimpleNamespace(source_prim_func=snapshot)
    verified = []
    monkeypatch.setattr(module.RuntimePreparation, 'verify', lambda self: verified.append(self))
    natives = []
    def resolve(selected):
        assert selected is model
        native = SimpleNamespace(script=lambda: 'same source')
        natives.append(native)
        return SimpleNamespace(prim_func=native)
    monkeypatch.setattr(module, '_resolve_native_source', resolve)
    runtime = module.RuntimePreparation(model, capture, object())
    first, second = runtime.compiler_input(), runtime.compiler_input()
    assert first is not snapshot and second is not first
    assert first is natives[0] and second is natives[1]
    assert len(verified) == 2
    monkeypatch.setattr(module, '_resolve_native_source', lambda _: SimpleNamespace(
        prim_func=SimpleNamespace(script=lambda: 'changed source')))
    with pytest.raises(ValueError, match='differs from captured source'):
        runtime.compiler_input()


def test_high_feedback_requires_current_model_and_registered_inputs(monkeypatch):
    from dataclasses import replace
    from tilesight_for_tilelang.contracts import content_digest
    from tilesight_for_tilelang.contracts.model_observation import ObservedModelInputs
    from tilesight_for_tilelang.model import codec
    from tilesight_for_tilelang.model.frontend import device_execution as module
    from tilesight_for_tilelang.model.graph import synchronization
    graph_payload = {'kernel': 'test-high-source'}
    context = content_digest({'parameters': {}})
    monkeypatch.setattr(codec, 'encode_analysis_plan_bundle', lambda bundle: graph_payload)
    monkeypatch.setattr(synchronization, 'periodic_source_context_digest', lambda *a: context)
    monkeypatch.setattr(module, '_source_proof', lambda *a: 'same-live-preparation')
    source = SimpleNamespace(snapshot=object(), source_evidence=object(),
        bundle=SimpleNamespace(execution_selection=None, device_execution=None))
    inputs = ObservedModelInputs(content_digest(graph_payload), context, 'a' * 64, None, ())
    source.observed_inputs = inputs
    with pytest.raises(ValueError, match='not verified'):
        module.validate_device_execution(source, {}, {}, {})
    source.observed_inputs = None
    module.register_runtime_feedback(source, inputs, {}, {})
    source.observed_inputs = inputs
    assert module.validate_device_execution(source, {}, {}, {}) is None
    source.observed_inputs = replace(inputs, observation_digest='b' * 64)
    with pytest.raises(ValueError, match='not verified'):
        module.validate_device_execution(source, {}, {}, {})
    with pytest.raises(ValueError, match='differs from selected'):
        module.register_runtime_feedback(source, replace(inputs, context_digest='c' * 64), {}, {})
