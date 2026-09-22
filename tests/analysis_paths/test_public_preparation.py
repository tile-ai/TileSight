"""Real TIR tests of shared preparation through the public path selector."""
from dataclasses import replace

import pytest

from tilesight_for_tilelang.model import api
from tilesight_for_tilelang.model.frontend.capture import CaptureError
from tilesight_for_tilelang.model.preparation import validate_prepared_source, require_runtime_eligibility
from tilesight_for_tilelang.model.routing import PreparedAnalysisCandidates, AnalysisPathError


@pytest.fixture
def prim():
    pytest.importorskip('tilelang')
    from tests.test_device_execution_context import simple_prim
    return simple_prim()


def test_public_high_preparation_has_no_lowering_and_no_borrowed_runtime(prim, monkeypatch):
    monkeypatch.setattr(api, 'capture_kernel_ir', lambda *a, **k: pytest.fail('high preparation lowered'))
    prepared = api.prepare_source_primfunc(prim, kernel_id='copy', model_parameters={}, analysis_path='high-ir')
    validate_prepared_source(prepared)
    assert prepared.capture is None
    assert prepared.source_dag.source_evidence == prepared.source_snapshot.evidence()
    assert prepared.request.analysis_path == 'high-ir'
    assert prepared.value_analysis == prepared.source_dag.quantity_context
    with pytest.raises(CaptureError) as error:
        require_runtime_eligibility(prepared)
    assert error.value.code == 'RUNTIME_ASSOCIATION_UNPROVED'
    with pytest.raises(ValueError, match='snapshot'):
        validate_prepared_source(replace(prepared, source_snapshot=None))


def test_auto_prepare_retains_pre_lowering_source_for_lazy_high(prim, monkeypatch):
    calls = []
    def unsupported(*a, **kw):
        calls.append('middle')
        raise CaptureError('MIDDLE_MODULE_UNSUPPORTED', 'middle representation unsupported')
    monkeypatch.setattr(api, 'capture_kernel_ir', unsupported)
    candidates = api.prepare_source_primfunc(prim, kernel_id='copy', model_parameters={}, analysis_path='auto')
    assert isinstance(candidates, PreparedAnalysisCandidates)
    assert candidates.middle_prepared is None
    assert candidates.middle_failure.reason_code == 'MIDDLE_MODULE_UNSUPPORTED'
    prepared = candidates.prepare_high()
    assert prepared.source_snapshot is candidates.source_snapshot
    assert prepared.request is candidates.request
    validate_prepared_source(prepared)
    assert calls == ['middle']


def test_auto_unknown_lowering_error_is_not_a_successful_high_model(prim, monkeypatch):
    def broken(*a, **kw):
        raise RuntimeError('compiler bug')
    monkeypatch.setattr(api, 'capture_kernel_ir', broken)
    with pytest.raises(AnalysisPathError) as error:
        api.prepare_source_primfunc(prim, kernel_id='copy', model_parameters={}, analysis_path='auto')
    assert error.value.selection.selected_path is None
    assert len(error.value.selection.attempts) == 1
    assert isinstance(error.value.__cause__, RuntimeError)


@pytest.mark.parametrize('field', ['parameters', 'buffer_shapes', 'model_parameters'])
def test_high_prepared_consumer_inputs_cannot_change_after_request_binding(prim, field):
    from tests.fixtures.manifest_scalar_kernel import build_scalar
    prepared = api.prepare_source_primfunc(build_scalar(), kernel_id='scalar',
        model_parameters={'alpha': 3}, analysis_path='high-ir')
    validate_prepared_source(prepared)
    values = getattr(prepared, field)
    if field == 'buffer_shapes':
        key = next(iter(values), 'extra-buffer')
        values[key] = (999,)
    else:
        values['alpha'] = 9
    with pytest.raises(ValueError):
        validate_prepared_source(prepared)
