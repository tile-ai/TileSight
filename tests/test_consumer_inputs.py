"""Admission is based on actual inputs, not status or semantic coverage."""
from collections import OrderedDict
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from tilesight_for_tilelang import api
from tilesight_for_tilelang.consumer_inputs import (
    model_inputs_available, joint_inputs_available, source_coverage)
from tilesight_for_tilelang.semantics.contracts import Program, EmittedProgram


def model():
    program = Program(OrderedDict(x=1), 32, {}, {}, [], (), False)
    return api.Profile('partial', {}, program=program, capture=NS(device=NS(mechanisms=())),
                       tilesight=NS(sight=object()))


@pytest.mark.parametrize('status', ['partial', 'refused', 'complete'])
def test_diagnostics_and_status_are_not_admission(status, monkeypatch):
    profile = model()
    profile.status = status
    profile.program.source_limitations = ('unknown local effect',)
    profile.progress.interrupt({'code': 'HISTORICAL', 'message': 'recorded diagnostic'})
    emitted = EmittedProgram(object(), (), source_limitations=('unmapped operand',))
    monkeypatch.setattr(api, 'emit_program', lambda *a, **k: emitted)
    monkeypatch.setattr(api, 'with_residency', lambda target, n: (target.program, n))
    assert model_inputs_available(profile)
    assert api.builder(profile)(2) == (emitted.program, 2)
    assert source_coverage(profile)['source_semantics_complete'] is False
    assert source_coverage(profile)['limitations'] == ['unknown local effect', 'unmapped operand']
    assert not joint_inputs_available(profile)
    profile.estimate = object()
    assert joint_inputs_available(profile)


@pytest.mark.parametrize('missing', ['backend', 'capture', 'program', 'invalid_emitted', 'empty_emitted'])
def test_missing_actual_inputs_never_enter_emitter(missing, monkeypatch):
    profile = model()
    if missing == 'backend': profile.tilesight = None
    if missing == 'capture': profile.capture = None
    if missing == 'program': profile.program = None
    if missing == 'invalid_emitted': profile.emitted = object()
    if missing == 'empty_emitted': profile.emitted = EmittedProgram(None, ())
    monkeypatch.setattr(api, 'emit_program', lambda *a, **k: pytest.fail('unexpected emission'))
    assert not model_inputs_available(profile)
    with pytest.raises(ValueError, match='actual Program'):
        api.builder(profile)
    assert not joint_inputs_available(profile)


def test_ready_official_object_needs_no_reemission_but_joint_needs_capture():
    profile = model()
    profile.emitted = EmittedProgram(object(), ())
    profile.capture = None
    profile.estimate = object()
    assert model_inputs_available(profile)
    assert not joint_inputs_available(profile)


def test_unassessed_coverage_is_not_complete_and_does_not_block_inputs():
    profile = model()
    assert source_coverage(profile)['source_semantics_complete'] is None
    profile.emitted = EmittedProgram(object(), ())
    assert source_coverage(profile)['source_semantics_complete'] is None
    assert model_inputs_available(profile)
    profile.emitted = replace(profile.emitted, protocol=object(), ordinary=NS(gaps=()),
                              operand_bindings=NS(gaps=()))
    assert source_coverage(profile)['source_semantics_complete'] is True
    profile.program = None
    assert source_coverage(profile)['source_semantics_complete'] is None
    assert model_inputs_available(profile)


def test_joint_accepts_actual_inputs_despite_historical_diagnostics(monkeypatch):
    import importlib
    joint_module = importlib.import_module('tilesight_for_tilelang.joint')
    profile = model()
    profile.estimate = NS(kernel_body_s=1e-6)
    profile.progress.interrupt({'code': 'LOCAL_GAP', 'message': 'incomplete source coverage'})
    profile.program.source_limitations = ('local source gap',)
    monkeypatch.setattr(joint_module, 'measured', lambda _: {'kernel_time_s': 2e-6})
    monkeypatch.setattr(joint_module, 'associate', lambda *args: ['different observation'])
    result = joint_module.joint(profile, {})
    assert result.observation['association']['status'] == 'mismatched'
    assert result.estimate is profile.estimate
    assert source_coverage(result)['source_semantics_complete'] is False


def test_example_uses_same_joint_inputs_and_exposes_coverage(monkeypatch, tmp_path):
    import importlib
    from examples import run
    joint_module = importlib.import_module('tilesight_for_tilelang.joint')
    profile = model()
    profile.estimate = NS(kernel_body_s=1e-6)
    profile.payload = lambda: {'status': 'partial', 'source_coverage': source_coverage(profile)}
    called = []
    monkeypatch.setattr(run, 'profile_request', lambda *a, **k: profile)
    monkeypatch.setattr(run, 'write_bundle', lambda *a, **k: None)
    monkeypatch.setattr(joint_module, 'load_observation', lambda _: {})
    monkeypatch.setattr(joint_module, 'joint', lambda p, o: called.append(o) or p)
    result = run.run_model('sum', tmp_path, NS(tilesight_source_root=None), tmp_path / 'observation.json')
    assert called == [{}]
    assert result['estimate_us'] == 1.0
    assert result['source_coverage']['source_semantics_complete'] is None


@pytest.mark.parametrize('state', [True, False, None])
def test_catalog_summaries_preserve_prediction_qualification(state, monkeypatch, tmp_path, capsys):
    import csv
    import json
    from tools.tileops_cases import run
    qualification = {'source_semantics_complete': state, 'prediction_basis': 'represented_program',
                     'limitations': ['unmapped effect\nsource occurrence'] if state is False else []}
    result = {'case_id': 'example', 'op': 'SampleOp', 'kernel': 'sample', 'status': 'complete',
              'estimate_us': 1.25, 'source_coverage': qualification}
    monkeypatch.setattr(run, 'run_isolated', lambda *args: result)
    assert run.main(['model', '--case', 'example', '--output', str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)['source_coverage'] == qualification
    run.write_csv([result], tmp_path / 'coverage.csv')
    with (tmp_path / 'coverage.csv').open(encoding='utf-8', newline='') as stream:
        row, = csv.DictReader(stream)
    assert row['source_semantics_complete'] == ('not_assessed' if state is None else str(state).lower())
    assert json.loads(row['source_limitations']) == qualification['limitations']


def test_missing_constructor_inputs_are_not_diagnostic_vetoes(monkeypatch):
    from tilesight_for_tilelang.semantics.recursive_program import RecursiveProgramInput
    from tilesight_for_tilelang.semantics import program as normalization
    from tilesight_for_tilelang.progress import AnalysisProgress
    lowered = RecursiveProgramInput((), (), (), (), (), (), NS(variable='tx', extent=32),
                                    ('unknown metadata',))
    real = model().program
    monkeypatch.setattr(normalization, 'prepare_program', lambda *a, **k: real)
    adapter = NS(vocabulary=NS())
    assert lowered.prepare(None, adapter) is real
    assert real.source_limitations == ('unknown metadata',)
    absent = replace(lowered, construction_missing=({'kind': 'structure', 'source': 'stmt:if',
                                                   'reason': 'conditional target unavailable'},))
    assert absent.prepare(None, adapter) is None
    progress = AnalysisProgress()
    progress.projection(absent)
    assert any(i['message'] == 'conditional target unavailable' for i in progress.payload()['issues'])
