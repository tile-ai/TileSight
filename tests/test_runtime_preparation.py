"""The ordinary and batch paths must share capture identity, not re-lower."""
from dataclasses import replace
from types import SimpleNamespace as NS
import hashlib
import json

import pytest

from tilesight_for_tilelang import KernelRequest, prepare_kernel, measurement_request
from tilesight_for_tilelang.runtime.preparation import obtain_prepared


@pytest.fixture
def preparation(monkeypatch):
    from tilesight_for_tilelang import capture as capture_module
    from tilesight_for_tilelang import entry
    calls = []
    prim = object()
    captured = NS(device=NS(symbol='chosen_kernel'), kernel_source='exact CUDA\n',
                  planned_sha256='planned', selection={'selected': 'chosen_kernel'})
    def resolve(request):
        calls.append('resolve')
        return NS(prim_func=prim, pass_configs=(('tl.flag', True),), compile_flags=('-include', 'helper.h'))
    def capture(source, **kwargs):
        assert source is prim
        assert kwargs['device_kernel'] == 'chosen_kernel'
        calls.append('capture')
        return captured
    monkeypatch.setattr(entry, 'resolve', resolve)
    monkeypatch.setattr(capture_module, 'capture', capture)
    monkeypatch.setattr(capture_module, 'compiler_identity', lambda: (('test', 'compiler'),))
    request = KernelRequest('kernel.py', 'factory', device_kernel='chosen_kernel', bindings={'k': {'fill': 50}})
    return request, prim, captured, calls


def test_one_capture_shared_by_measurement_and_model(preparation, tmp_path):
    request, _, captured, calls = preparation
    prepared = prepare_kernel(request)
    ncu = measurement_request(prepared, tmp_path, device_uuid='GPU-test')
    model = obtain_prepared(request, prepared=prepared)
    assert model.captured is captured
    assert calls == ['resolve', 'capture']
    entry = json.loads((tmp_path / 'entry.json').read_text())
    assert entry['compile_flags'] == ['-include', 'helper.h']
    assert entry['pass_configs'] == {'tl.flag': True}
    assert entry['bindings'] == {'k': {'fill': 50}}
    assert ncu['target']['symbol'] == 'chosen_kernel'
    assert ncu['capture']['warmup'] == 1
    admission = json.loads((tmp_path / 'admission.json').read_text())
    assert admission['kernel_source_sha256'] == hashlib.sha256(captured.kernel_source.encode()).hexdigest()
    assert (tmp_path / 'model-kernel.cu').read_text() == captured.kernel_source


def test_reuse_cannot_silently_change_input_or_compiler_settings(preparation):
    request, prim, _, _ = preparation
    prepared = prepare_kernel(request)
    for changed in (replace(request, bindings={'k': {'fill': 51}}),
                    replace(request, device_kernel='other'),
                    replace(request, compile_flags=('-O0',))):
        with pytest.raises(ValueError, match='different request'):
            obtain_prepared(changed, prepared=prepared)
    with pytest.raises(ValueError, match='not both'):
        obtain_prepared(request, prepared=prepared, prim_func=prim)
    request.bindings['k']['fill'] = 99
    assert prepared.request.bindings['k']['fill'] == 50
    prepared.request.bindings['k']['fill'] = 55
    with pytest.raises(ValueError, match='mutated'):
        prepared.validate(prepared.request)


def test_provided_primfunc_uses_same_preparation_without_factory(preparation):
    request, prim, _, calls = preparation
    prepared = prepare_kernel(replace(request, pass_configs={'tl.flag': True}), prim_func=prim)
    assert calls == ['capture']
    assert prepared.prim_func is prim


def test_native_model_input_does_not_require_runtime_json(preparation):
    request, _, _, _ = preparation
    native = object()
    request = replace(request, bindings={'native': native})
    prepared = prepare_kernel(request)
    assert prepared.request.bindings['native'] is native
    assert obtain_prepared(request, prepared=prepared) is prepared


def test_cli_accepts_same_kernel_selection_and_compile_options():
    from tilesight_for_tilelang.cli import parser, _json_value
    from tilesight_for_tilelang.entry import normalize_compile_flags
    args = parser().parse_args(['kernel.py:factory', '--target', 'sm_90a', '--output', 'report.json',
        '--device-kernel', 'main_kernel_1', '--compile-flags', '["-include", "helper.h"]'])
    assert args.device_kernel == 'main_kernel_1'
    assert normalize_compile_flags(_json_value(args.compile_flags, '--compile-flags')) == ('-include', 'helper.h')
    assert normalize_compile_flags(_json_value('[]', '--compile-flags')) == ()
    with pytest.raises(ValueError):
        normalize_compile_flags(_json_value('{}', '--compile-flags'))


def test_example_capture_and_model_share_prepared_input(preparation, monkeypatch, tmp_path):
    from examples import run
    request, _, _, calls = preparation
    monkeypatch.setattr(run, 'request', lambda name: request)
    args = NS(model_route='frontend', tilesight_source_root=None, pipeline_inner_loop_mode=None,
              schedule_backend='tilesight', s4_timeout_seconds=300, _staged_baselines={})
    prepared = run.prepared_kernel('sum', args)
    def profile(kernel, **kwargs):
        assert kwargs['prepared'] is prepared
        return NS(observation=None)
    monkeypatch.setattr('tilesight_for_tilelang.frontend.entry.profile_frontend_request', profile)
    monkeypatch.setattr('tilesight_for_tilelang.semantics.program_binding.reporting.write_staged_bundle',
        lambda *a: dict(status='complete', estimate={}, failure=None, requirements=[]))
    run.run_model('sum', tmp_path, args)
    assert calls == ['resolve', 'capture']
