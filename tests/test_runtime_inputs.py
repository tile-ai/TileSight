from dataclasses import replace
import pytest

from tilesight_for_tilelang.runtime.inputs import buffer_recipe, reset_buffer, validate_recipe


def spec(kind, **kwargs):
    return dict(shape=[8], dtype='int64', recipe=kind, **kwargs)


def test_recipes_validate_original_abi_and_static_facts():
    r = spec('arange')
    assert buffer_recipe({'Slots': r}, 'Slots', 'slots_handle', [8], 'int64')[0] == r
    assert buffer_recipe({'slots_handle': r}, 'Slots', 'slots_handle', [8], 'int64')[1] == ('slots_handle',)
    assert buffer_recipe({'Slots': r}, 'Other', 'handle', [8], 'int64') == (None, ())
    with pytest.raises(ValueError, match='aliases'):
        buffer_recipe({'Slots': r, 'handle': spec('zeros')}, 'Slots', 'handle', [8], 'int64')
    validate_recipe(r, [8], 'int64', list(range(8)))
    with pytest.raises(ValueError, match='conflicts'):
        validate_recipe(r, [8], 'int64', {'fill': 0})
    with pytest.raises(ValueError, match='shape/dtype'):
        validate_recipe(r, [4], 'int64')
    with pytest.raises(ValueError, match='static contents'):
        validate_recipe(dict(shape=[8], dtype='float32', recipe='normal', seed=42), [8], 'float32', {'fill': 0})


@pytest.mark.parametrize('recipe,expected', [
    (spec('arange'), list(range(8))),
    (spec('arange', start=2, step=3, modulo=7), [2, 5, 1, 4, 0, 3, 6, 2]),
    (spec('values', values=list(range(7, -1, -1))), list(range(7, -1, -1))),
    (spec('uniform', value=5), [5] * 8),
    (spec('ones'), [1] * 8), (spec('zeros'), [0] * 8),
])
def test_generation_and_reset_after_kernel_mutation(recipe, expected):
    torch = pytest.importorskip('torch')
    tensor = torch.empty(8, dtype=torch.int64)
    validate_recipe(recipe, [8], 'int64')
    reset_buffer(tensor, recipe)
    assert tensor.tolist() == expected
    tensor.fill_(99)
    reset_buffer(tensor, recipe)
    assert tensor.tolist() == expected


def test_random_replay_is_deterministic_and_does_not_change_global_rng():
    torch = pytest.importorskip('torch')
    recipe = dict(shape=[128], dtype='bfloat16', recipe='normal', seed=42)
    tensor = torch.empty(128, dtype=torch.bfloat16)
    validate_recipe(recipe, [128], 'bfloat16')
    state = torch.random.get_rng_state().clone()
    reset_buffer(tensor, recipe)
    first = tensor.clone()
    tensor.zero_()
    reset_buffer(tensor, recipe)
    assert torch.equal(first, tensor) and torch.count_nonzero(tensor) > 0
    assert torch.equal(state, torch.random.get_rng_state())


def test_recipe_identity_rejects_old_measurements_and_changed_seed(tmp_path):
    from types import SimpleNamespace
    from tilesight_for_tilelang import KernelRequest
    from tilesight_for_tilelang.runtime.provenance import execution_input, compilation_association
    from tilesight_for_tilelang.runtime_identity import input_policy
    req = KernelRequest(str(tmp_path/'kernel.py'), 'factory')
    prim = SimpleNamespace(script=lambda **kw: 'IR')
    def identity(r):
        return dict(execution_input=execution_input(r, prim, {'compiler': 'test'}), kernel_source_sha256='same')
    new = replace(req, runtime_inputs={'Slots': spec('arange')})
    assert input_policy(req) == 'bindings-or-zero/v1'
    assert input_policy(new) == 'runtime-recipes/v1'
    assert compilation_association(identity(req), identity(new))[0]
    assert not compilation_association(identity(new), identity(new))[0]
    changed = replace(new, runtime_inputs={'Slots': spec('arange', start=1)})
    assert compilation_association(identity(new), identity(changed))[0]


@pytest.mark.parametrize('role', ['input', 'mutable_input', 'explicit_output', 'scratch'])
def test_catalog_recipe_survives_public_measurement_request(monkeypatch, tmp_path, role):
    from types import SimpleNamespace as NS
    from tools.tileops_cases import runtime_entry, core, suite_registry
    from tilesight_for_tilelang.runtime import prepare_kernel, measurement_request
    from tilesight_for_tilelang import capture
    import json
    case = dict(builder={}, target={'architecture': 'sm_90a'},
                inputs=[dict(name='Slots', role=role, **spec('arange'))])
    prim = NS(script=lambda **kw: 'IR')
    monkeypatch.setattr(runtime_entry, 'materialize', lambda *a: (case, {}, NS(), prim))
    monkeypatch.setattr(core, 'bindings', lambda *a: {'tokens': 8})
    monkeypatch.setattr(suite_registry, 'suite_root', lambda *a: tmp_path)
    monkeypatch.setattr(capture, 'compiler_identity', lambda: {'compiler': 'test'})
    monkeypatch.setattr(capture, 'capture', lambda *a, **kw: NS(kernel_source='CUDA',
        planned_sha256='ir', selection={}, device=NS(symbol='kernel')))
    inputs = runtime_entry.prepare('tileops-v0.1.0', 'test')
    prepared = prepare_kernel(inputs.request, prim_func=prim)
    measurement_request(prepared, tmp_path/'measurement', device_uuid='GPU-test')
    entry = json.loads((tmp_path/'measurement/entry.json').read_text())
    assert entry['runtime_inputs']['Slots']['recipe'] == 'arange'
    assert 'role' not in entry['runtime_inputs']['Slots']
    validate_recipe(entry['runtime_inputs']['Slots'], [8], 'int64')
    assert entry['bindings'] == {'tokens': 8}  # No random/static tensor coupling.


def test_all_new_catalog_recipes_have_supported_runtime_schema():
    from pathlib import Path
    import yaml
    from tools.tileops_cases.runtime_entry import runtime_recipes
    path = Path(__file__).resolve().parents[1]/'tools/tileops_cases/suites/tileops-v0.1.0/cases.yaml'
    cases = yaml.safe_load(path.read_text(encoding='utf-8'))['cases']
    for case in cases:
        for name, recipe in runtime_recipes(case).items():
            try:
                validate_recipe(recipe, recipe['shape'], recipe['dtype'])
            except ValueError as error:
                raise AssertionError((case['id'], name, str(error))) from error


def test_unknown_recipe_field_is_not_silently_dropped():
    from tools.tileops_cases.runtime_entry import runtime_recipes
    recipe = runtime_recipes({'inputs': [dict(name='Slots', role='input', typo=1, **spec('arange'))]})['Slots']
    with pytest.raises(ValueError, match='unknown runtime recipe fields'):
        validate_recipe(recipe, [8], 'int64')
