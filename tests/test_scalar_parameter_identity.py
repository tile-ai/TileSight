"""Explicit scalar identities survive entry, projection, replay and runtime ABI."""
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_workload_values import fixture
from tilesight_for_tilelang.contracts import canonical_json
from tilesight_for_tilelang.contracts.core import KernelEntry
from tilesight_for_tilelang.model.values.resolver import (
    SourceValueError, WorkloadValueResolver, parse_input_values,
    replay_workload_resolver, validate_scalar_descriptor,
)


def descriptor(index, value, dtype="int32"):
    return dict(kind="scalar", parameter_index=index, dtype=dtype, value=value)


def scalar_fixture(names=("alpha", "alpha", "alpha")):
    f = fixture()
    specs = [dict(index=i + 1, name=name, dtype="int32") for i, name in enumerate(names)]
    f.regions[0] = replace(f.regions[0], source=replace(f.source, details={"scalar_parameters": specs}))
    for spec in specs:
        f.expr(f"p{spec['index']}", f"var:{spec['name']}", details={
            "external_symbol_name": spec['name'], "parameter_index": spec['index']})
    return f


def bound(semantic, values, parameters=None):
    p, tensors, records = parse_input_values(semantic, parameters or {}, values)
    return WorkloadValueResolver(semantic, p, tensors, scalar_bindings=records), records


def test_three_identical_display_names_are_distinct_and_labels_are_not_aliases():
    semantic = scalar_fixture().semantic()
    values = {"third": descriptor(3, 11), "second": descriptor(2, 7), "alpha": descriptor(1, 3)}
    frozen = KernelEntry(file="k.py", function="k", factory_args=values).factory_args
    query, records = bound(semantic, frozen)
    assert [query.evaluate(f"p{i}", "root").exact for i in (1, 2, 3)] == [3, 7, 11]
    assert query.evaluate("p1", "root").inputs == ("alpha",)
    assert {r['parameter_index'] for r in records} == {1, 2, 3}
    assert all(r['tir_name'] == 'alpha' for r in records)
    assert canonical_json(records) == canonical_json(bound(semantic, dict(reversed(list(values.items()))))[1])
    assert json.loads(canonical_json(records))
    with pytest.raises(SourceValueError, match="ambiguous"):
        bound(semantic, {"alpha": 3})


@pytest.mark.parametrize("change", [
    {"parameter_index": True}, {"parameter_index": -1}, {"parameter_index": 0},
    {"parameter_index": 10}, {"parameter_index": 1.0}, {"dtype": "float32"},
    {"value": 1.5}, {"value": float("nan")}, {"value": float("inf")},
    {"value": 2**31}, {"value": -(2**31) - 1}, {"extra": "ignored?"},
])
def test_invalid_selector_and_value_are_rejected(change):
    with pytest.raises(SourceValueError):
        bound(scalar_fixture().semantic(), {"input": {**descriptor(1, 3), **change}})


def test_unknown_field_and_missing_required_fields():
    specs = [dict(index=1, name="n", dtype="int32")]
    for field in ("kind", "parameter_index", "dtype", "value"):
        value = descriptor(1, 3)
        del value[field]
        with pytest.raises(SourceValueError):
            validate_scalar_descriptor(specs, "label", value)


def test_duplicate_alias_and_parameter_conflicts_have_no_precedence():
    semantic = scalar_fixture(("n", "m", "q")).semantic()
    values = {"renamed": descriptor(1, 3), "another": descriptor(1, 3), "n": 3}
    assert bound(semantic, values, {"n": 3})[0].evaluate("p1", "root").exact == 3
    for values, parameters in [
        ({"a": descriptor(1, 3), "b": descriptor(1, 4)}, {}),
        ({"a": descriptor(1, 3), "n": 4}, {}),
        ({"a": descriptor(1, 3)}, {"n": 4}),
    ]:
        with pytest.raises(SourceValueError, match="conflicting"):
            bound(semantic, values, parameters)


def test_prepare_and_semantic_query_replay_original_descriptors():
    pytest.importorskip('tilelang')
    from tvm import tirx
    from tilesight_for_tilelang.model.analysis import build_source_dag
    from tilesight_for_tilelang.model.values.analysis import prepare_source_values
    from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex
    from tilesight_for_tilelang.model.codec import encode_analysis_plan_bundle, decode_analysis_plan_bundle

    output = tirx.decl_buffer((64,), 'int32', name='output')
    a, b, c = [tirx.Var('alpha', 'int32') for _ in range(3)]
    i = tirx.Var('i', 'int32')
    prim = tirx.PrimFunc([output.data, a, b, c],
        tirx.For(i, 0, a, tirx.ForKind.SERIAL, tirx.BufferStore(output, b + c, [i])),
        buffer_map={output.data: output})
    source = build_source_dag(prim, kernel_id='identity-fixture')
    values = {"a": descriptor(1, 3), "b": descriptor(2, 7), "c": descriptor(3, 11)}
    projected, _, analysis = prepare_source_values(source, {}, values)
    details = next(r.source.details for r in projected.bundle.semantic.regions
                   if r.id == projected.bundle.semantic.root_region_id)
    assert canonical_json(details['workload_input_values']) == canonical_json(values)
    assert len(analysis.inputs) == 3
    restored = decode_analysis_plan_bundle(json.loads(canonical_json(
        encode_analysis_plan_bundle(projected.bundle)))).semantic
    query = SourceSemanticIndex(restored).quantity_resolver
    actual = {e.source.details['parameter_index']: query.evaluate(e.id, restored.root_region_id).exact
              for e in restored.expressions if 'parameter_index' in e.source.details}
    assert actual == {1: 3, 2: 7, 3: 11}
    assert restored.loops[0].trip_count == 3


def test_json_replay_without_tilelang():
    f = scalar_fixture()
    details = {**dict(f.regions[0].source.details), 'workload_value_schema': '1',
               'workload_input_values': {'a': descriptor(1, 3), 'b': descriptor(2, 7)}}
    f.regions[0] = replace(f.regions[0], source=replace(f.source, details=json.loads(canonical_json(details))))
    query = replay_workload_resolver(f.semantic())
    assert query.evaluate('p1', 'root').exact == 3
    assert query.evaluate('p2', 'root').exact == 7


def test_copy_valid_bytes_uses_replayed_identity_not_display_name():
    from tilesight_for_tilelang.model.work.valid_region import project_copy_valid_regions
    f = scalar_fixture()
    f.region('copy')
    f.memory('read', 'copy', 'read', 'p1')
    f.operations[0] = replace(f.operations[0], kind='copy')
    f.buffers[0] = replace(f.buffers[0], shape=(16,))
    f.accesses[0] = replace(f.accesses[0], region_shape=(8,))
    f.regions[0] = replace(f.regions[0], source=replace(f.regions[0].source, details={
        **dict(f.regions[0].source.details), 'workload_value_schema': '1',
        'workload_input_values': {'offset': descriptor(1, 12), 'other': descriptor(2, 0)},
    }))
    semantic = f.semantic()
    facts = SimpleNamespace(semantic=semantic, accesses={a.id: a for a in semantic.accesses},
                            buffers={b.id: b for b in semantic.buffers})
    result = project_copy_valid_regions(semantic.operations[0], facts, {}, {'read': 32})
    assert result[0].valid_bytes == 16  # [12,20) intersects [0,16) in four int32 values.


def test_replay_rejects_conflicting_unambiguous_override():
    f = scalar_fixture(("n", "m", "q"))
    f.regions[0] = replace(f.regions[0], source=replace(f.regions[0].source, details={
        **dict(f.regions[0].source.details), 'workload_parameters': {'n': 3}}))
    with pytest.raises(SourceValueError, match="conflicting replay"):
        replay_workload_resolver(f.semantic(), {'n': 4})


class Parameter:
    def __init__(self, name, dtype='int32'):
        self.name, self.dtype = name, dtype


def test_runtime_abi_uses_original_positions_even_across_automatic_output():
    from tools.tileops_cases.fixture_values import launch_arguments
    a, p, out, q, r = [Parameter(x) for x in ('a', 'alpha', 'out', 'alpha', 'alpha')]
    prim = SimpleNamespace(params=[a, p, out, q, r], buffer_map={a: object(), out: object()})
    case = {'input_values': {'x': descriptor(1, 3), 'y': descriptor(3, 7), 'z': descriptor(4, 11)},
            'runtime_scalars': {'x': 3, 'y': 7, 'z': 11}}
    assert launch_arguments(case, prim, [2], ['A']) == ('A', 3, 7, 11)
    with pytest.raises(ValueError, match='ambiguous'):
        launch_arguments({'runtime_scalars': {'alpha': 3}}, prim, [2], ['A'])
    with pytest.raises(ValueError, match='differ'):
        launch_arguments({**case, 'runtime_scalars': {'x': 4, 'y': 7, 'z': 11}}, prim, [2], ['A'])


def test_binding_context_keeps_equal_and_different_homonyms_by_position():
    from tilesight_for_tilelang.model.graph.regions import build_source_binding_context
    for values in ((3, 7, 11), (3, 3, 3)):
        params = [Parameter('alpha') for _ in values]
        source = SimpleNamespace(bundle=SimpleNamespace(semantic=scalar_fixture().semantic()))
        context = build_source_binding_context(source, prim_func=SimpleNamespace(params=params, buffer_map={}),
                                               runtime_arguments=values)
        assert 'alpha' not in context.scalar_values
        assert [x.parameter_index for x in context.positional_scalars] == [0, 1, 2]
        assert [x.value for x in context.positional_scalars] == list(values)


def test_runtime_descriptor_labels_never_fall_back_to_parameter_names():
    from tools.tileops_cases.fixture_values import launch_arguments
    prim = SimpleNamespace(params=[Parameter('n'), Parameter('m')], buffer_map={})
    case = {'input_values': {'n': descriptor(1, 7)}, 'runtime_scalars': {'n': 7}}
    with pytest.raises(ValueError, match='missing explicit runtime scalar'):
        launch_arguments(case, prim, [], [])
    case = {'input_values': {'n': descriptor(1, 7), 'm': descriptor(0, 3)},
            'runtime_scalars': {'n': 7, 'm': 3}}
    assert launch_arguments(case, prim, [], []) == (3, 7)


def test_factory_descriptor_objects_are_not_scalar_name_bindings():
    semantic = scalar_fixture().semantic()
    values = {'alpha': descriptor(1, 3), 'other': descriptor(2, 7)}
    query, _ = bound(semantic, values, parameters=values)
    assert query.evaluate('p1', 'root').exact == 3
    assert query.evaluate('p2', 'root').exact == 7


def test_runtime_name_projection_does_not_conflate_shape_and_scalar():
    from tilesight_for_tilelang.model.graph.regions import build_source_binding_context
    f = scalar_fixture(('n', 'm', 'q'))
    f.expr('shape_n', 'var:n', details={'external_symbol_name': 'n',
                                     'shape_parameter_index': 0, 'shape_dimension': 0})
    source = SimpleNamespace(bundle=SimpleNamespace(semantic=f.semantic()))
    buffer, n = Parameter('buffer'), Parameter('n')
    prim = SimpleNamespace(params=[buffer, n], buffer_map={buffer: object()})
    context = build_source_binding_context(source, prim_func=prim, runtime_arguments=(object(), 3))
    assert 'n' not in context.scalar_values
    assert context.positional_scalars[0].parameter_index == 1
    assert bound(f.semantic(), {'value': descriptor(1, 3)}, context.scalar_values)[0].evaluate('p1', 'root').exact == 3


def test_public_api_passes_positional_runtime_scalars_to_shared_parser(monkeypatch):
    from tilesight_for_tilelang.model import api
    semantic = scalar_fixture().semantic()
    source = SimpleNamespace(bundle=SimpleNamespace(semantic=semantic))
    params = [Parameter('buffer'), *(Parameter('alpha') for _ in range(3))]
    prim = SimpleNamespace(params=params, buffer_map={params[0]: object()})
    monkeypatch.setattr(api, 'capture_kernel_ir', lambda *a, **k: SimpleNamespace(
        middle_prim_func=prim,
        compile_identity_json='{"target":{"arch":"sm_90"}}'))
    monkeypatch.setattr(api, 'build_source_dag', lambda *a, **k: source)
    class ReachedValues(Exception):
        pass
    def prepare(source, parameters, inputs):
        query, records = bound(semantic, inputs, parameters)
        assert [query.evaluate(f'p{i}', 'root').exact for i in (1, 2, 3)] == [3, 7, 11]
        assert {r['parameter_index'] for r in records} == {1, 2, 3}
        raise ReachedValues
    from tilesight_for_tilelang.model import input_preparation
    monkeypatch.setattr(input_preparation, 'prepare_source_values', prepare)
    monkeypatch.setattr(api, 'schedule_source_dag', lambda *a, **k: pytest.fail('unexpected cost evaluation'))
    with pytest.raises(ReachedValues):
        api.profile_source_primfunc(prim, kernel_id='identity', model_parameters={},
                                   runtime_arguments=(object(), 3, 7, 11))
    with pytest.raises(SourceValueError, match='conflicting'):
        api.profile_source_primfunc(prim, kernel_id='identity', model_parameters={},
            runtime_arguments=(object(), 3, 7, 11), input_values={'given': descriptor(1, 4)})


@pytest.mark.parametrize('case_id', [
    'mhc-pre', 'unmapped-mha-decode-nosplit-8192', 'unmapped-mha-decode-split-8192',
])
def test_pinned_tileops_parameter_identity_and_uncompiled_runtime_abi(case_id):
    pytest.importorskip('tilelang')
    root = Path(__file__).resolve().parents[1]
    environment = {
        **os.environ,
        'PYTHONPATH': os.pathsep.join(str(path) for path in (
            root / 'src', root / 'runtime' / 'src', root,
        )),
    }
    result = subprocess.run(
        [sys.executable, '-c',
         'import sys; from tests.test_scalar_parameter_identity import '
         '_assert_pinned_tileops_parameter_identity_and_uncompiled_runtime_abi; '
         '_assert_pinned_tileops_parameter_identity_and_uncompiled_runtime_abi(sys.argv[1])',
         case_id],
        cwd=root, env=environment, text=True, capture_output=True, timeout=300,
    )
    assert result.returncode == 0, (
        f'{case_id}: isolated identity/ABI check exited {result.returncode}\n'
        f'{result.stdout}\n{result.stderr}'
    )


def _assert_pinned_tileops_parameter_identity_and_uncompiled_runtime_abi(case_id):
    from tools.tileops_cases.run import find_case
    from tools.tileops_cases.core import build_source
    from tools.tileops_cases.fixture_values import launch_arguments
    from tilesight_for_tilelang.model.analysis import build_source_dag

    case, _ = find_case(case_id)
    jit, prim = build_source(case)
    source = build_source_dag(prim, kernel_id=case_id)
    query, records = bound(source.bundle.semantic, case['input_values'])
    selected = {r['parameter_index']: r['value'] for r in records if 'buffer_fact_id' not in r}
    if case_id == 'mhc-pre':
        assert set(selected) == {5, 6, 7, 11, 12}
    else:
        assert selected == {3: 8192}
    for expr in source.bundle.semantic.expressions:
        index = expr.source.details.get('parameter_index')
        if index in selected:
            assert query.evaluate(expr.id, source.bundle.semantic.root_region_id).exact == selected[index]
    outputs = {i if i >= 0 else len(prim.params) + i for i in jit.out_idx}
    tensors = [object() for i, p in enumerate(prim.params) if p in prim.buffer_map and i not in outputs]
    arguments = launch_arguments(case, prim, outputs, tensors)
    original_indices = [i for i in range(len(prim.params)) if i not in outputs]
    for index, value in selected.items():
        assert arguments[original_indices.index(index)] == value
