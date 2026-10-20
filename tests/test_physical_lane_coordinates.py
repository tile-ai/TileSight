"""Actual physical lane origins, not names or a declared CTA multiplier."""
from dataclasses import replace
import pytest
from conftest import needs_tilelang
from test_access_facts import fixture
from test_vocabulary_adapter import collect, launch, nodes
from test_recursive_value_materialization import case
from tilesight_for_tilelang.semantics.dependencies.participation import bound_lane_coordinates
from tilesight_for_tilelang.semantics.dependencies.element_interchange import _canonical, _proof_axes

pytestmark = needs_tilelang


@pytest.mark.parametrize('fault', ['none', 'physical_var', 'interval', 'kind', 'count', 'duplicate', 'selection'])
def test_recorded_thread_coordinate_requires_exact_owner_and_interval(fault):
    from tilelang import tvm
    walker, adapter, source = case(physical=True)
    binding = next(n for n in nodes(source.root) if n.kind == 'binding')
    access = next(p for p in binding.products if p.kind == 'load').accesses[0]
    p = access.participation
    original, lane, start, count = p.lane_coordinates[0]
    if fault == 'physical_var':
        p = replace(p, physical_binding=tvm.tirx.Var(original.name, original.dtype))
    elif fault == 'interval':
        p = replace(p, physical_threads=(1, count + 1))
    elif fault in ('kind', 'count'):
        p = replace(p, lane_bindings=tuple((v, n - 1 if fault == 'count' else n,
            'parallel' if fault == 'kind' else kind) if v.same_as(lane) else (v, n, kind)
            for v, n, kind in p.lane_bindings))
    elif fault == 'duplicate':
        p = replace(p, lane_coordinates=p.lane_coordinates * 2)
    elif fault == 'selection':
        p = replace(p, thread_selection=(0, 2, count // 2))
    axes = tuple(a for a in binding.domain.axes if a.execution.endswith('_element'))
    result = bound_lane_coordinates(p, binding.domain, axes)
    assert (result is not None) == (fault == 'none')


def test_capture_and_consumers_keep_their_own_fresh_physical_lanes():
    from tilelang import tvm
    walker, adapter, source = case(physical=True)
    leaves = [n for n in nodes(source.root) if n.products]
    physical = [(n, a) for n in leaves for p in n.products for a in p.accesses if not a.storage.synthetic]
    lanes = [a.participation.lane_coordinates[0][1] for _, a in physical]
    assert len(lanes) == 3 and all(not a.same_as(b) for i, a in enumerate(lanes) for b in lanes[i+1:])
    canonical = []
    for n, a in physical:
        axes = tuple(axis for axis in n.domain.axes if axis.execution.endswith('_element'))
        c = _canonical(a, n, axes)
        assert c is not None
        assert len(_proof_axes(c, n, axes)) == 2
        canonical.append(c.normalized_expressions[0])
    assert all(tvm.arith.Analyzer().can_prove_equal(canonical[0], x) for x in canonical[1:])
    record, = adapter.values.produced.values()
    original_lane = record.value.access.participation.lane_coordinates[0][1]
    uses = [a for n in leaves if n.kind == 'store' for p in n.products for a in p.accesses
            if a.mode == 'read' and a.value == record.value.buffer.name]
    assert len(uses) == 2
    assert all(a.participation.lane_coordinates[0][1].same_as(original_lane) for a in uses)


def test_nonzero_contiguous_role_has_the_correct_inverse_coordinate():
    from tilelang import tvm
    t, w = fixture()
    bx, tx, i = [t.Var(n, 'int32') for n in ('bx', 'tx', 'i')]
    a = t.decl_buffer((128,), 'float32', name='a')
    s = t.decl_buffer((128,), 'float32', name='s', scope='shared')
    q = 64 * i + tx - 32
    body = t.IfThenElse(t.And(tx >= 32, tx < 96), t.For(i, 0, 2, t.ForKind.SERIAL,
        t.BufferStore(s, t.BufferLoad(a, [q]) * 2, [q])), None)
    adapter, source = collect(w, launch(t, bx, 'blockIdx.x', 1, launch(t, tx, 'threadIdx.x', 128, body)))
    node = next(n for n in nodes(source.root) if n.products)
    load = next(p for p in node.products if p.kind == 'load').accesses[0]
    original, lane, lo, count = load.participation.lane_coordinates[0]
    assert original.same_as(tx) and (lo, count) == (32, 64)
    axes = tuple(axis for axis in node.domain.axes if axis.execution.endswith('_element'))
    canonical = _canonical(load, node, axes)
    assert tvm.arith.Analyzer().can_prove_equal(canonical.normalized_expressions[0], q)
    assert tvm.arith.Analyzer().can_prove_equal(load.normalized_expressions[0], 64 * i + lane)
    assert load.executed_elements == 128


def test_parallel_logical_elements_do_not_gain_a_physical_thread_multiplier():
    walker, adapter, source = case()
    node = next(n for n in nodes(source.root) if n.kind == 'store')
    write = next(a for p in node.products for a in p.accesses if a.mode == 'write' and not a.storage.synthetic)
    axes = tuple(a for a in node.domain.axes if a.execution.endswith('_element'))
    c = _canonical(write, node, axes)
    assert len(_proof_axes(c, node, axes)) == 1
    assert write.executed_elements == 8 and write.participation.physical_threads == (0, 32)


def test_captured_per_thread_value_cannot_hide_repeated_physical_writes():
    from tilesight_for_tilelang.errors import Refusal
    t, w = fixture()
    bx, tx, i, v = t.Var('bx', 'int32'), t.Var('tx', 'int32'), t.Var('i', 'int32'), t.Var('v', 'float32')
    a = t.decl_buffer((128,), 'float32', name='a')
    s = t.decl_buffer((2,), 'float32', name='s', scope='shared')
    body = t.For(i, 0, 2, t.ForKind.SERIAL, t.SeqStmt([
        t.Bind(v, t.BufferLoad(a, [tx]) * 2), t.BufferStore(s, v + 1, [i])]))
    with pytest.raises(Refusal, match='PARALLEL_UNSUPPORTED: s is written by fewer lanes than run'):
        collect(w, launch(t, bx, 'blockIdx.x', 1, launch(t, tx, 'threadIdx.x', 128, body)))


def test_scratch_thread_coordinates_are_restored_on_exception(monkeypatch):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.materialization import materialize_expression
    t, w = fixture()
    tx = t.Var('tx', 'int32')
    w.thread_var, w.thread_extent = tx, 32
    w.env.bind_range(tx, tvm.ir.Range.from_min_extent(0, 32))
    s = t.decl_buffer((32,), 'float32', scope='shared', name='s')
    original, seen = (), []
    w._lane_coordinates = original
    def fail(*args, **kwargs):
        seen.append(w._lane_coordinates)
        raise RuntimeError('test failure after thread normalization')
    monkeypatch.setattr(w, '_element_access', fail)
    statement = t.BufferStore(s, t.Cast('float32', tx) + 1, [tx])
    with pytest.raises(RuntimeError, match='test failure'):
        materialize_expression(w, statement, statement.value, [], None, [])
    assert seen and seen[0][0][0].same_as(tx)
    assert w._lane_coordinates is original
