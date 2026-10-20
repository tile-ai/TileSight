"""Stored temporal coordinates are independent of range-aware queries."""
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.context import ExpressionContext
from tilesight_for_tilelang.semantics.loops import LoopState, refers
from tilesight_for_tilelang.semantics.structure import extract_structure
from tilesight_for_tilelang.errors import Refusal

pytestmark = needs_tilelang


def setup_loop(env=None, *, start=1, extent=1, name="k", body=None):
    from tilelang import tvm
    t = tvm.tirx
    env = env or ExpressionContext({})
    k = t.Var(name, "int32")
    tree = extract_structure(t.For(k, start, extent, t.ForKind.SERIAL,
                                  t.Evaluate(0) if body is None else body))
    state = LoopState(env, tree, start, extent)
    return t, k, state, state.begin()


@pytest.mark.parametrize("extent", [1, 2, 5])
def test_loop_alias_keeps_coordinate_while_queries_use_range(extent):
    t, k, state, env = setup_loop(extent=extent)
    slot = t.Var("slot", "int32")
    env.bind_value(slot, (k-1) % 2)
    assert k not in env.vmap
    assert refers(env.symbolic(slot), k)
    if extent == 1:
        assert env.const(k, "current coordinate") == 1
        assert env.const(slot, "actual slot") == 0
        assert env.const(k == 1, "condition") == 1
    assert refers(env.symbolic(slot), k)  # queries never rewrite definitions
    assert not state.entry.temporal_vars and k not in state.entry.ranges


def test_inner_exit_only_substitutes_the_exiting_coordinate():
    from tilelang import tvm
    t = tvm.tirx
    x = t.decl_buffer((1,), "int32", name="x", scope="local.var")
    i, j = t.Var("i", "int32"), t.Var("j", "int32")
    parent = ExpressionContext({})
    parent.assign_scalar(x, t.IntImm("int32", 0))
    inner_tree = extract_structure(t.For(j, 3, 4, t.ForKind.SERIAL,
                                         t.BufferStore(x, i+j, [0])))
    outer_tree = extract_structure(t.For(i, 7, 1, t.ForKind.SERIAL, inner_tree.statement))
    outer = LoopState(parent, outer_tree, 7, 1)
    outer_env = outer.begin()
    inner = LoopState(outer_env, inner_tree, 3, 4)
    child = inner.begin()
    child.assign_scalar(x, i+j)
    inner.finish()
    value = outer_env.symbolic(t.BufferLoad(x, [0]))
    assert refers(value, i) and not refers(value, j)
    assert outer_env.const(value, "inner exit") == 13
    outer.finish()
    assert parent.const(t.BufferLoad(x, [0]), "outer exit") == 13
    assert not parent.temporal_vars and not parent.ranges


def test_branch_join_preserves_symbolic_alias_and_private_state():
    t, k, _, env = setup_loop()
    x = t.decl_buffer((1,), "int32", name="x", scope="local.var")
    yes, no = env.fork(), env.fork()
    yes.assign_scalar(x, k % 2)
    no.assign_scalar(x, (k+1) % 2)
    env.merge_branches(k == 1, yes, no)
    value = env.symbolic(t.BufferLoad(x, [0]))
    assert refers(value, k)
    assert env.const(value, "actual branch") == 1


def test_known_contents_do_not_freeze_address_aliases():
    from tilelang import tvm
    t, k, _, env = setup_loop()
    a = t.decl_buffer((4,), "int32", name="input")
    env.contents[a.data] = ((4,), (10, 11, 12, 13))
    slot = t.Var("slot", "int32")
    env.bind_value(slot, t.BufferLoad(a, [k]))
    assert refers(env.symbolic(slot), k)
    assert env.const(slot, "known value") == 11
    assert tvm.ir.structural_equal(env.symbolic(slot), env.symbolic(k+10))
    with pytest.raises(Refusal, match="known-content substitution"):
        env.symbolic(t.BufferLoad(a, [k+4]))


def test_nested_range_uses_parent_value_without_erasing_parent_coordinate():
    t, k, _, env = setup_loop(start=3)
    n = env.const(k+2, "inner loop range")
    _, j, inner, child = setup_loop(env, start=0, extent=n, name="j")
    assert n == 5 and refers(child.symbolic(k+j), k) and refers(child.symbolic(k+j), j)
    inner.finish()
    assert refers(env.symbolic(k), k) and j not in env.temporal_vars


def test_recursive_scalar_export_preserves_parent_temporal_coordinate():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.dependencies.scalars import export
    t, k, _, env = setup_loop(start=3)
    x = t.decl_buffer((1,), "int32", name="x", scope="local.var")
    j = t.Var("j", "int32")
    child = env.fork()
    child.bind_range(j, tvm.ir.Range.from_min_extent(2, 1))
    child.temporal_vars.add(j)
    child.assign_scalar(x, k+j)
    result = export(env, child)
    value = result.symbolic(t.BufferLoad(x, [0]))
    assert refers(value, k) and not refers(value, j)
    assert result.const(value, "exit") == 5


def test_captured_barrier_address_and_phase_keep_iteration():
    from tilesight_for_tilelang.semantics.operations import capture_operand
    t, k, _, env = setup_loop()
    barrier = t.decl_buffer((2,), "uint64", scope="shared")
    pointer = capture_operand(t.BufferLoad(barrier, [k % 2]), env, address=True)
    phase = capture_operand((k // 2) % 2, env)
    assert refers(pointer.indices[0], k) and refers(phase, k)
    assert env.const(pointer.indices[0], "actual slot") == 1


def test_block_axis_alias_does_not_specialize_active_loop():
    from tilelang import tvm
    from test_loop_context import fixture, run
    t, _, k, env, walker, _ = fixture()
    axis_var = t.Var("block_axis", "int32")
    axis = t.IterVar(tvm.ir.Range.from_min_extent(0, 2), axis_var, 0)
    seen = []
    walker._evaluate = lambda value, actor, out: seen.append(walker.env.symbolic(value))
    block = t.SBlock([axis], [], [], "spatial", t.Evaluate(axis_var))
    statement = t.SBlockRealize([k % 2], t.const(True, "bool"), block)
    run(walker, t.For(k, 1, 1, t.ForKind.SERIAL, statement))
    assert len(seen) == 1 and refers(seen[0], k)
    assert axis_var not in env.vmap and not env.temporal_vars


def test_thread_index_projection_retains_temporal_store_coordinate():
    from tilelang import tvm
    from test_access_facts import fixture
    t, w = fixture()
    k, tx = t.Var("k", "int32"), t.Var("tx", "int32")
    w.env.temporal_vars.add(k)
    w.env.bind_range(k, tvm.ir.Range.from_min_extent(1, 1))
    w.env.bind_range(tx, tvm.ir.Range.from_min_extent(0, 32))
    w.thread_var, w.thread_extent = tx, 32
    target = t.decl_buffer((2, 32), "float32", name="out")
    captured = []
    # Observe the real element front-end immediately after thread projection.
    # Stop before unrelated target storage admissibility/cost decisions.
    class Observed(Exception):
        pass
    def target_boundary(store, indices, lanes, actor):
        captured.extend(indices)
        raise Observed()
    w._element_target = target_boundary
    statement = t.BufferStore(target, t.FloatImm("float32", 1), [k, tx])
    with pytest.raises(Observed):
        w._elementwise(statement, statement.value, [], None, [])
    assert refers(captured[0], k)
    assert w.env.const(captured[0], "actual index") == 1


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_protocol_integer_is_a_query_in_the_original_event_domain(dtype):
    from dataclasses import replace
    from types import SimpleNamespace
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.contracts import ParticipationDomain, SourceLoop, SourceRef
    from tilesight_for_tilelang.semantics.protocols import integer, wgmma_wait
    t = tvm.tirx
    k = t.Var("k", dtype)
    tx = t.Var("tx", "int32")
    loop = SourceLoop(SourceRef(("loop",)), k, 1, 1)
    event = SimpleNamespace(owning_loops=(loop,), participation=ParticipationDomain(
        physical_threads=(0, 128), physical_binding=tx))
    keep = k-t.IntImm(dtype, 1)
    event.call = SimpleNamespace(name="tl.tileop.wgmma_gemm",
        operands=tuple(keep if i == 15 else 0 for i in range(19)))
    assert wgmma_wait(event) == 0 and integer(128*k, event) == 128
    assert refers(keep, k)
    with pytest.raises(Refusal):
        integer(keep)
    event.owning_loops = (replace(loop, start=2),)
    assert integer(keep, event) == 1  # no cached representative from the first event
    event.owning_loops = (replace(loop, extent=2),)
    with pytest.raises(Refusal):
        integer(keep, event)
    with pytest.raises(Refusal):
        integer(tx, event)
    assert integer(k-k, event) == 0
