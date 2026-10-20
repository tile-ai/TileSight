"""Loop state is interpreted symbolically and exported only through a proof."""

import pytest

from conftest import needs_tilelang
from tilesight_for_tilelang.errors import Refusal
from tilesight_for_tilelang.semantics.context import ExpressionContext
from tilesight_for_tilelang.semantics.contracts import CtaTrips
from tilesight_for_tilelang.semantics.loops import LoopState
from tilesight_for_tilelang.semantics.structure import extract_structure

pytestmark = needs_tilelang


def fixture():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.analyze import _Walker
    t = tvm.tirx
    x = t.decl_buffer((1,), "int32", name="x", scope="local.var")
    k = t.Var("k", "int32")
    env = ExpressionContext({})
    env.assign_scalar(x, t.IntImm("int32", 5))
    walker = _Walker.__new__(_Walker)
    walker.tirx, walker.env, walker.data_vars = t, env, set()
    walker.loop_stack, walker.loop_vars, walker.loop_extents = [], {}, {}
    walker.thread_var, walker.thread_extent, walker.thread_select = None, 1, None
    walker.counter, walker.grid, walker.grid_tags = 0, [], {}
    observed = []
    walker._evaluate = lambda value, actor, out: observed.append(walker.env.subst(value))
    return t, x, k, env, walker, observed


def run(walker, statement):
    output = []
    walker._stmt(extract_structure(statement), None, output)
    return output


def at(t, env, expr, var, value):
    expr = t.stmt_functor.substitute(expr, {var: t.IntImm(var.dtype, value)})
    return env.const(expr, "sample")


@pytest.mark.parametrize("start,n,delta", [(0, 4, 1), (7, 4, 3), (5, 3, -2), (0, 1000000, 2)])
def test_counter_reads_before_and_after_update_and_known_exit(start, n, delta):
    t, x, k, env, walker, seen = fixture()
    load = t.BufferLoad(x, [0])
    rhs = load + delta if delta >= 0 else load - (-delta)
    body = t.SeqStmt([t.Evaluate(load), t.BufferStore(x, rhs, [0]), t.Evaluate(load)])
    output = run(walker, t.For(k, start, n, t.ForKind.SERIAL, body))
    assert len(seen) == 2 and len(output) == 1  # independent of the trip count
    assert at(t, env, seen[0], k, start + n - 1) == 5 + (n - 1) * delta
    assert at(t, env, seen[1], k, start + n - 1) == 5 + n * delta
    assert env.const(load, "loop exit") == 5 + n * delta
    assert k not in env.ranges and k not in env.vmap and not walker.loop_stack


def test_zero_iterations_do_not_visit_or_mutate():
    t, x, k, env, walker, seen = fixture()
    body = t.SeqStmt([t.BufferStore(x, t.IntImm("int32", 9), [0]), t.Evaluate(999)])
    assert run(walker, t.For(k, 4, 0, t.ForKind.SERIAL, body)) == []
    assert not seen and k not in env.ranges
    assert env.const(t.BufferLoad(x, [0]), "zero exit") == 5


def test_one_iteration_executes_multiple_updates_from_the_entry():
    t, x, k, env, walker, seen = fixture()
    load = t.BufferLoad(x, [0])
    body = t.SeqStmt([t.BufferStore(x, load + 2, [0]), t.BufferStore(x, load * 3, [0]), t.Evaluate(load)])
    run(walker, t.For(k, 7, 1, t.ForKind.SERIAL, body))
    assert env.const(load, "one exit") == 21 and env.const(seen[0], "body") == 21


def test_overwrite_of_loop_index_has_last_iteration_exit():
    t, x, k, env, walker, seen = fixture()
    run(walker, t.For(k, 7, 4, t.ForKind.SERIAL, t.BufferStore(x, 2 * k + 1, [0])))
    assert env.const(t.BufferLoad(x, [0]), "exit") == 21
    assert k not in env.ranges


def test_multiple_self_updates_are_unknown_not_one_iteration_result():
    t, x, k, env, walker, seen = fixture()
    load = t.BufferLoad(x, [0])
    body = t.SeqStmt([t.BufferStore(x, load + 1, [0]), t.BufferStore(x, load + 1, [0])])
    run(walker, t.For(k, 0, 4, t.ForKind.SERIAL, body))
    assert env.const(t.IntImm("int32", 7), "unrelated") == 7
    with pytest.raises(Refusal) as error:
        env.const(load, "unsupported exit")
    assert error.value.code == "SCALAR_STATE_UNRESOLVED"


def test_conditional_update_does_not_keep_the_old_constant():
    t, x, k, env, walker, seen = fixture()
    tx = t.Var("tx", "int32")
    walker.thread_var, walker.thread_extent = tx, 256
    body = t.IfThenElse(tx < 128, t.BufferStore(x, t.BufferLoad(x, [0]) + 1, [0]), None)
    run(walker, t.For(k, 0, 3, t.ForKind.SERIAL, body))
    with pytest.raises(Refusal, match="SCALAR_STATE_UNRESOLVED"):
        env.const(t.BufferLoad(x, [0]), "exit")


def test_consecutive_loops_use_the_previous_exit_as_their_entry():
    t, x, k, env, walker, seen = fixture()
    j = t.Var("j", "int32")
    load = t.BufferLoad(x, [0])
    run(walker, t.SeqStmt([t.For(k, 0, 4, t.ForKind.SERIAL, t.BufferStore(x, load + 2, [0])),
                          t.For(j, 3, 3, t.ForKind.SERIAL, t.BufferStore(x, load - 1, [0]))]))
    assert env.const(load, "two exits") == 10
    assert k not in env.ranges and j not in env.ranges


def test_three_nested_scopes_with_independent_inner_initialization():
    t, x, k, env, walker, seen = fixture()
    j, z = t.Var("j", "int32"), t.Var("z", "int32")
    a = t.Var("a", "int32")
    load = t.BufferLoad(x, [0])
    inner = t.For(z, 2, 3, t.ForKind.SERIAL, t.BufferStore(x, load + 1, [0]))
    middle = t.For(j, 4, 2, t.ForKind.SERIAL, t.SeqStmt([t.Bind(a, k + j), t.BufferStore(x, a, [0]), inner]))
    run(walker, t.For(k, 6, 2, t.ForKind.SERIAL, middle))
    assert env.const(load, "nested exit") == 7 + 5 + 3
    assert not env.ranges and a not in env.vmap


def test_nested_unique_syntactic_update_is_not_once_per_outer_iteration():
    t, x, k, env, walker, seen = fixture()
    j = t.Var("j", "int32")
    body = t.For(j, 0, 3, t.ForKind.SERIAL, t.BufferStore(x, t.BufferLoad(x, [0]) + 1, [0]))
    run(walker, t.For(k, 0, 4, t.ForKind.SERIAL, body))
    with pytest.raises(Refusal, match="SCALAR_STATE_UNRESOLVED"):
        env.const(t.BufferLoad(x, [0]), "no composed recurrence proof")


def test_unknown_required_inside_loop_is_rejected():
    t, x, k, env, walker, seen = fixture()
    load = t.BufferLoad(x, [0])
    body = t.SeqStmt([t.Evaluate(load), t.BufferStore(x, load * 2, [0])])
    with pytest.raises(Refusal, match="SCALAR_STATE_UNRESOLVED"):
        run(walker, t.For(k, 0, 4, t.ForKind.SERIAL, body))
    assert walker.env is env and not walker.loop_stack
    assert env.const(load, "unchanged parent on failure") == 5


def test_dynamic_trip_count_does_not_invent_a_scalar_exit():
    t, x, k, env, walker, seen = fixture()
    n = t.Var("n", "int32")
    tree = extract_structure(t.For(k, 0, n, t.ForKind.SERIAL, t.BufferStore(x, t.IntImm("int32", 8), [0])))
    state = LoopState(env, tree, 0, CtaTrips(n))
    child = state.begin()
    child.assign_scalar(x, t.IntImm("int32", 8))
    state.finish()
    with pytest.raises(Refusal, match="SCALAR_STATE_UNRESOLVED"):
        env.const(t.BufferLoad(x, [0]), "maybe zero trips")


def test_parallel_control_state_is_not_a_temporal_recurrence():
    t, x, k, env, walker, seen = fixture()
    with pytest.raises(Refusal) as error:
        run(walker, t.For(k, 0, 4, t.ForKind.PARALLEL, t.BufferStore(x, t.BufferLoad(x, [0]) + 1, [0])))
    assert error.value.code == "PARALLEL_STATE_UNSUPPORTED"
    assert env.const(t.BufferLoad(x, [0]), "unchanged") == 5


def test_address_escape_prevents_a_store_only_recurrence_proof():
    t, x, k, env, walker, seen = fixture()
    body = t.SeqStmt([t.Evaluate(t.call_extern("int32", "mutate", x.data)),
                      t.BufferStore(x, t.BufferLoad(x, [0]) + 1, [0])])
    with pytest.raises(Refusal, match="SCALAR_STATE_UNSUPPORTED"):
        run(walker, t.For(k, 0, 4, t.ForKind.SERIAL, body))


def test_slot_selection_proves_same_invariant_in_range_selector():
    t, x, k, env, walker, seen = fixture()
    env.assign_scalar(x, t.IntImm("int32", 2))
    load = t.BufferLoad(x, [0])
    loop = t.For(k, 0, 4, t.ForKind.SERIAL, t.SeqStmt([
        t.IfThenElse(k == load, t.Evaluate(k), None), t.IfThenElse(load == k, t.Evaluate(k + 1), None)]))
    assert walker._slot_select(extract_structure(loop), None, [], 0, 4)
    assert [env.const(value, "selected") for value in seen] == [2, 3]
    assert k not in env.vmap and k not in env.ranges


@pytest.mark.parametrize("kind", ["mutated", "different", "outside", "loop_dependent"])
def test_slot_selection_does_not_collapse_unproven_selectors(kind):
    t, x, k, env, walker, seen = fixture()
    env.assign_scalar(x, t.IntImm("int32", 0))
    selector = t.BufferLoad(x, [0])
    action = t.Evaluate(k)
    if kind == "mutated":
        action = t.BufferStore(x, selector + 1, [0])
    elif kind == "outside":
        selector = t.IntImm("int32", 4)
    elif kind == "loop_dependent":
        selector = k % 4
    body = t.IfThenElse(k == selector, action, None)
    if kind == "different":
        body = t.SeqStmt([body, t.IfThenElse(k == 1, t.Evaluate(k), None)])
    loop = t.For(k, 0, 4, t.ForKind.SERIAL, body)
    assert not walker._slot_select(extract_structure(loop), None, [], 0, 4)
    assert not seen and env.const(t.BufferLoad(x, [0]), "unchanged") == 0


def test_element_loop_nonzero_start_is_added_once_and_range_does_not_leak():
    t, x, k, env, walker, seen = fixture()
    output = t.decl_buffer((16,), "float32", scope="local")
    stores = []
    walker._flatten(extract_structure(t.For(k, 5, 3, t.ForKind.SERIAL,
                    t.BufferStore(output, t.Cast("float32", k), [k]))), None, [], stores)
    store = stores[0]
    lane = store.lanes[0][0]
    index = store.context.subst(store.statement.indices[0])
    assert at(t, env, index, lane, 0) == 5 and at(t, env, index, lane, 2) == 7
    assert not lane.same_as(k) and not env.ranges and k not in env.vmap


def test_empty_element_loop_produces_no_stores():
    t, x, k, env, walker, seen = fixture()
    output = t.decl_buffer((16,), "float32", scope="local")
    stores = []
    walker._flatten(extract_structure(t.For(k, 5, 0, t.ForKind.SERIAL,
                    t.BufferStore(output, t.FloatImm("float32", 1), [k]))), None, [], stores)
    assert stores == [] and not env.ranges


def test_nested_zero_trip_loop_does_not_invalidate_outer_state():
    t, x, k, env, walker, seen = fixture()
    j = t.Var("j", "int32")
    inner = t.For(j, 0, 0, t.ForKind.SERIAL, t.BufferStore(x, t.BufferLoad(x, [0]) + 1, [0]))
    run(walker, t.For(k, 0, 4, t.ForKind.SERIAL, inner))
    assert env.const(t.BufferLoad(x, [0]), "unchanged") == 5


def test_existing_storage_declaration_exports_loop_exit():
    t, x, k, env, walker, seen = fixture()
    body = t.SeqStmt([t.DeclBuffer(x), t.BufferStore(x, t.IntImm("int32", 8), [0])])
    run(walker, t.For(k, 0, 4, t.ForKind.SERIAL, body))
    assert env.const(t.BufferLoad(x, [0]), "existing storage exit") == 8


def test_loop_local_allocation_does_not_export_state():
    t, x, k, env, walker, seen = fixture()
    local = t.decl_buffer((1,), "int32", name="inner", scope="local.var")
    body = t.SeqStmt([t.AllocBuffer(local), t.BufferStore(local, t.IntImm("int32", 8), [0])])
    run(walker, t.For(k, 0, 4, t.ForKind.SERIAL, body))
    assert local.data not in env.loads and local.data not in env.unknown_loads
    assert env.const(t.BufferLoad(x, [0]), "outer storage") == 5


@pytest.mark.parametrize("scalar_dtype,loop_dtype", [("uint8", "int32"), ("int32", "int64")])
def test_unsupported_recurrence_types_refuse_without_leaking_tvm_errors(scalar_dtype, loop_dtype):
    t, _, _, env, walker, seen = fixture()
    x = t.decl_buffer((1,), scalar_dtype, name="narrow", scope="local.var")
    k = t.Var("k", loop_dtype)
    env.assign_scalar(x, t.IntImm(scalar_dtype, 5))
    body = t.BufferStore(x, t.BufferLoad(x, [0]) + t.IntImm(scalar_dtype, 1), [0])
    with pytest.raises(Refusal) as error:
        run(walker, t.For(k, t.IntImm(loop_dtype, 0), t.IntImm(loop_dtype, 4), t.ForKind.SERIAL, body))
    assert error.value.code == "SCALAR_STATE_UNSUPPORTED"
    assert env.const(t.BufferLoad(x, [0]), "unchanged") == 5


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_subtracting_minimum_integer_does_not_widen_recurrence(dtype):
    t, _, _, env, walker, seen = fixture()
    x = t.decl_buffer((1,), dtype, name="counter", scope="local.var")
    k = t.Var("k", dtype)
    env.assign_scalar(x, t.IntImm(dtype, 5))
    delta = t.IntImm(dtype, -(1 << (int(dtype[3:]) - 1)))
    body = t.BufferStore(x, t.Sub(t.BufferLoad(x, [0]), delta), [0])
    with pytest.raises(Refusal, match="SCALAR_STATE_UNSUPPORTED"):
        run(walker, t.For(k, t.IntImm(dtype, 0), t.IntImm(dtype, 4), t.ForKind.SERIAL, body))


@pytest.mark.parametrize("inside", [False, True])
def test_address_alias_cannot_hide_escape_in_nested_call(inside):
    t, x, k, env, walker, seen = fixture()
    del walker._evaluate  # exercise the production visitor, not the observation hook
    p, q = t.Var("p", "handle"), t.Var("q", "handle")
    if not inside:
        # The shared context now rejects pointer bindings before loop analysis.
        with pytest.raises(Refusal, match="ADDRESS_BINDING_UNSUPPORTED"):
            env.bind_value(p, x.data)
        assert p not in env.vmap
        assert env.const(t.BufferLoad(x, [0]), "unchanged") == 5
        return
    statements = [t.Bind(p, x.data), t.Bind(q, p)] if inside else []
    statements += [t.Evaluate(t.Cast("int64", t.call_extern("int32", "mutate", q))),
                   t.BufferStore(x, t.BufferLoad(x, [0]) + 1, [0])]
    with pytest.raises(Refusal, match="SCALAR_STATE_UNSUPPORTED"):
        run(walker, t.For(k, 0, 4, t.ForKind.SERIAL, t.SeqStmt(statements)))
    assert env.const(t.BufferLoad(x, [0]), "unchanged") == 5


def test_noncall_evaluate_cannot_discard_nested_effects():
    t, x, k, env, walker, seen = fixture()
    del walker._evaluate
    with pytest.raises(Refusal, match="CALL_EFFECT_UNSUPPORTED"):
        run(walker, t.Evaluate(t.Cast("int64", t.call_extern("int32", "mutate"))))
    assert run(walker, t.Evaluate(t.IntImm("int32", 0))) == []


def test_address_alias_cycle_terminates_conservatively():
    from tilesight_for_tilelang.semantics.loops import escaped_scalars
    t, x, k, env, walker, seen = fixture()
    p, q = t.Var("p", "handle"), t.Var("q", "handle")
    tree = extract_structure(t.Evaluate(t.call_extern("int32", "mutate", p)))
    assert escaped_scalars(tree, {x.data: x}, {p: q, q: p}) == set()


@pytest.mark.parametrize("return_dtype", ["int32", "handle"])
@pytest.mark.parametrize("bound", [False, True])
def test_scalar_phase_is_not_a_storage_address_escape(return_dtype, bound):
    from tilesight_for_tilelang.semantics.loops import escaped_scalars
    t, x, k, env, walker, seen = fixture()
    phase = t.Var("phase", "int32")
    value = t.BufferLoad(x, [0]) % 2
    statements = [t.Bind(phase, value)] if bound else []
    statements.append(t.Evaluate(t.call_extern(return_dtype, "wait_phase", phase if bound else value)))
    tree = extract_structure(t.SeqStmt(statements) if len(statements) > 1 else statements[0])
    assert escaped_scalars(tree, {x.data: x}) == set()


@pytest.mark.parametrize("return_dtype", ["int32", "handle"])
def test_pointer_producing_call_in_entry_alias_is_an_escape(return_dtype):
    from tilesight_for_tilelang.semantics.loops import escaped_scalars
    t, x, k, env, walker, seen = fixture()
    p = t.Var("p", "handle")
    tree = extract_structure(t.Evaluate(t.call_extern(return_dtype, "mutate", p)))
    bindings = {p: t.call_intrin("handle", "tirx.address_of", t.BufferLoad(x, [0]))}
    assert escaped_scalars(tree, {x.data: x}, bindings) == {x.data}


def test_address_of_only_takes_the_target_storage_not_index_reads():
    from tilesight_for_tilelang.semantics.loops import escaped_scalars
    t, x, k, env, walker, seen = fixture()
    y = t.decl_buffer((1,), "int32", name="index", scope="local.var")
    pointer = t.call_intrin("handle", "tirx.address_of", t.BufferLoad(x, [t.BufferLoad(y, [0])]))
    tree = extract_structure(t.Evaluate(t.call_extern("int32", "mutate", pointer)))
    assert escaped_scalars(tree, {x.data: x, y.data: y}) == {x.data}


def test_extern_spelling_does_not_define_address_semantics():
    from tilesight_for_tilelang.semantics.loops import escaped_scalars
    t, x, k, env, walker, seen = fixture()
    tree = extract_structure(t.Evaluate(t.call_extern("handle", "tirx.address_of", t.BufferLoad(x, [0]))))
    assert escaped_scalars(tree, {x.data: x}) == set()
    del walker._evaluate
    with pytest.raises(Refusal, match="CALL_EFFECT_UNSUPPORTED"):
        walker._stmt(tree, None, [])
