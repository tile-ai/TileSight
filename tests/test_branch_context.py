"""Private scalar state and lexical bindings are scoped, not traversal-global."""

import pytest

from conftest import needs_tilelang
from tilesight_for_tilelang.errors import Refusal
from tilesight_for_tilelang.semantics.context import ExpressionContext
from tilesight_for_tilelang.semantics.structure import extract_structure

pytestmark = needs_tilelang


def setup_state():
    from tilelang import tvm
    t = tvm.tirx
    x = t.decl_buffer((1,), "int32", name="x", scope="local.var")
    tx = t.Var("tx", "int32")
    context = ExpressionContext({})
    context.assign_scalar(x, t.IntImm("int32", 5))
    return t, x, tx, context


def value_at(context, buffer, thread, index):
    from tilelang import tvm
    expr = context.subst(tvm.tirx.BufferLoad(buffer, [0]))
    expr = tvm.tirx.stmt_functor.substitute(expr, {thread: tvm.tirx.IntImm("int32", index)})
    return int(context.analyzer.simplify(expr))


def test_forks_are_independent_and_missing_else_retains_entry():
    t, x, tx, parent = setup_state()
    yes, no = parent.fork(), parent.fork()
    yes.assign_scalar(x, t.IntImm("int32", 9))
    assert no.const(t.BufferLoad(x, [0]), "x") == 5
    parent.merge_branches(tx < 128, yes, no)
    assert value_at(parent, x, tx, 0) == 9
    assert value_at(parent, x, tx, 200) == 5


def test_equal_branch_values_remain_constant():
    t, x, tx, parent = setup_state()
    yes, no = parent.fork(), parent.fork()
    for branch in (yes, no):
        branch.assign_scalar(x, t.IntImm("int32", 7))
    parent.merge_branches(tx < 128, yes, no)
    assert parent.const(t.BufferLoad(x, [0]), "x") == 7


def test_unknown_write_is_not_treated_as_an_unwritten_arm():
    t, x, tx, parent = setup_state()
    yes = parent.fork()
    yes.invalidate_scalar(x, "unsupported update")
    parent.merge_branches(tx < 128, yes, parent)
    assert x.data in parent.writes and x.data not in parent.loads
    assert parent.const(t.IntImm("int32", 4), "unrelated") == 4
    with pytest.raises(Refusal) as error:
        parent.const(t.BufferLoad(x, [0]), "required scalar")
    assert error.value.code == "SCALAR_STATE_UNRESOLVED"


def test_undefined_reachable_arm_is_unknown_but_unreachable_arm_is_not():
    t, x, tx, parent = setup_state()
    uninitialized = ExpressionContext({})
    yes = parent.fork()
    uninitialized.merge_branches(tx < 128, yes, uninitialized)
    with pytest.raises(Refusal):
        uninitialized.const(t.BufferLoad(x, [0]), "x")
    parent.merge_branches(tx < 128, yes, None)
    assert parent.const(t.BufferLoad(x, [0]), "x") == 5


def test_lexical_exit_keeps_resolved_scalar_rhs_not_local_binding():
    t, x, tx, parent = setup_state()
    local = t.Var("local", "int32")
    with parent.lexical_scope():
        parent.bind_value(local, t.IntImm("int32", 11))
        parent.assign_scalar(x, local + 2)
    assert local not in parent.vmap
    assert parent.const(t.BufferLoad(x, [0]), "x") == 13


def test_fork_replays_ranges_without_mutating_parent_analyzer():
    from tilelang import tvm
    t, x, tx, parent = setup_state()
    other = t.Var("other", "int32")
    parent.bind_range(tx, tvm.ir.Range.from_min_extent(0, 32))
    child = parent.fork()
    assert int(child.analyzer.simplify(tx < 32)) == 1
    child.bind_range(other, tvm.ir.Range.from_min_extent(0, 4))
    assert other not in parent.ranges
    assert not isinstance(parent.analyzer.simplify(other < 4), t.IntImm)


@pytest.mark.parametrize("scope,shape", [("shared", (1,)), ("global", (1,)), ("local.var", (2,))])
def test_non_private_or_non_scalar_storage_is_not_joined(scope, shape):
    t, _, _, parent = setup_state()
    buffer = t.decl_buffer(shape, "int32", scope=scope)
    with pytest.raises(Refusal) as error:
        parent.assign_scalar(buffer, t.IntImm("int32", 0))
    assert error.value.code == "SCALAR_STATE_UNSUPPORTED"
    assert buffer.data not in parent.loads


def walker_for(context, t, tx):
    from tilesight_for_tilelang.semantics.analyze import _Walker
    walker = _Walker.__new__(_Walker)
    walker.tirx, walker.env = t, context
    walker.thread_var, walker.thread_extent = tx, 256
    walker.thread_select, walker.ws = None, False
    walker.data_vars, walker.loop_stack = set(), []
    walker.loop_vars, walker.loop_extents, walker.counter = {}, {}, 0
    walker._evaluate = lambda value, actor, out: None
    return walker


def test_walker_branches_start_from_same_state():
    t, x, tx, parent = setup_state()
    node = t.IfThenElse(tx < 128, t.BufferStore(x, t.IntImm("int32", 10), [0]),
                        t.BufferStore(x, t.BufferLoad(x, [0]) + 1, [0]))
    walker = walker_for(parent, t, tx)
    walker._stmt(extract_structure(node), None, [])
    assert value_at(parent, x, tx, 0) == 10
    assert value_at(parent, x, tx, 200) == 6  # not 11 from visiting then first


def test_unproven_loop_update_invalidates_the_incoming_constant():
    t, x, tx, parent = setup_state()
    walker = walker_for(parent, t, tx)
    node = t.IfThenElse(tx < 128, t.BufferStore(x, t.BufferLoad(x, [0]) + 2, [0]), None)
    node = t.For(t.Var("k", "int32"), 0, 4, t.ForKind.SERIAL, node)
    walker._stmt(extract_structure(node), None, [])
    with pytest.raises(Refusal) as error:
        parent.const(t.BufferLoad(x, [0]), "x after branch")
    assert error.value.code == "SCALAR_STATE_UNRESOLVED"


def test_unknown_effectful_call_is_not_silently_stored_as_a_value():
    t, x, tx, parent = setup_state()
    walker = walker_for(parent, t, tx)
    call = t.call_extern("int32", "unknown_atomic", 1)
    with pytest.raises(Refusal) as error:
        walker._store(t.BufferStore(x, call, [0]), None, [])
    assert error.value.code == "CALL_EFFECT_UNSUPPORTED"
    assert parent.const(t.BufferLoad(x, [0]), "unchanged after refusal") == 5


def test_flatten_keeps_a_snapshot_at_each_store_and_restores_bind_scope():
    t, x, tx, parent = setup_state()
    walker = walker_for(parent, t, tx)
    a, b = t.Var("a", "int32"), t.Var("b", "int32")
    target = t.decl_buffer((2,), "int32", name="output", scope="local")
    node = t.SeqStmt([t.Bind(a, t.IntImm("int32", 3)), t.BufferStore(target, a, [0]),
                      t.Bind(b, a + 4), t.BufferStore(target, b, [1])])
    stores = []
    walker._flatten(extract_structure(node), None, [], stores)
    first, second = stores
    assert first.context is not second.context and first.context is not parent
    assert first.context.const(first.value, "first") == 3
    assert second.context.const(second.value, "second") == 7
    assert b not in first.context.vmap
    assert first.source.node_id == "stmt:root/item:1"
    assert second.source.node_id == "stmt:root/item:3"
    assert a not in parent.vmap and b not in parent.vmap


@pytest.mark.parametrize("binding", [False, True])
def test_uninitialized_read_is_not_repaired_by_a_future_write(binding):
    t, x, tx, parent = setup_state()
    y = t.decl_buffer((1,), "int32", name="y", scope="local.var")
    a = t.Var("a", "int32")
    if binding:
        parent.bind_value(a, t.BufferLoad(y, [0]))
        required = a
    else:
        parent.assign_scalar(x, t.BufferLoad(y, [0]))
        required = t.BufferLoad(x, [0])
    parent.assign_scalar(y, t.IntImm("int32", 7))
    assert parent.const(t.IntImm("int32", 3), "unrelated") == 3
    with pytest.raises(Refusal) as error:
        parent.const(required, "old y")
    assert error.value.code == "SCALAR_STATE_UNRESOLVED"
    assert parent.const(t.BufferLoad(y, [0]), "new y") == 7


def test_unknown_snapshot_survives_fork_and_branch_merge_without_poisoning_other_state():
    t, x, tx, parent = setup_state()
    y = t.decl_buffer((1,), "int32", name="y", scope="local.var")
    yes = parent.fork()
    yes.assign_scalar(x, t.BufferLoad(y, [0]))
    yes.assign_scalar(y, t.IntImm("int32", 7))
    parent.merge_branches(tx < 128, yes, parent)
    with pytest.raises(Refusal) as error:
        parent.const(t.BufferLoad(x, [0]), "joined x")
    assert error.value.code == "SCALAR_STATE_UNRESOLVED"
    parent.assign_scalar(x, t.IntImm("int32", 8))
    assert parent.const(t.BufferLoad(x, [0]), "overwritten x") == 8


def test_unknown_captured_binding_can_be_assigned_without_eager_refusal():
    t, x, tx, parent = setup_state()
    parent.invalidate_scalar(x, "no proven loop exit")
    a = t.Var("a", "int32")
    parent.bind_value(a, t.BufferLoad(x, [0]))
    parent.assign_scalar(x, a + 1)
    child = parent.fork()
    with pytest.raises(Refusal) as error:
        child.const(t.BufferLoad(x, [0]), "required x")
    assert error.value.code == "SCALAR_STATE_UNRESOLVED"


def test_runtime_data_loads_keep_their_access_expression():
    from tilelang import tvm
    t, x, tx, parent = setup_state()
    parent.data_buffers.add(x.data)
    parent.loads.pop(x.data)
    a = t.Var("a", "int32")
    original = t.BufferLoad(x, [0])
    parent.bind_value(a, original)
    assert tvm.ir.structural_equal(parent.subst(a), original)
    assert not parent.unknown_values


@pytest.mark.parametrize("index", [1, -1])
def test_scalar_nonzero_indices_are_not_collapsed_to_buffer_identity(index):
    t, x, tx, parent = setup_state()
    walker = walker_for(parent, t, tx)
    with pytest.raises(Refusal) as error:
        parent.subst(t.BufferLoad(x, [index]))
    assert error.value.code == "SCALAR_STATE_UNSUPPORTED"
    with pytest.raises(Refusal) as error:
        walker._store(t.BufferStore(x, t.IntImm("int32", 8), [index]), None, [])
    assert error.value.code == "SCALAR_STATE_UNSUPPORTED"
    assert parent.const(t.BufferLoad(x, [0]), "unchanged x") == 5


def test_scalar_store_predicates_are_resolved_before_mutating_state():
    t, x, tx, parent = setup_state()
    walker = walker_for(parent, t, tx)
    walker._store(t.BufferStore(x, t.IntImm("int32", 8), [0], predicate=t.const(False, "bool")), None, [])
    assert parent.const(t.BufferLoad(x, [0]), "false store") == 5
    with pytest.raises(Refusal) as error:
        walker._store(t.BufferStore(x, t.IntImm("int32", 9), [0], predicate=tx < 128), None, [])
    assert error.value.code == "SCALAR_STATE_UNSUPPORTED"
    assert parent.const(t.BufferLoad(x, [0]), "unresolved store") == 5
    walker._store(t.BufferStore(x, t.IntImm("int32", 8), [0], predicate=t.const(True, "bool")), None, [])
    assert parent.const(t.BufferLoad(x, [0]), "true store") == 8


@pytest.mark.parametrize("read_index,write_index,predicate", [(1, 0, True), (0, 1, True), (0, 0, False)])
def test_loop_counter_proof_cannot_bypass_scalar_access_checks(read_index, write_index, predicate):
    t, x, tx, parent = setup_state()
    walker = walker_for(parent, t, tx)
    k = t.Var("k", "int32")
    store = t.BufferStore(x, t.BufferLoad(x, [read_index]) + 1, [write_index],
                          predicate=t.const(predicate, "bool"))
    loop = t.For(k, 0, 4, t.ForKind.SERIAL, store)
    if predicate:
        with pytest.raises(Refusal) as error:
            walker._stmt(extract_structure(loop), None, [])
        assert error.value.code == "SCALAR_STATE_UNSUPPORTED"
    else:
        walker._stmt(extract_structure(loop), None, [])
    assert parent.const(t.BufferLoad(x, [0]), "unchanged x") == 5
