"""Structure containment and branch scenarios preserve source facts."""
import pytest
from conftest import needs_tilelang

pytestmark = needs_tilelang


def api():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, walk_structure
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    return tvm.tirx, analyze_structure, walk_structure, select_branches


def test_thread_guard_moves_inside_one_loop_and_keeps_one_condition_owner():
    t, analyze, walk, select = api()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    thread = t.IterVar(None, tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    out = t.decl_buffer((64, 2), 'int32')
    statement = t.AttrStmt(thread, 'thread_extent', 64,
        t.IfThenElse(tx % 32 == 0, t.For(k, 0, 2, t.ForKind.SERIAL,
            t.BufferStore(out, tx + k, [tx, k])), None))
    original = analyze(statement)
    assert len(original.topology_records) == 1
    selected = select(original)
    for result in (selected, select(selected), select(select(selected))):
        nodes = list(walk(result.normalized_root))
        loops = [n for n in nodes if n.loop and n.loop.execution == 'temporal']
        assert len(loops) == 1
        assert not loops[0].context.predicates
        conditions = [n for n in nodes if n.syntax is not None and
                      n.syntax.attribute('selection_condition_use') is not None]
        assert len(conditions) == 1
        assert not any(a.execution == 'temporal' for a in conditions[0].context.axes)
        stores = [n for n in nodes if n.kind == 'store']
        assert len(stores) == 2
        assert all(n.context.predicates for n in stores)
        assert all(not p.diagnostics for p in result.operation_projections)
        assert not result.missing_sources


def test_first_iteration_preserves_thread_filter_and_symbolic_addresses():
    t, analyze, walk, select = api()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    thread = t.IterVar(None, tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    out = t.decl_buffer((64, 12), 'int32')
    result = select(analyze(t.AttrStmt(thread, 'thread_extent', 64,
        t.For(k, 3, 5, t.ForKind.SERIAL,
            t.IfThenElse(tx < 32-k, t.BufferStore(out, tx, [tx,k]), None)))))
    choice = result.selections[0]
    assert choice.basis == 'thread_domain'
    assert choice.representative_bindings[0][2] == 3
    assert choice.representative_condition == 'tx < 29'
    stores = [n for n in walk(result.normalized_root) if n.kind == 'store']
    assert len(stores) == 1
    assert str(stores[0].syntax.attribute('indices')[1]) == 'k'
    assert stores[0].context.participants.exact_membership
    assert stores[0].context.participants.box.bounds[0] == (0, 29)


@pytest.mark.parametrize('thread_bound,siblings', [(True,False), (False,True)])
def test_topology_does_not_move_thread_dependent_loop_or_siblings(thread_bound,siblings):
    t, analyze, _, _ = api()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    thread = t.IterVar(None, tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    loop = t.For(k, 0, tx+1 if thread_bound else 2, t.ForKind.SERIAL, t.Evaluate(k))
    body = t.SeqStmt([t.Evaluate(99),loop]) if siblings else loop
    result = analyze(t.AttrStmt(thread,'thread_extent',64,t.IfThenElse(tx==0,body,None)))
    assert not result.topology_records


def test_ws_guard_and_loop_are_preserved():
    t, analyze, walk, select = api()
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    tx, k = t.Var('tx','int32'), t.Var('k','int32')
    thread = t.IterVar(None,tx,t.IterVar.ThreadIndex,'threadIdx.x')
    body = t.IfThenElse(tx < 32,t.For(k,0,4,t.ForKind.SERIAL,
        t.IfThenElse(k % 2 == 0,t.Evaluate(1),t.Evaluate(2))),None)
    original = analyze(t.AttrStmt(thread,'thread_extent',64,
        t.AttrStmt(t.IntImm('int32',0),WS_SCOPE_ATTRIBUTE,1,body)))
    assert not original.topology_records
    result = select(original)
    assert not any(s.representative_bindings for s in result.selections)
    assert any(n.execution_condition is not None for n in walk(result.normalized_root))
