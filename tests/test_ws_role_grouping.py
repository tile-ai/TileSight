"""Thread syntax does not create protocol nesting; role components own scopes."""
import json
import pytest
from conftest import needs_tilelang

pytestmark = needs_tilelang


def grouped_fixture(*, nested=True, slots=(0, 0, 0), actions=('arrive', 'wait', 'wait'), shifted=False):
    from tilelang import tvm
    t = tvm.tirx
    count = len(slots)
    tx = t.Var('tx', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, count * 128), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    bar = t.decl_buffer((16,), 'uint64', name='bar', scope='shared')
    bodies = []
    for r, (slot, action) in enumerate(zip(slots, actions)):
        k = t.Var('k' + str(r), 'int32')
        index = k + r if shifted else t.IntImm('int32', slot)
        handle = t.BufferLoad(bar, [index])
        args = (handle, k % 2) if action == 'wait' else (handle,)
        name = {'arrive': 'tirx.ptx_arrive_barrier', 'wait': 'tl.mbarrier_wait_parity',
                'expect': 'tl.mbarrier_expect_tx'}[action]
        if action == 'expect':args = (handle, t.IntImm('int32', 128))
        loop = t.For(k, 0, 4, t.ForKind.SERIAL, t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get(name), *args)))
        bodies.append(t.SeqStmt([t.Evaluate(10 + r), loop, t.Evaluate(20 + r)]))
    if nested:
        body = bodies[-1]
        for r in reversed(range(count - 1)):
            body = t.IfThenElse(tx < (r + 1) * 128, bodies[r], body)
    else:
        body = t.SeqStmt([t.IfThenElse(t.And(tx >= r * 128, tx < (r + 1) * 128), b, None)
                          for r, b in enumerate(bodies)])
    return t.AttrStmt(iv, 'thread_extent', count * 128, body)


def products(stmt):
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, walk_structure
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    from tilesight_for_tilelang.semantics.scheduling_plan import normalize_execution_structure
    raw = analyze_structure(stmt)
    selected = select_branches(raw)
    return raw, selected, normalize_execution_structure(selected), walk_structure


@pytest.mark.parametrize('marked', [False, True])
def test_nested_thread_selection_forms_one_three_role_scope_through_p1(marked):
    stmt = grouped_fixture()
    if marked:
        from tilelang import tvm
        from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
        t = tvm.tirx
        stmt = t.AttrStmt(stmt.node, 'thread_extent', 384, t.AttrStmt(stmt.node.var, WS_SCOPE_ATTRIBUTE, 1, stmt.body))
    raw, selected, prepared, walk = products(stmt)
    from tilesight_for_tilelang.semantics.ws_structure.reporting import ws_report
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.reporting import ws_prepared_report
    for result in (raw, selected):
        scope, = [n.ws for n in walk(result.normalized_root) if n.ws]
        assert len(scope.roles) == 3 and len(scope.role_components) == 1
        assert len(scope.role_associations) == 2
        assert [r.participants.box.bounds[0] for r in scope.roles] == [(0,128),(128,256),(256,384)]
        assert {b.action for b in scope.barrier_references} == {'wait','arrive'}
        assert all(b.arguments and b.loop_refs for b in scope.barrier_references)
        refs = [x for r in scope.roles for x in r.operation_refs] + list(scope.common_operation_refs)
        assert len(refs) == len(set(refs)) == len(result.operation_sites)
        nodes = {n.occurrence:n for n in walk(result.normalized_root)}
        for role in scope.roles:
            fragment, = role.fragment_refs
            assert [n.kind for _, n in nodes[fragment].children] == ['evaluate','loop','evaluate']
        assert json.loads(json.dumps(ws_report(scope)))['protocol_analysis'] == 'not_run'
    p1, = prepared.ws_scopes
    assert len(p1.roles) == 3 and not p1.diagnostics
    assert p1.role_associations == scope.role_associations
    report = ws_prepared_report(p1)
    assert report['source_role_components'] and report['dependency_analysis'] == 'not_run'


@pytest.mark.parametrize('slots,actions', [((0,1),('arrive','wait')), ((0,0),('wait','wait')),
                                         ((0,0),('expect','wait'))])
def test_unrelated_elements_or_noncontributing_calls_do_not_connect(slots, actions):
    raw, selected, prepared, walk = products(grouped_fixture(slots=slots,actions=actions))
    assert not any(n.ws for n in walk(raw.normalized_root))
    assert not prepared.ws_scopes


def test_role_coordinates_are_independent_for_slot_overlap():
    raw, selected, prepared, walk = products(grouped_fixture(slots=(0,0),actions=('arrive','wait'),shifted=True))
    scope, = [n.ws for n in walk(raw.normalized_root) if n.ws]
    assert scope.role_associations[0].element_relation == 'possible_element_overlap'
    assert [b.element_bounds for b in scope.barrier_references] == [(0,3),(1,4)]
    assert 'k0' in str(scope.barrier_references[0].indices[0])
    assert 'k1' in str(scope.barrier_references[1].indices[0])


@pytest.mark.parametrize('marked', [False, True])
def test_rebinding_does_not_absorb_unrelated_recurrent_role(marked):
    stmt = grouped_fixture(nested=marked,slots=(0,0,1))
    if marked:
        from tilelang import tvm
        from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
        t = tvm.tirx
        stmt = t.AttrStmt(stmt.node, 'thread_extent', 384, t.AttrStmt(stmt.node.var, WS_SCOPE_ATTRIBUTE, 1, stmt.body))
    raw, selected, prepared, walk = products(stmt)
    for result in (raw,selected):
        scope, = [n.ws for n in walk(result.normalized_root) if n.ws]
        assert len(scope.roles) == 2
        assert [r.participants.box.bounds[0] for r in scope.roles] == [(0,128),(128,256)]
        assert scope.common_operation_refs  # the third role remains outside the recognized component
    assert len(prepared.ws_scopes[0].roles) == 2


def test_disconnected_components_can_share_one_structural_anchor():
    raw, selected, prepared, walk = products(grouped_fixture(nested=False,slots=(0,0,1,1),
        actions=('arrive','wait','arrive','wait')))
    for result in (raw,selected):
        scope, = [n.ws for n in walk(result.normalized_root) if n.ws]
        assert len(scope.roles) == 4
        assert [len(c.role_refs) for c in scope.role_components] == [2,2]
        assert len(scope.role_associations) == 2
    assert len(prepared.ws_scopes[0].role_components) == 2
