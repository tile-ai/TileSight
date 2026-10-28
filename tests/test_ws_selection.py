"""WS branch preservation and outer-scenario rebinding contracts."""
import json
import pytest
from conftest import needs_tilelang
from test_ws_structure import fixture

pytestmark = needs_tilelang


def stages(source):
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    original = analyze_structure(source)
    return original, select_branches(original)


def nodes(result):
    from tilesight_for_tilelang.semantics.structure_pass import walk_structure
    return tuple(walk_structure(result.normalized_root))


def assert_references(result):
    from tilesight_for_tilelang.semantics.value_binding import operation_identity
    refs = {n.occurrence for n in nodes(result)}
    ops = {operation_identity(s) for s in result.operation_sites}
    for node in nodes(result):
        if node.ws is None:
            continue
        scope = node.ws
        assert scope.body_ref == node.occurrence
        owned = list(scope.common_operation_refs)
        for role in scope.roles:
            assert set(role.fragment_refs + role.loop_refs) <= refs
            owned.extend(role.operation_refs)
        assert len(owned) == len(set(owned)) and set(owned) <= ops


def test_ws_conditions_are_not_ordinary_choices_and_sources_survive():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    from tilesight_for_tilelang.semantics.branch_selection import branch_selection_report
    t = tvm.tirx
    flags = t.decl_buffer((1,), 'int32', name='flags')
    source = fixture()
    # An explicit marker also preserves unknown numerical choices, including
    # their value reads. The ordinary selection policy must not choose one.
    unknown = t.IfThenElse(t.BufferLoad(flags, [0]) > 0,
        t.Evaluate(t.BufferLoad(flags, [0]) + 1), t.Evaluate(t.BufferLoad(flags, [0]) + 2))
    marked = t.AttrStmt(source.node.var, WS_SCOPE_ATTRIBUTE, 1, t.SeqStmt([source.body, unknown]))
    original, selected = stages(t.AttrStmt(source.node, 'thread_extent', 256, marked))
    assert not selected.selections
    assert len([n for n in nodes(selected) if n.ws]) == 1
    assert not selected.missing_sources
    assert_references(selected)
    assert {n.source for n in nodes(original)} <= {n.source for n in nodes(selected)}
    # The condition read has a retained value-use identity, not lost work.
    condition_sites = {n.occurrence for n in nodes(selected) if n.syntax is not None
                       and n.syntax.attribute('selection_condition_use') is not None}
    assert any(s.name == 'load' and s.occurrence in condition_sites
               and any(a.buffer is not None and a.buffer.same_as(flags) for a in s.accesses)
               for s in selected.operation_sites)
    report = json.loads(json.dumps(branch_selection_report(selected)))
    assert report['summary']['control_selection_status'] == 'complete'
    assert report['summary']['preserved_ws_scope_count'] == 1


def test_outer_choice_rebinds_ws_occurrences_and_unselected_scope_is_excluded():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    t = tvm.tirx
    flags = t.decl_buffer((1,), 'int32', name='flags')
    source = fixture()
    marked = t.AttrStmt(source.node, 'thread_extent', 256,
        t.AttrStmt(source.node.var, WS_SCOPE_ATTRIBUTE, 1, source.body))
    original, selected = stages(t.IfThenElse(t.BufferLoad(flags, [0]) > 0, marked, t.Evaluate(0)))
    assert len(selected.selections) == 1 and selected.selections[0].basis == 'assumed_first'
    before, = [n for n in nodes(original) if n.ws]
    after, = [n for n in nodes(selected) if n.ws]
    assert before.occurrence != after.occurrence
    assert before.source == after.source
    assert len(after.ws.roles) == 2 and not after.ws.issues
    assert_references(selected)
    _, excluded = stages(t.IfThenElse(t.const(False, 'bool'), marked, t.Evaluate(0)))
    assert not any(n.ws for n in nodes(excluded))


def test_outer_scalar_choice_can_make_manual_ws_zero_trip_without_losing_it():
    from tilelang import tvm
    t = tvm.tirx
    flags = t.decl_buffer((1,), 'int32', name='flags')
    count = t.decl_buffer((1,), 'int32', name='n', scope='local.var')
    source = fixture()
    def alter(stmt):
        if isinstance(stmt, t.For):
            return t.For(stmt.loop_var, 0, t.BufferLoad(count, [0]), stmt.kind, stmt.body)
        return None
    body = t.stmt_functor.ir_transform(source.body, None, alter, ['tirx.For'])
    program = t.AttrStmt(source.node, 'thread_extent', 256, t.SeqStmt([
        t.BufferStore(count, 8, [0]),
        t.IfThenElse(t.BufferLoad(flags, [0]) > 0, t.BufferStore(count, 0, [0]), t.BufferStore(count, 8, [0])),
        t.SBlockRealize([], t.const(True, 'bool'), t.SBlock([], [], [], 'ws_body', body))]))
    original, selected = stages(program)
    assert len([n for n in nodes(original) if n.ws]) == 1
    scope, = [n.ws for n in nodes(selected) if n.ws]
    assert len(scope.roles) == 2 and not scope.issues
    by_ref = {n.occurrence: n for n in nodes(selected)}
    loops = [by_ref[p] for r in scope.roles for p in r.loop_refs]
    assert len(loops) == 2 and all(n.loop.numeric_extent == 0 for n in loops)
    assert all(child.context.empty for n in loops for _, child in n.children)
    assert all(n.children for n in loops)
    assert not selected.missing_sources
    assert_references(selected)


def test_inactive_ws_arm_retains_nested_loop_header_without_querying_it():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    t = tvm.tirx
    k = t.Var('k', 'int32')
    unknown = t.decl_buffer((1,), 'int32', name='runtime')
    source = fixture()
    dead = t.IfThenElse(t.const(False, 'bool'),
        t.For(k, 0, t.BufferLoad(unknown, [0]), t.ForKind.SERIAL, t.Evaluate(k + 1)), None)
    marked = t.AttrStmt(source.node.var, WS_SCOPE_ATTRIBUTE, 1, t.SeqStmt([source.body, dead]))
    _, selected = stages(t.AttrStmt(source.node, 'thread_extent', 256, marked))
    retained = [n for n in nodes(selected) if n.loop is not None and n.loop.variable.same_as(k)]
    assert len(retained) == 1 and retained[0].status == 'inactive'
    assert retained[0].loop.extent.status == 'inactive_retained'
    assert not selected.selections and not selected.missing_sources
    assert_references(selected)


def test_one_source_arm_can_have_several_participant_occurrences():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    t = tvm.tirx
    tx = t.Var('tx', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 256), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    body = t.SeqStmt([t.IfThenElse(t.Or(tx < 32, t.And(tx >= 64, tx < 96)), t.Evaluate(tx + 1), None),
                     t.IfThenElse(tx >= 128, t.Evaluate(tx + 2), None)])
    _, selected = stages(t.AttrStmt(iv, 'thread_extent', 256, t.AttrStmt(tx, WS_SCOPE_ATTRIBUTE, 1, body)))
    scope, = [n.ws for n in nodes(selected) if n.ws]
    assert len(scope.roles) == 3 and not scope.issues
    assert_references(selected)
    refs = [ref for r in scope.roles for ref in r.operation_refs]
    assert len(refs) == len(set(refs)) == 3


def test_same_source_ws_scopes_keep_their_distinct_participant_domains():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    t = tvm.tirx
    tx = t.Var('tx', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 128), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    body = t.AttrStmt(tx, WS_SCOPE_ATTRIBUTE, 1,
        t.IfThenElse(tx % 32 < 16, t.Evaluate(tx + 1), t.Evaluate(tx + 2)))
    original, selected = stages(t.AttrStmt(iv, 'thread_extent', 128,
        t.IfThenElse(t.Or(tx < 32, t.And(tx >= 64, tx < 96)), body, None)))
    scopes = [n.ws for n in nodes(selected) if n.ws]
    assert len([n for n in nodes(original) if n.ws]) == len(scopes) == 2
    assert all(len(s.roles) == 2 and not s.issues and len(s.origin_scope_refs) == 1 for s in scopes)
    assert_references(selected)


def test_partial_role_ownership_refreshes_after_outer_scalar_choice():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    t = tvm.tirx
    tx = t.Var('tx', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 256), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    n = t.decl_buffer((1,), 'int32', name='n', scope='local.var')
    flags = t.decl_buffer((1,), 'int32', name='flags')
    body = t.AttrStmt(tx, WS_SCOPE_ATTRIBUTE, 1, t.SeqStmt([
        t.IfThenElse(tx < 128, t.Evaluate(tx + 1), None),
        t.IfThenElse(t.And(tx >= 128, tx < t.BufferLoad(n, [0])), t.Evaluate(tx + 2), None)]))
    original, selected = stages(t.AttrStmt(iv, 'thread_extent', 256, t.SeqStmt([
        t.IfThenElse(t.BufferLoad(flags, [0]) > 0, t.BufferStore(n, 256, [0]), t.BufferStore(n, 192, [0])), body])))
    before, = [n.ws for n in nodes(original) if n.ws]
    after, = [n.ws for n in nodes(selected) if n.ws]
    assert len(before.roles) == 1 and len(after.roles) == 2 and not after.issues
    assert_references(selected)


def test_whole_manual_ws_becoming_inactive_keeps_declared_roles():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.branch_selection import branch_selection_report
    t = tvm.tirx
    source = fixture()
    n = t.decl_buffer((1,), 'int32', name='n', scope='local.var')
    flags = t.decl_buffer((1,), 'int32', name='flags')
    outer = t.Var('outer', 'int32')
    program = t.AttrStmt(source.node, 'thread_extent', 256, t.SeqStmt([
        t.IfThenElse(t.BufferLoad(flags, [0]) > 0, t.BufferStore(n, 0, [0]), t.BufferStore(n, 4, [0])),
        t.For(outer, 0, t.BufferLoad(n, [0]), t.ForKind.SERIAL, source.body)]))
    original, selected = stages(program)
    assert len([n for n in nodes(original) if n.ws]) == 1
    scope, = [n.ws for n in nodes(selected) if n.ws]
    assert len(scope.roles) == 2 and all(r.activation == 'inactive' for r in scope.roles)
    assert not scope.issues
    for node in nodes(selected):
        if node.context.empty and node.loop is not None:
            assert node.loop.extent.query_ref is None and node.loop.extent.value is None
    assert_references(selected)
    assert json.loads(json.dumps(branch_selection_report(selected)))['summary']['control_selection_status'] == 'complete'
