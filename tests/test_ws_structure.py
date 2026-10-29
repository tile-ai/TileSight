"""WS is a normal structure product with unique ownership and source order."""
import json
import pytest
from conftest import needs_tilelang

pytestmark = needs_tilelang


def fixture(*, same_storage=True, named=False, outer_epochs=False, waits_only=False):
    from tilelang import tvm
    t = tvm.tirx
    tx, i, j = (t.Var(n, 'int32') for n in ('tx', 'i', 'j'))
    binding = t.IterVar(tvm.ir.Range(0, 256), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    a = t.decl_buffer((2,), 'uint64', name='bar', scope='shared')
    b = a if same_storage else t.decl_buffer((2,), 'uint64', name='bar', scope='shared')
    def sync(buf, k, arrive=False):
        if named:
            return t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.named_barrier_arrive'), 2, 256))
        handle = t.BufferLoad(buf, [k % 2])
        return t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tirx.ptx_arrive_barrier'), handle)) if arrive and not waits_only else t.Evaluate(
            t.call_intrin('handle', tvm.ir.Op.get('tl.mbarrier_wait_parity'), handle, k % 4 // 2))
    first = t.IfThenElse(tx < 128, t.SeqStmt([t.Evaluate(10),
        t.For(i, 0, 8, t.ForKind.SERIAL, sync(a, i, arrive=True)), t.Evaluate(11)]), None)
    second = t.IfThenElse(tx >= 128, t.SeqStmt([t.Evaluate(20),
        t.For(j, 1, 7, t.ForKind.SERIAL, sync(b, j)), t.Evaluate(21)]), None)
    extra = t.IfThenElse(tx < 128, sync(a, t.IntImm('int32', 0)), None)
    if outer_epochs:
        x, y = t.Var('x', 'int32'), t.Var('y', 'int32')
        first = t.For(x, 0, 2, t.ForKind.SERIAL, first)
        second = t.For(y, 0, 2, t.ForKind.SERIAL, second)
    return t.AttrStmt(binding, 'thread_extent', 256, t.SeqStmt([first, extra, second]))


def test_manual_ws_keeps_fragments_startup_headers_and_unique_operations():
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, structure_report, walk_structure
    from tilesight_for_tilelang.semantics.value_binding import operation_identity
    result = analyze_structure(fixture())
    scopes = [n for n in walk_structure(result.normalized_root) if n.ws is not None]
    assert len(scopes) == 1
    scope = scopes[0].ws
    assert len(scope.roles) == 2
    left, right = scope.roles
    assert len(left.fragment_refs) == 2
    nodes = {n.occurrence: n for n in walk_structure(result.normalized_root)}
    assert [(nodes[p].loop.numeric_minimum, nodes[p].loop.numeric_extent)
            for r in scope.roles for p in r.loop_refs] == [(0, 8), (1, 7)]
    owned = [p for r in scope.roles for p in r.operation_refs] + list(scope.common_operation_refs)
    assert len(owned) == len(set(owned)) == len(result.operation_sites)
    assert set(owned) == {operation_identity(s) for s in result.operation_sites}
    assert all(b.indices for b in scope.barrier_references)
    assert not result.missing_sources and not scope.issues
    report = json.loads(json.dumps(structure_report(result)))
    assert report['summary']['ws_classification'] == 'identified'
    assert report['ws_scopes'][0]['status'] == 'complete'
    assert report['normalized_tree']['children'][0]['node']['semantic_kind'] == 'ws_scope'
    # Both startup and drain statements remain at their original positions.
    for role in scope.roles:
        body = nodes[role.fragment_refs[0]]
        assert body.kind == 'sequence'
        assert [n.kind for _, n in body.children] == ['evaluate', 'loop', 'evaluate']


@pytest.mark.parametrize('options', [dict(same_storage=False), dict(named=True), dict(outer_epochs=True), dict(waits_only=True)])
def test_no_ws_from_names_collective_sync_or_unrelated_epochs(options):
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, walk_structure
    result = analyze_structure(fixture(**options))
    assert not any(n.ws is not None for n in walk_structure(result.normalized_root))
    assert not result.missing_sources


def test_marker_missing_role_reports_specific_problem():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
    t = tvm.tirx
    result = analyze_structure(t.AttrStmt(t.StringImm('ws'), WS_SCOPE_ATTRIBUTE, 1, t.Evaluate(0)))
    assert result.normalized_root.ws is not None
    assert result.normalized_root.ws.issues == ('ws_role_domains_unresolved',)
    assert any(i.reason == 'ws_role_domains_unresolved' for i in result.issues)


def test_nested_subdomain_and_separate_fragment_have_one_owner():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, walk_structure
    t = tvm.tirx
    tx = t.Var('tx', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 256), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    body = t.SeqStmt([
        t.IfThenElse(tx < 128, t.IfThenElse(tx < 32, t.Evaluate(tx + 1), None), None),
        t.IfThenElse(tx < 32, t.Evaluate(tx + 2), None),
        t.IfThenElse(tx >= 128, t.Evaluate(tx + 3), None)])
    result = analyze_structure(t.AttrStmt(iv, 'thread_extent', 256,
        t.AttrStmt(tx, WS_SCOPE_ATTRIBUTE, 1, body)))
    scope, = [n.ws for n in walk_structure(result.normalized_root) if n.ws is not None]
    assert len(scope.roles) == 2 and not scope.issues
    assert [len(r.operation_refs) for r in scope.roles] == [2, 1]
    refs = [ref for r in scope.roles for ref in r.operation_refs] + list(scope.common_operation_refs)
    assert len(refs) == len(set(refs)) == len(result.operation_sites)


def test_sequential_compiler_scopes_sharing_storage_remain_separate():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, walk_structure
    t = tvm.tirx
    source = fixture()
    marked = lambda: t.AttrStmt(source.node.var, WS_SCOPE_ATTRIBUTE, 1, source.body)
    result = analyze_structure(t.AttrStmt(source.node, 'thread_extent', 256,
        t.SeqStmt([marked(), marked()])))
    scopes = [n.ws for n in walk_structure(result.normalized_root) if n.ws is not None]
    assert len(scopes) == 2 and all(len(s.roles) == 2 and not s.issues for s in scopes)
