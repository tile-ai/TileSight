"""WS refinements must not change ordinary demands in the same kernel."""
from dataclasses import replace
import pytest
from conftest import needs_tilelang

pytestmark = needs_tilelang


def test_query_policy_is_owned_by_use_not_definition_or_stage():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import extract_structure
    from tilesight_for_tilelang.semantics.expression_index import build_query_index
    from tilesight_for_tilelang.semantics.expression_query import ExpressionResolver
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    from tilesight_for_tilelang.semantics.contracts import ExpressionQuery
    t = tvm.tirx
    buf = t.decl_buffer((1,), 'int32', scope='local')
    k = t.Var('k', 'int32')
    tree = extract_structure(t.SeqStmt([t.BufferStore(buf, 2, [0]),
        t.For(k, 0, buf[0], t.ForKind.SERIAL, t.Evaluate(k))]))
    index = build_query_index(tree)
    use = next(u for u in index.uses if u.operand == 'extent')
    definition = next(d for d in index.definitions if d.kind == 'memory_write')
    resolver = ExpressionResolver(index)
    request = ExpressionQuery(use.use_id, 'ws-preparation')
    ordinary = resolver.resolve(request, ExpressionContext({}))
    scoped = resolver.resolve(replace(request, ws_scope=use.source), ExpressionContext({}))
    assert ordinary.status == 'unresolved'
    assert scoped.status == 'constant' and int(scoped.value) == 2
    assert resolver.resolve(request, ExpressionContext({})).reasons == ordinary.reasons
    assert definition.kind == 'memory_write' and definition.single_cell_write
    # The definition is outside the owner; ownership belongs to the demand.
    assert definition.source != use.source


@pytest.mark.parametrize('inactive', [False, True])
def test_scoped_rebuild_does_not_enable_ordinary_siblings(inactive):
    from tilelang import tvm
    from test_ws_structure import fixture
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, walk_structure, structure_report
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    t = tvm.tirx
    base = fixture()
    buf = t.decl_buffer((1,), 'int32', scope='local')
    a, b, c = (t.Var(name, 'int32') for name in ('before', 'inside', 'after'))
    loop = lambda v: t.For(v, 0, buf[0], t.ForKind.SERIAL, t.Evaluate(v))
    marked = t.AttrStmt(base.node.var, WS_SCOPE_ATTRIBUTE, 1,
        t.SeqStmt([t.BufferStore(buf, 3, [0]), loop(b), base.body]))
    if inactive:
        marked = t.IfThenElse(t.IntImm('bool', 0), marked, None)
    stmt = t.AttrStmt(base.node, 'thread_extent', 256, t.SeqStmt([
        t.BufferStore(buf, 2, [0]), loop(a), marked, loop(c)]))
    raw = analyze_structure(stmt)
    for result in (raw, select_branches(raw)):
        nodes = list(walk_structure(result.normalized_root))
        if result is raw or not inactive:
            assert any(n.ws is not None for n in nodes)
        else:
            assert not any(n.ws is not None for n in nodes)
        for node in nodes:
            if node.loop and any(node.loop.variable.same_as(v) for v in (a, c)):
                assert node.context.ws_scope is None
                assert node.loop.numeric_extent is None
            if node.loop and node.loop.variable.same_as(b):
                assert node.context.ws_scope is not None
                if not inactive:
                    assert node.loop.numeric_extent == 3
        assert result.normalized_root.context.ws_scope is None
        report = structure_report(result)
        assert report['normalized_tree']['ws_scope'] is None


def test_ordinary_temporal_predicate_keeps_original_membership_contract():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, walk_structure
    t = tvm.tirx
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    leaf = t.Evaluate(tx)
    iv = t.IterVar(tvm.ir.Range(0, 128), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    result = analyze_structure(t.AttrStmt(iv, 'thread_extent', 128,
        t.For(k, 0, 8, t.ForKind.SERIAL, t.IfThenElse(k % 2 == 0, leaf, None))))
    nodes = [n for n in walk_structure(result.normalized_root)
             if n.syntax is not None and n.syntax.statement.same_as(leaf)]
    assert nodes
    assert all(n.context.ws_scope is None and n.context.participants.membership_definite is None
               and not n.context.participants.exact_membership for n in nodes)


def test_unmarked_association_scope_keeps_siblings_ordinary():
    from tilelang import tvm
    from test_ws_structure import fixture
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, walk_structure
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    t = tvm.tirx
    source = fixture()
    buf = t.decl_buffer((1,), 'int32', scope='local')
    k = t.Var('ordinary', 'int32')
    ordinary = t.For(k, 0, buf[0], t.ForKind.SERIAL, t.Evaluate(k))
    body = t.SBlockRealize([], t.const(True, 'bool'), t.SBlock([], [], [], 'roles', source.body))
    raw = analyze_structure(t.AttrStmt(source.node, 'thread_extent', 256, t.SeqStmt([
        t.BufferStore(buf, 2, [0]), ordinary, body, ordinary])))
    for result in (raw, select_branches(raw)):
        nodes = tuple(walk_structure(result.normalized_root))
        scopes = [n for n in nodes if n.ws is not None]
        assert len(scopes) == 1 and scopes[0].ws.recognition_basis != 'compiler_marker'
        outside = [n for n in nodes if n.loop and n.loop.variable.same_as(k)]
        assert len(outside) == 2
        assert all(n.context.ws_scope is None and n.loop.numeric_extent is None for n in outside)
        assert all(n.context.ws_scope == scopes[0].source for n in nodes
                   if n.source.path[:len(scopes[0].source.path)] == scopes[0].source.path)


def test_same_source_non_ws_occurrence_does_not_inherit_ws_policy():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, walk_structure
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    t = tvm.tirx
    tx, k, i, j = (t.Var(n, 'int32') for n in ('tx', 'k', 'i', 'j'))
    iv = t.IterVar(tvm.ir.Range(0, 128), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    buf = t.decl_buffer((1,), 'int32', scope='local')
    bar = t.decl_buffer((2,), 'uint64', scope='shared')
    ordinary = t.For(k, 0, buf[0], t.ForKind.SERIAL, t.Evaluate(k))
    arrive = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tirx.ptx_arrive_barrier'), bar[i % 2]))
    wait = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.mbarrier_wait_parity'), bar[j % 2], j % 4 // 2))
    body = t.SeqStmt([t.BufferStore(buf, 2, [0]), ordinary,
        t.IfThenElse(tx < 16, t.For(i, 0, 8, t.ForKind.SERIAL, arrive), None),
        t.IfThenElse(t.And(tx >= 16, tx < 32), t.For(j, 0, 8, t.ForKind.SERIAL, wait), None)])
    raw = analyze_structure(t.AttrStmt(iv, 'thread_extent', 128,
        t.IfThenElse(t.Or(tx < 32, t.And(tx >= 64, tx < 96)), body, None)))
    for result in (raw, select_branches(raw)):
        nodes = tuple(walk_structure(result.normalized_root))
        assert len([n for n in nodes if n.ws is not None]) == 1
        loops = [n for n in nodes if n.loop and n.loop.variable.same_as(k)]
        assert len(loops) == 2
        for node in loops:
            lo = node.context.participants.box.bounds[0][0]
            if lo == 0:
                assert node.context.ws_scope is not None and node.loop.numeric_extent == 2
            else:
                assert lo == 64 and node.context.ws_scope is None and node.loop.numeric_extent is None
