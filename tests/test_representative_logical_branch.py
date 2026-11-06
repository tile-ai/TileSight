"""Representative predicates must not specialize the executed tile itself."""
import pytest
from conftest import needs_tilelang

pytestmark = needs_tilelang


def api():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, walk_structure
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    return tvm.tirx, analyze_structure, walk_structure, select_branches


@pytest.mark.parametrize('minimum,arm', [(0, 'then'), (3, 'else')])
def test_alias_minimum_selects_path_without_changing_addresses_or_work_domain(minimum, arm):
    from tilesight_for_tilelang.semantics.branch_selection import branch_selection_report
    t, analyze, walk, select = api()
    i, alias = t.Var('i', 'int32'), t.Var('alias', 'int32')
    out = t.decl_buffer((16,), 'int32')
    raw = analyze(t.For(i, minimum, 8, t.ForKind.PARALLEL, t.SeqStmt([
        t.Bind(alias, i + 1), t.IfThenElse(alias % 2 == 1,
            t.BufferStore(out, i + 10, [i]), t.BufferStore(out, i + 20, [i]))])))
    chosen = select(raw)
    for result in (chosen, select(chosen), select(select(chosen))):
        choice, = result.selections
        assert choice.arm == arm and choice.basis == 'resolved'
        assert choice.representative_bindings[0][1:] == ('i', minimum)
        store, = [n for n in walk(result.normalized_root) if n.kind == 'store']
        assert str(store.syntax.attribute('indices')[0]) == 'i'
        assert str(store.syntax.attribute('value')) == 'i + ' + ('10' if arm == 'then' else '20')
        assert not store.context.predicates
        axis, = store.context.axes
        assert axis.numeric_minimum == minimum and axis.numeric_extent == 8
        assert not result.missing_sources
        assert all(not p.diagnostics for p in result.operation_projections)
        assert {p.workload_ref for p in result.operation_projections} == {
            p.workload_ref for p in chosen.operation_projections}
    report = branch_selection_report(chosen)
    assert 'representative-path approximation' in report['notice']


def test_multiple_logical_axes_are_sampled_together_and_thread_domain_is_retained():
    t, analyze, walk, select = api()
    i, j, tx = [t.Var(n, 'int32') for n in ('i', 'j', 'tx')]
    thread = t.IterVar(None, tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    out = t.decl_buffer((32, 8, 8), 'int32')
    chosen = select(analyze(t.AttrStmt(thread, 'thread_extent', 32,
        t.For(i, 2, 4, t.ForKind.PARALLEL, t.For(j, 1, 4, t.ForKind.PARALLEL,
            t.IfThenElse(t.And(j <= i, tx < i+j),
                t.BufferStore(out, tx, [tx, i, j]), None))))))
    choice, = chosen.selections
    assert choice.basis == 'thread_domain' and choice.arm == 'preserve_domain'
    assert {(name, value) for _, name, value in choice.representative_bindings} == {('i', 2), ('j', 1)}
    store, = [n for n in walk(chosen.normalized_root) if n.kind == 'store']
    assert store.context.participants.exact_membership
    assert store.context.participants.box.bounds == ((0, 3),)
    assert tuple(map(str, store.syntax.attribute('indices'))) == ('tx', 'i', 'j')


def test_false_representative_with_no_else_does_not_choose_nonempty_path():
    t, analyze, walk, select = api()
    i = t.Var('i', 'int32')
    out = t.decl_buffer((8,), 'int32')
    chosen = select(analyze(t.For(i, 0, 8, t.ForKind.PARALLEL,
        t.IfThenElse(i % 2 == 1, t.BufferStore(out, 1, [i]), None))))
    assert chosen.selections[0].arm == 'else'
    assert not any(n.kind == 'store' for n in walk(chosen.normalized_root))
    assert next(n.loop for n in walk(chosen.normalized_root) if n.loop).numeric_extent == 8


@pytest.mark.parametrize('domain,expected', [('unknown_min', False), ('empty', False), ('unknown_extent', True)])
def test_existing_minimum_and_extent_eligibility_is_preserved(domain, expected):
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    t, analyze, walk, select = api()
    i, n = t.Var('i', 'int32'), t.Var('n', 'int32')
    context = ExpressionContext({})
    context.input_symbols.add(n)
    minimum = n if domain == 'unknown_min' else 0
    extent = n if domain == 'unknown_extent' else 0 if domain == 'empty' else 8
    chosen = select(analyze(t.For(i, minimum, extent, t.ForKind.PARALLEL,
        t.IfThenElse(i < 4, t.Evaluate(1), t.Evaluate(2))), context))
    if domain == 'empty':
        assert not chosen.selections  # No executed iteration to sample.
    else:
        assert bool(chosen.selections[0].representative_bindings) == expected


def test_cta_reselection_keeps_the_logical_representative_and_workload_source():
    t, analyze, walk, select = api()
    bx, i = t.Var('bx', 'int32'), t.Var('i', 'int32')
    block = t.IterVar(None, bx, t.IterVar.ThreadIndex, 'blockIdx.x')
    out = t.decl_buffer((4, 8), 'int32')
    first = select(analyze(t.AttrStmt(block, 'thread_extent', 4,
        t.For(i, 0, 8, t.ForKind.PARALLEL,
            t.IfThenElse(t.And(bx < 2, i % 2 == 0), t.BufferStore(out, bx+i, [bx,i]), None)))))
    cta, = [c for c in first.queries.index.coordinates if c.kind == 'cta']
    second = select(first, coordinate_bindings=((cta.symbol_id, 1),))
    third = select(second, coordinate_bindings=((cta.symbol_id, 1),))
    assert second.selections[0].arm == third.selections[0].arm == 'then'
    assert all(not p.diagnostics for p in (*second.operation_projections, *third.operation_projections))
    assert {p.workload_ref for p in second.operation_projections} == {
        p.workload_ref for p in third.operation_projections}
    assert not second.missing_sources and not third.missing_sources
    store, = [n for n in walk(third.normalized_root) if n.kind == 'store']
    assert str(store.syntax.attribute('indices')[1]) == 'i'


@pytest.mark.parametrize('surrounding', [False, True])
def test_ws_internal_and_surrounding_logical_conditions_are_not_sampled(surrounding):
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    from test_ws_structure import fixture
    t, analyze, walk, select = api()
    source = fixture()
    i = t.Var('logical_i', 'int32')
    condition = t.IfThenElse(i < 2, source.body, None)
    marker = lambda body: t.AttrStmt(source.node.var, WS_SCOPE_ATTRIBUTE, 1, body)
    body = (t.IfThenElse(i < 2, marker(source.body), None) if surrounding else marker(condition))
    raw = analyze(t.AttrStmt(source.node, 'thread_extent', 256,
        t.For(i, 0, 4, t.ForKind.PARALLEL, body)))
    chosen = select(raw)
    assert any(n.ws for n in walk(chosen.normalized_root))
    assert not any(s.representative_bindings for s in chosen.selections)
    assert any(n.execution_condition for n in walk(chosen.normalized_root))
