"""Coordinate provenance is independent of numerical evaluation success."""
import pytest
from conftest import needs_tilelang

pytestmark = needs_tilelang


def setup():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    return tvm.tirx, ExpressionContext, lambda stmt, ctx=None: select_branches(analyze_structure(stmt, ctx))


def test_nested_outer_loop_alias_and_mixed_thread_coordinate():
    from tilesight_for_tilelang.semantics.structure_pass import walk_structure
    t, Context, select = setup()
    i, j, s, tx = [t.Var(n, 'int32') for n in ('i', 'j', 's', 'tx')]
    axis = t.IterVar(None, tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    branch = t.IfThenElse(t.And(s % 2 == 0, tx < s + 1), t.Evaluate(1), t.Evaluate(2))
    chosen = select(t.AttrStmt(axis, 'thread_extent', 32, t.For(i, 0, 8, t.ForKind.SERIAL,
        t.SeqStmt([t.Bind(s, i), t.For(j, 0, 3, t.ForKind.SERIAL, branch)]))))
    choice = chosen.selections[0]
    assert choice.basis == 'execution_domain' and choice.attribution_complete
    symbols = {s.symbol_id: s.name for s in chosen.queries.index.symbols}
    assert {symbols[c] for c in choice.coordinate_ids} == {'i', 'tx'}
    group = next(n for n in walk_structure(chosen.normalized_root) if n.execution_condition)
    assert group.execution_condition.coordinate_kinds == ('loop', 'thread')
    assert len(group.children) == 2 and all(c.context.predicates for _, c in group.children)
    assert not chosen.ws_groups


@pytest.mark.parametrize('captured', ['variable', 'private_cell'])
def test_captured_entry_alias_preserves_cta_identity(captured):
    t, Context, select = setup()
    bx, alias = t.Var('bx', 'int32'), t.Var('alias', 'int32')
    axis = t.IterVar(None, bx, t.IterVar.ThreadIndex, 'blockIdx.x')
    context = Context({})
    if captured == 'variable':
        context.vmap[alias] = bx + 1
        condition = alias < 4
    else:
        cell = t.decl_buffer((1,), 'int32', name='saved', scope='local.var')
        context.loads[cell.data] = bx + 1
        context.scalar_buffers[cell.data] = cell
        condition = cell[0] < 4
    chosen = select(t.AttrStmt(axis, 'thread_extent', 8,
        t.IfThenElse(condition, t.Evaluate(1), t.Evaluate(2))), context)
    assert chosen.selections[0].basis == 'execution_domain'
    assert chosen.selections[0].attribution_complete
    assert len(chosen.issuers.scopes) == 1  # CTA choice is not a new thread role.


@pytest.mark.parametrize('leaf', ['free', 'call', 'captured_free'])
def test_incomplete_leaf_is_not_a_first_arm_scenario(leaf):
    t, Context, select = setup()
    context = Context({})
    unknown, alias = t.Var('unknown', 'int32'), t.Var('alias', 'int32')
    condition = unknown > 0
    if leaf == 'call':
        condition = t.call_extern('int32', 'runtime_zero_arg') > 0
    if leaf == 'captured_free':
        context.vmap[alias] = unknown + 1
        condition = alias > 0
    chosen = select(t.IfThenElse(condition, t.Evaluate(1), t.Evaluate(2)), context)
    assert chosen.selections[0].basis == 'incomplete_attribution'
    assert not chosen.selections[0].attribution_complete
    assert chosen.selections[0].attribution_reasons


@pytest.mark.parametrize('indexed', [False, True])
def test_declared_input_content_keeps_index_coordinates(indexed):
    t, Context, select = setup()
    tx = t.Var('tx', 'int32')
    axis = t.IterVar(None, tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    a = t.decl_buffer((32,), 'int32', name='input')
    context = Context({})
    context.input_buffers.add(a.data)
    chosen = select(t.AttrStmt(axis, 'thread_extent', 32,
        t.IfThenElse(a[tx if indexed else 0] > 0, t.Evaluate(1), t.Evaluate(2))), context)
    choice = chosen.selections[0]
    assert choice.attribution_complete
    assert choice.basis == ('thread_domain' if indexed else 'assumed_first')


def test_selected_join_does_not_reintroduce_dead_loop_dependence():
    t, Context, select = setup()
    flag, k = t.Var('flag', 'int32'), t.Var('k', 'int32')
    context = Context({})
    context.input_symbols.add(flag)
    s = t.decl_buffer((1,), 'int32', scope='local.var')
    chosen = select(t.For(k, 0, 8, t.ForKind.SERIAL, t.SeqStmt([
        t.IfThenElse(flag > 0, t.BufferStore(s, 2, [0]), t.BufferStore(s, k, [0])),
        t.IfThenElse(s[0] == 2, t.Evaluate(1), t.Evaluate(2))])), context)
    assert [s.basis for s in chosen.selections] == ['assumed_first', 'resolved']
    assert not chosen.selections[1].coordinate_ids


@pytest.mark.parametrize('symbolic', [False, True])
def test_declared_input_with_unresolved_address_is_not_an_external_value_leaf(symbolic):
    t, Context, select = setup()
    n = t.Var('n', 'int32')
    a = t.decl_buffer((32,), 'int32', name='input')
    context = Context({})
    context.input_symbols.add(n)
    context.input_buffers.add(a.data)
    chosen = select(t.IfThenElse(a[n if symbolic else 100] > 0, t.Evaluate(1), None), context)
    assert chosen.selections[0].basis == 'incomplete_attribution'
    assert 'input_address_unresolved' in chosen.selections[0].attribution_reasons


def test_loop_carried_unsupported_state_records_owning_coordinate():
    t, Context, select = setup()
    k = t.Var('k', 'int32')
    s = t.decl_buffer((1,), 'int32', scope='local.var')
    chosen = select(t.SeqStmt([t.BufferStore(s, 0, [0]), t.For(k, 0, 8, t.ForKind.SERIAL,
        t.SeqStmt([t.IfThenElse(s[0] % 3 == 0, t.Evaluate(1), t.Evaluate(2)),
                   t.BufferStore(s, t.call_extern('int32', 'unknown_update', s[0]), [0])]))]))
    choice = chosen.selections[0]
    assert choice.basis == 'execution_domain' and choice.coordinate_ids
    assert not choice.attribution_complete


def test_loop_exit_consumes_its_coordinate_but_preserves_input_choice():
    t, Context, select = setup()
    k, flag = t.Var('k', 'int32'), t.Var('flag', 'int32')
    s = t.decl_buffer((1,), 'int32', scope='local.var')
    context = Context({})
    context.input_symbols.add(flag)
    chosen = select(t.SeqStmt([t.BufferStore(s, 10, [0]),
        t.For(k, 0, 8, t.ForKind.SERIAL, t.BufferStore(s, t.Min(s[0], k-k+3), [0])),
        t.IfThenElse(flag > s[0], t.Evaluate(1), t.Evaluate(2))]), context)
    choice = chosen.selections[0]
    assert choice.basis == 'assumed_first'
    assert choice.attribution_complete and not choice.coordinate_ids


def test_shadowed_alias_name_does_not_change_coordinate_identity():
    t, Context, select = setup()
    k, first, second = [t.Var(n, 'int32') for n in ('k', 's', 's')]
    chosen = select(t.For(k, 0, 8, t.ForKind.SERIAL, t.SeqStmt([
        t.Bind(first, k), t.Bind(second, 2),
        t.IfThenElse(first < 4, t.Evaluate(1), t.Evaluate(2)),
        t.IfThenElse(second < 4, t.Evaluate(3), t.Evaluate(4))])))
    assert [s.basis for s in chosen.selections] == ['execution_domain', 'resolved']
    assert len(chosen.selections[0].coordinate_ids) == 1


def test_slot_enumeration_retains_outer_and_inner_coordinates():
    from tilesight_for_tilelang.semantics.structure_pass import walk_structure
    t, Context, select = setup()
    k, slot, alias = [t.Var(n, 'int32') for n in ('k', 'slot', 'stage')]
    chosen = select(t.For(k, 0, 128, t.ForKind.SERIAL, t.SeqStmt([
        t.Bind(alias, k % 3), t.For(slot, 0, 3, t.ForKind.UNROLLED,
            t.IfThenElse(alias == slot, t.Evaluate(1), None))])))
    choice = chosen.selections[0]
    assert choice.basis == 'execution_domain' and len(choice.coordinate_ids) == 2
    loops = [n.loop for n in walk_structure(chosen.normalized_root) if n.loop is not None]
    assert [loop.numeric_extent for loop in loops] == [128, 3]
    assert len(chosen.issuers.scopes) == 1


def test_thread_coordinate_does_not_hide_incomplete_free_operand():
    from tilesight_for_tilelang.semantics.structure_pass import walk_structure
    t, Context, select = setup()
    tx, unknown = t.Var('tx', 'int32'), t.Var('unknown', 'int32')
    axis = t.IterVar(None, tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    chosen = select(t.AttrStmt(axis, 'thread_extent', 32,
        t.IfThenElse(tx < unknown, t.Evaluate(1), t.Evaluate(2))))
    group = next(n for n in walk_structure(chosen.normalized_root) if n.participation)
    assert group.participation.classification == 'unresolved'
    assert group.participation.diagnostics
    assert chosen.coverage_status == 'limited'


def test_guarded_alternatives_never_become_sequence_edges():
    from tilesight_for_tilelang.semantics.dependency_pass import analyze_dependencies, dependency_report
    t, Context, select = setup()
    k = t.Var('k', 'int32')
    s = t.decl_buffer((1,), 'int32', scope='shared')
    chosen = select(t.For(k, 0, 8, t.ForKind.SERIAL,
        t.IfThenElse(k % 2 == 0, t.BufferStore(s, 1, [0]), t.BufferStore(s, 2, [0]))))
    result = analyze_dependencies(chosen)
    report = dependency_report(result)
    assert 'execution_condition_projection_pending' in str(report)
    stores = {e.endpoint_id for e in result.endpoints if e.site.kind == 'store'}
    assert len(stores) == 2
    assert not any(r.source in stores and r.target in stores for r in result.relations)
    assert all(r.provenance == 'expression_operand_value' for r in result.relations)
