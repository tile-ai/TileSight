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
    assert choice.basis == 'thread_domain' and choice.attribution_complete
    symbols = {s.symbol_id: s.name for s in chosen.queries.index.symbols}
    assert {symbols[c] for c in choice.coordinate_ids} == {'tx'}
    assert choice.representative_bindings[0][1:] == ('i',0)
    group = next(n for n in walk_structure(chosen.normalized_root) if n.participation)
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
def test_declared_input_content_keeps_address_but_not_value_coordinates(indexed):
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
    assert choice.basis == 'assumed_first'
    query = next(r for r in chosen.queries.results if r.request.use_id == choice.condition_use)
    assert bool(query.coordinate_ids) == indexed
    assert not query.value_coordinate_ids
    assert query.value_attribution_complete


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
    assert [s.basis for s in chosen.selections] == ['resolved', 'resolved']
    assert len(chosen.selections[0].representative_bindings) == 1
    assert not chosen.selections[1].representative_bindings


def test_slot_enumeration_retains_outer_and_inner_coordinates():
    from tilesight_for_tilelang.semantics.structure_pass import walk_structure
    t, Context, select = setup()
    k, slot, alias = [t.Var(n, 'int32') for n in ('k', 'slot', 'stage')]
    chosen = select(t.For(k, 0, 128, t.ForKind.SERIAL, t.SeqStmt([
        t.Bind(alias, k % 3), t.For(slot, 0, 3, t.ForKind.UNROLLED,
            t.IfThenElse(alias == slot, t.Evaluate(1), None))])))
    choice = chosen.selections[0]
    assert choice.basis == 'resolved' and len(choice.representative_bindings) == 2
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


def test_selected_first_round_does_not_serialize_unselected_alternatives():
    from tilesight_for_tilelang.semantics.dependency_pass import analyze_dependencies, dependency_report
    from tilesight_for_tilelang.semantics.structure_pass import walk_structure
    t, Context, select = setup()
    k = t.Var('k', 'int32')
    s = t.decl_buffer((1,), 'int32', scope='shared')
    chosen = select(t.For(k, 0, 8, t.ForKind.SERIAL,
        t.IfThenElse(k % 2 == 0, t.BufferStore(s, 1, [0]), t.BufferStore(s, 2, [0]))))
    result = analyze_dependencies(chosen)
    report = dependency_report(result)
    assert chosen.selections[0].representative_bindings
    assert not any(n.execution_condition is not None for n in walk_structure(chosen.normalized_root))
    stores = {e.endpoint_id for e in result.endpoints if e.site.kind == 'store'}
    assert len(stores) == 1
    assert not any(r.source in stores and r.target in stores for r in result.relations)
    assert all(r.provenance == 'expression_operand_value' or
               (r.kind == 'issue_order' and r.source not in stores and r.target in stores)
               for r in result.relations)


@pytest.mark.parametrize('alias', ['direct', 'binding', 'private_cell'])
def test_numeric_compare_swap_uses_first_arm_without_simulating_data(alias):
    from tilesight_for_tilelang.semantics.structure_pass import walk_structure
    t, Context, select = setup()
    k, v1, v2 = [t.Var(n, 'int32') for n in ('k', 'v1', 'v2')]
    scores = t.decl_buffer((8,), 'int32', name='scores', scope='shared')
    indices = t.decl_buffer((8,), 'int32', name='indices', scope='shared')
    a, b = scores[k], scores[k+1]
    prefix = [t.BufferStore(scores, 7, [k]), t.BufferStore(indices, k, [k])]
    if alias == 'binding':
        prefix += [t.Bind(v1, a), t.Bind(v2, b)]
        a, b = v1, v2
    elif alias == 'private_cell':
        left = t.decl_buffer((1,), 'int32', name='left', scope='local.var')
        right = t.decl_buffer((1,), 'int32', name='right', scope='local.var')
        prefix += [t.BufferStore(left, a, [0]), t.BufferStore(right, b, [0])]
        a, b = left[0], right[0]
    condition = t.Or(a < b, t.And(a == b, indices[k] < indices[k+1]))
    chosen = select(t.For(k, 0, 7, t.ForKind.SERIAL, t.SeqStmt([
        *prefix, t.IfThenElse(condition, t.BufferStore(scores, b, [k]), t.Evaluate(0)),
        t.Evaluate(t.call_intrin('int32', 'tirx.tvm_storage_sync', 'shared'))])))
    choice = chosen.selections[0]
    assert choice.arm == 'then' and choice.basis == 'assumed_first'
    assert choice.attribution_complete and not choice.coordinate_ids
    query = next(r for r in chosen.queries.results if r.request.use_id == choice.condition_use)
    assert query.coordinate_ids and 'memory_version_unresolved' in query.reasons
    assert not query.value_coordinate_ids and query.value_attribution_complete
    assert not any(n.execution_condition for n in walk_structure(chosen.normalized_root))
    assert any('storage_sync' in site.name for site in chosen.operation_sites)


def test_data_and_direct_loop_coordinate_preserve_execution_condition():
    t, Context, select = setup()
    k = t.Var('k', 'int32')
    a = t.decl_buffer((8,), 'int32', name='a')
    ctx = Context({})
    ctx.input_buffers.add(a.data)
    chosen = select(t.For(k, 0, 8, t.ForKind.SERIAL,
        t.IfThenElse(t.And(k % 2 == 0, a[k] > 0), t.Evaluate(1), t.Evaluate(2))), ctx)
    assert chosen.selections[0].basis == 'execution_domain'
    assert chosen.selections[0].coordinate_ids


def test_saved_coordinate_is_not_mistaken_for_numerical_data():
    t, Context, select = setup()
    k = t.Var('k', 'int32')
    s = t.decl_buffer((1,), 'int32', scope='local.var')
    chosen = select(t.For(k, 0, 8, t.ForKind.SERIAL, t.SeqStmt([
        t.BufferStore(s, k % 3, [0]),
        t.IfThenElse(s[0] == 0, t.Evaluate(1), t.Evaluate(2))])))
    assert chosen.selections[0].basis == 'resolved'
    assert chosen.selections[0].representative_bindings[0][1:] == ('k',0)
    assert chosen.selections[0].attribution_complete


def test_unknown_data_address_still_records_incomplete_attribution():
    t, Context, select = setup()
    k, unknown = t.Var('k', 'int32'), t.Var('unknown', 'int32')
    a = t.decl_buffer((8,), 'int32', name='a', scope='shared')
    chosen = select(t.For(k, 0, 8, t.ForKind.SERIAL, t.SeqStmt([
        t.BufferStore(a, 1, [k]),
        t.IfThenElse(a[unknown] > 0, t.Evaluate(1), None)])))
    assert chosen.selections[0].basis == 'incomplete_attribution'
    assert not chosen.selections[0].attribution_complete


def test_supplied_content_still_resolves_before_first_arm_policy():
    t, Context, select = setup()
    a = t.decl_buffer((2,), 'int32', name='a')
    ctx = Context({})
    ctx.contents[a.data] = ((2,), (3, 7))
    ctx.content_views[a.data] = a
    ctx.input_buffers.add(a.data)
    chosen = select(t.IfThenElse(a[0] > a[1], t.Evaluate(1), t.Evaluate(2)), ctx)
    assert chosen.selections[0].basis == 'resolved'
    assert chosen.selections[0].arm == 'else'


def test_data_load_predicate_retains_direct_coordinate_dependency():
    t, Context, select = setup()
    k = t.Var('k', 'int32')
    a = t.decl_buffer((8,), 'int32', name='a', scope='shared')
    chosen = select(t.For(k, 0, 8, t.ForKind.SERIAL, t.SeqStmt([
        t.BufferStore(a, 1, [k]),
        t.IfThenElse(t.BufferLoad(a, [0], predicate=k < 4) > 0, t.Evaluate(1), None)])))
    assert chosen.selections[0].basis == 'execution_domain'
    assert chosen.selections[0].coordinate_ids


def test_supplied_symbolic_lookup_keeps_actual_value_dependence():
    t, Context, select = setup()
    k = t.Var('k', 'int32')
    a = t.decl_buffer((2,), 'int32', name='a')
    ctx = Context({})
    ctx.contents[a.data] = ((2,), (0, 1))
    ctx.content_views[a.data] = a
    ctx.input_buffers.add(a.data)
    chosen = select(t.For(k, 0, 2, t.ForKind.SERIAL,
        t.IfThenElse(a[k] > 0, t.Evaluate(1), t.Evaluate(2))), ctx)
    assert chosen.selections[0].basis == 'resolved'
    assert chosen.selections[0].arm == 'else'
    assert chosen.selections[0].representative_bindings[0][1:] == ('k',0)
    assert chosen.selections[0].attribution_complete


@pytest.mark.parametrize('alias', ['binding', 'captured_private'])
def test_explicit_cta_binding_flows_through_aliases_and_validates_domain(alias):
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, walk_structure
    from tilesight_for_tilelang.semantics.scoped_context import restore_expressions
    t, Context, _ = setup()
    bx, saved = t.Var('bx', 'int32'), t.Var('saved', 'int32')
    axis = t.IterVar(None, bx, t.IterVar.ThreadIndex, 'blockIdx.x')
    ctx = Context({})
    value = saved
    if alias == 'captured_private':
        cell = t.decl_buffer((1,), 'int32', scope='local.var')
        ctx.loads[cell.data] = bx + 1
        ctx.scalar_buffers[cell.data] = cell
        value = cell[0]
    body = t.IfThenElse(value < 3, t.Evaluate(1), t.Evaluate(2))
    if alias == 'binding':
        body = t.SeqStmt([t.Bind(saved, bx+1), body])
    original = analyze_structure(t.AttrStmt(axis, 'thread_extent', 8, body), ctx)
    symbol = next(c.symbol_id for c in original.queries.index.coordinates if c.kind == 'cta')
    chosen = select_branches(original, coordinate_bindings=((symbol, 2),))
    assert chosen.selections[0].arm == 'else' and chosen.selections[0].basis == 'resolved'
    leaf = next(n for n in walk_structure(chosen.normalized_root) if n.kind == 'evaluate')
    context = restore_expressions(leaf.context.expressions)
    assert int(context.ranges[bx].min) == 2 and int(context.ranges[bx].extent) == 1
    with pytest.raises(ValueError, match='outside physical launch'):
        select_branches(original, coordinate_bindings=((symbol, 8),))
