"""Shared expression queries, independently of structure/work/dependency engines."""

import json
import pytest

from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.contracts import ExpressionQuery
from tilesight_for_tilelang.semantics.expression_index import build_query_index, query_index_report
from tilesight_for_tilelang.semantics.expression_query import ExpressionResolver
from tilesight_for_tilelang.semantics.structure import extract_structure

pytestmark = needs_tilelang


def native():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    return tvm, tvm.tirx, ExpressionContext


def setup(statement):
    index = build_query_index(extract_structure(statement))
    return index, ExpressionResolver(index)


def last_query(statement, context=None, *, operand='condition', stage='structure', form='symbolic', protected=()):
    _, _, Context = native()
    index, resolver = setup(statement)
    use = [u for u in index.uses if u.operand == operand][-1]
    result = resolver.resolve(ExpressionQuery(use.use_id, stage, requested_form=form),
                              context or Context({}), protected_coordinates=protected)
    return index, result


@pytest.mark.parametrize('supplied', [False, True])
def test_direct_and_alias_input_use_same_resolution_rules(supplied):
    _, t, Context = native()
    a = t.decl_buffer((1,), 'int32', name='A')
    x = t.Var('x', 'int32')
    read = t.BufferLoad(a, [0])
    branch = lambda value: t.IfThenElse(value == 0, t.Evaluate(1), t.Evaluate(2))
    context = Context({})
    if supplied:
        context.contents[a.data] = ((1,), ('fill', 0))
        context.content_views[a.data] = a
    _, direct = last_query(branch(read), context)
    _, alias = last_query(t.SeqStmt([t.Bind(x, read), branch(x)]), context)
    assert direct.status == alias.status == ('constant' if supplied else 'runtime')
    if supplied:
        assert int(direct.value) == int(alias.value) == 1
    assert direct.reference_ids and alias.reference_ids and alias.definition_ids


def test_alias_reads_definition_time_input_not_later_modified_memory():
    _, t, Context = native()
    a = t.decl_buffer((1,), 'int32', name='A')
    x = t.Var('x', 'int32')
    ctx = Context({})
    ctx.contents[a.data] = ((1,), ('fill', 4))
    ctx.content_views[a.data] = a
    prefix = [t.Bind(x, t.BufferLoad(a, [0])), t.BufferStore(a, 9, [0])]
    _, alias = last_query(t.SeqStmt(prefix + [t.IfThenElse(x == 4, t.Evaluate(1), t.Evaluate(0))]), ctx)
    _, direct = last_query(t.SeqStmt(prefix + [t.IfThenElse(t.BufferLoad(a, [0]) == 4, t.Evaluate(1), t.Evaluate(0))]), ctx)
    assert alias.status == 'constant' and int(alias.value) == 1
    assert direct.status == 'unresolved' and 'memory_version_unresolved' in direct.reasons


def test_position_identity_freezes_alias_across_reassignment():
    _, t, _ = native()
    a, alias = t.Var('a', 'int32'), t.Var('alias', 'int32')
    _, result = last_query(t.SeqStmt([t.Bind(a, 2), t.Bind(alias, a), t.Bind(a, 9),
        t.IfThenElse(alias == 2, t.Evaluate(1), t.Evaluate(0))]))
    assert result.status == 'constant' and int(result.value) == 1


def test_same_name_arrays_and_element_uses_have_distinct_public_identity():
    _, t, _ = native()
    a, b = (t.decl_buffer((2,), 'int32', name='same') for _ in range(2))
    condition = t.BufferLoad(a, [0]) + t.BufferLoad(a, [1]) > t.BufferLoad(b, [0])
    index, _ = setup(t.IfThenElse(condition, t.Evaluate(1), t.Evaluate(0)))
    report = query_index_report(index)
    json.dumps(report)
    refs = [r for r in report['uses'][0]['references'] if r['kind'] == 'memory']
    assert len(refs) == 3 and len({r['reference_id'] for r in refs}) == 3
    assert refs[0]['symbol_id'] == refs[1]['symbol_id'] != refs[2]['symbol_id']


def test_identity_is_repeatable_and_same_names_do_not_merge_vars():
    _, t, _ = native()
    a, b = t.Var('v', 'int32'), t.Var('v', 'int32')
    stmt = t.SeqStmt([t.Bind(a, 3), t.Bind(b, 4), t.IfThenElse(a < b, t.Evaluate(1), t.Evaluate(0))])
    index, result = last_query(stmt)
    second, _ = setup(stmt)
    assert query_index_report(index) == query_index_report(second)
    assert len([s for s in index.symbols if s.name == 'v']) == 2
    assert result.status == 'constant' and int(result.value) == 1


@pytest.mark.parametrize('predicate', [0, 1])
def test_predicated_store_keeps_unchanged_definition(predicate):
    _, t, _ = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='s')
    stmt = t.SeqStmt([t.BufferStore(s, 4, [0]),
        t.BufferStore(s, 8, [0], predicate=t.IntImm('bool', predicate)),
        t.IfThenElse(t.BufferLoad(s, [0]) == (8 if predicate else 4), t.Evaluate(1), t.Evaluate(0))])
    index, result = last_query(stmt)
    assert result.status == 'constant' and int(result.value) == 1
    if not predicate:
        record = next(d for d in index.definitions if d.kind == 'conditional_store')
        assert dict(record.alternatives)['else'] is not None


def test_symbolic_condition_preserves_both_scalar_alternatives():
    _, t, _ = native()
    p = t.Var('p', 'bool')
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='s')
    stmt = t.SeqStmt([t.BufferStore(s, 4, [0]),
        t.IfThenElse(p, t.BufferStore(s, 8, [0]), None),
        t.IfThenElse(t.BufferLoad(s, [0]) > 6, t.Evaluate(1), t.Evaluate(0))])
    _, result = last_query(stmt)
    assert result.status == 'symbolic' and 'p' in str(result.value)


def test_zero_trip_nested_loop_preserves_initialization_without_solving_body():
    _, t, _ = native()
    k, j = t.Var('k', 'int32'), t.Var('j', 'int32')
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='s')
    stmt = t.SeqStmt([t.BufferStore(s, 4, [0]),
        t.For(k, 0, 0, t.ForKind.SERIAL, t.For(j, 0, 5, t.ForKind.SERIAL,
            t.BufferStore(s, t.call_extern('int32', 'unavailable_value'), [0]))),
        t.IfThenElse(t.BufferLoad(s, [0]) == 4, t.Evaluate(1), t.Evaluate(0))])
    _, result = last_query(stmt)
    assert result.status == 'constant' and int(result.value) == 1
    assert not result.reasons


def test_complex_counter_stops_without_erasing_entry_alternative():
    _, t, _ = native()
    k, j = t.Var('k', 'int32'), t.Var('j', 'int32')
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='gi')
    stmt = t.SeqStmt([t.BufferStore(s, 0, [0]),
        t.For(k, 0, 3, t.ForKind.SERIAL, t.For(j, 0, 5, t.ForKind.SERIAL,
            t.BufferStore(s, t.BufferLoad(s, [0]) + 1, [0]))),
        t.IfThenElse(t.BufferLoad(s, [0]) % 3 == 0, t.Evaluate(1), t.Evaluate(0))])
    index, result = last_query(stmt)
    assert result.status == 'unresolved' and 'loop_state_rule_unavailable' in result.reasons
    assert all(dict(d.alternatives)['entry'] is not None for d in index.definitions if d.kind == 'loop_exit')


def test_single_trip_exit_specializes_only_exited_coordinate():
    _, t, _ = native()
    k = t.Var('k', 'int32')
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='s')
    stmt = t.SeqStmt([t.For(k, 3, 1, t.ForKind.SERIAL, t.BufferStore(s, k + 2, [0])),
        t.IfThenElse(t.BufferLoad(s, [0]) == 5, t.Evaluate(1), t.Evaluate(0))])
    _, result = last_query(stmt)
    assert result.status == 'constant' and int(result.value) == 1


def test_shared_resolver_stage_labels_do_not_change_semantics():
    _, t, Context = native()
    n, k = t.Var('n', 'int32'), t.Var('k', 'int32')
    index, resolver = setup(t.SeqStmt([t.Bind(n, 4), t.For(k, 0, n, t.ForKind.SERIAL, t.Evaluate(k))]))
    use = next(u for u in index.uses if u.operand == 'extent')
    results = [resolver.resolve(ExpressionQuery(use.use_id, stage), Context({}))
               for stage in ('structure', 'workload', 'dependency')]
    assert all(r.status == 'constant' and int(r.value) == 4 for r in results)
    assert len({(r.reference_ids, r.definition_ids, r.reasons) for r in results}) == 1


def test_context_and_requested_form_are_not_cross_cached():
    tvm, t, Context = native()
    n = t.Var('n', 'int32')
    index, resolver = setup(t.IfThenElse(n > 2, t.Evaluate(1), t.Evaluate(0)))
    uid = index.uses[0].use_id
    a = resolver.resolve(ExpressionQuery(uid), Context({n: 1}))
    b = resolver.resolve(ExpressionQuery(uid), Context({n: 4}))
    c = resolver.resolve(ExpressionQuery(uid), Context({n: 1}), protected_coordinates=(n,))
    assert int(a.value) == 0 and int(b.value) == 1 and c.status == 'symbolic'
    d = resolver.resolve(ExpressionQuery(uid, requested_form='constant'), Context({}))
    assert d.status == 'unresolved' and 'requested_constant_unavailable' in d.reasons


def test_unknown_call_is_unresolved_not_assumed_runtime():
    _, t, _ = native()
    x = t.Var('x', 'int32')
    _, result = last_query(t.SeqStmt([t.Bind(x, t.call_extern('int32', 'unknown_call')),
        t.IfThenElse(x > 0, t.Evaluate(1), t.Evaluate(0))]))
    assert result.status == 'unresolved'
    assert any(r.startswith('call_rule_unavailable:') for r in result.reasons)


def test_registered_runtime_result_is_retained_after_attempt():
    tvm, t, _ = native()
    x = t.Var('x', 'float32')
    rng = t.Call('float32', tvm.ir.Op.get('tl.rng_rand_float'), [t.StringImm('uniform')])
    _, result = last_query(t.SeqStmt([t.Bind(x, rng),
        t.IfThenElse(x > 0, t.Evaluate(1), t.Evaluate(0))]))
    assert result.status == 'runtime' and result.definition_ids


def test_opaque_pointer_effect_cannot_reuse_old_scalar():
    _, t, _ = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='s')
    stmt = t.SeqStmt([t.BufferStore(s, 4, [0]),
        t.Evaluate(t.call_extern('int32', 'mutate', t.address_of(t.BufferLoad(s, [0])))),
        t.IfThenElse(t.BufferLoad(s, [0]) == 4, t.Evaluate(1), t.Evaluate(0))])
    _, result = last_query(stmt)
    assert result.status == 'unresolved'


def test_unused_data_computation_is_inventory_only():
    _, t, _ = native()
    x = t.Var('accum', 'float32')
    a = t.decl_buffer((1,), 'float32', name='logsum')
    index, _ = setup(t.SeqStmt([t.Bind(x, t.call_extern('float32', 'do_not_execute')),
        t.BufferStore(a, x, [0])]))
    assert index.uses and index.definitions
    # No request has been issued; the inventory contains no interpreted result.
    assert all(not hasattr(record, 'status') for record in index.definitions)


def test_all_report_references_resolve():
    _, t, _ = native()
    x = t.Var('x', 'int32')
    index, _ = setup(t.SeqStmt([t.Bind(x, 3), t.IfThenElse(x > 1, t.Evaluate(1), t.Evaluate(0))]))
    report = query_index_report(index)
    symbols = {s['symbol_id'] for s in report['symbols']}
    definitions = {d['definition_id'] for d in report['definitions']}
    uses = {u['use_id'] for u in report['uses']}
    for d in report['definitions']:
        assert d['symbol_id'] in symbols
        assert d['value_use'] is None or d['value_use'] in uses
        assert d['condition_use'] is None or d['condition_use'] in uses
        assert all(a['definition_id'] is None or a['definition_id'] in definitions for a in d['alternatives'])
    for u in report['uses']:
        assert all(r['symbol_id'] in symbols and (r['definition_id'] is None or r['definition_id'] in definitions)
                   for r in u['references'])


@pytest.mark.parametrize('extent', [0, 3])
def test_loop_effects_have_entry_body_and_exit_boundaries(extent):
    _, t, _ = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='s')
    k = t.Var('k', 'int32')
    condition = lambda: t.IfThenElse(t.BufferLoad(s, [0]) == 4, t.Evaluate(1), t.Evaluate(0))
    body = t.SeqStmt([condition(),
        t.Evaluate(t.call_extern('int32', 'mutate', t.address_of(t.BufferLoad(s, [0]))))])
    stmt = t.SeqStmt([t.BufferStore(s, 4, [0]), t.For(k, 0, extent, t.ForKind.SERIAL, body), condition()])
    index, resolver = setup(stmt)
    _, _, Context = native()
    results = [resolver.resolve(ExpressionQuery(u.use_id), Context({}))
               for u in index.uses if u.operand == 'condition']
    if extent == 0:
        assert results[-1].status == 'constant' and int(results[-1].value) == 1
    else:
        assert all(r.status == 'unresolved' for r in results)


@pytest.mark.parametrize('attribute', ['async_scope', 'unknown_scope'])
def test_uninterpreted_scope_cannot_publish_completed_scalar(attribute):
    _, t, _ = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='s')
    stmt = t.SeqStmt([t.BufferStore(s, 4, [0]),
        t.AttrStmt(s.data, attribute, 1, t.BufferStore(s, 8, [0])),
        t.IfThenElse(t.BufferLoad(s, [0]) == 8, t.Evaluate(1), t.Evaluate(0))])
    index, result = last_query(stmt)
    assert result.status == 'unresolved'
    assert any(d.kind == 'scope_exit' for d in index.definitions)


def test_scalar_view_is_checked_at_definition_not_only_at_read():
    _, t, _ = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='s')
    u = t.decl_buffer((1,), 'uint32', scope='local.var', name='u', data=s.data)
    stmt = t.SeqStmt([t.BufferStore(s, -1, [0]),
        t.IfThenElse(t.BufferLoad(u, [0]) > t.IntImm('uint32', 0), t.Evaluate(1), t.Evaluate(0))])
    _, result = last_query(stmt)
    assert result.status == 'unresolved' and 'scalar_view_mismatch' in result.reasons


def test_declbuffer_view_does_not_hide_external_storage_write():
    _, t, _ = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='s')
    stmt = t.SeqStmt([t.BufferStore(s, 4, [0]),
        t.AttrStmt(s.data, 'reduce_scope', 1,
            t.SeqStmt([t.DeclBuffer(s), t.BufferStore(s, 8, [0])])),
        t.IfThenElse(t.BufferLoad(s, [0]) == 8, t.Evaluate(1), t.Evaluate(0))])
    _, result = last_query(stmt)
    assert result.status == 'constant' and int(result.value) == 1


def test_pointer_alias_chain_uses_captured_definition():
    _, t, _ = native()
    s, other = (t.decl_buffer((1,), 'int32', scope='local.var', name=n) for n in ('s', 'other'))
    p, q = t.Var('p', 'handle'), t.Var('q', 'handle')
    prefix = [t.BufferStore(s, 4, [0]), t.Bind(p, t.address_of(t.BufferLoad(s, [0]))),
        t.Bind(q, p), t.Bind(p, t.address_of(t.BufferLoad(other, [0])))]
    condition = t.IfThenElse(t.BufferLoad(s, [0]) == 4, t.Evaluate(1), t.Evaluate(0))
    _, before = last_query(t.SeqStmt([*prefix, condition]))
    _, after = last_query(t.SeqStmt([*prefix, t.Evaluate(t.call_extern('int32', 'mutate', q)), condition]))
    assert before.status == 'constant' and int(before.value) == 1
    assert after.status == 'unresolved'


def test_arithmetic_cancellation_does_not_erase_unchecked_intermediate():
    tvm, t, _ = native()
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, walk_structure
    k = t.Var('k', 'int32')
    intermediate = t.Add(k, t.IntImm('int32', 2147483647))
    expr = t.Add(t.Sub(intermediate, intermediate), t.IntImm('int32', 64))
    statement = t.IfThenElse(expr == 64, t.Evaluate(1), t.Evaluate(0))
    _, result = last_query(statement)
    assert result.status == 'symbolic'
    assert tvm.ir.structural_equal(result.value, statement.condition)
    for form in ('constant', 'range'):
        _, demanded = last_query(statement, form=form)
        assert demanded.status == 'unresolved' and demanded.bounds is None
    structure = analyze_structure(statement)
    branch = next(n for n in walk_structure(structure.normalized_root) if n.branch)
    assert len(branch.children) == 2
    assert all(child.status != 'inactive' for _, child in branch.children)


@pytest.mark.parametrize('stage', ['structure', 'workload', 'dependency'])
def test_retained_arithmetic_and_numerical_requests_have_separate_contracts(stage):
    tvm, t, Context = native()
    i = t.Var('i', 'int32')
    expr = t.Add(i, t.IntImm('int32', 1))
    statement = t.Evaluate(expr)
    _, retained = last_query(statement, operand='value', stage=stage)
    assert retained.status == 'symbolic' and not retained.reasons
    assert tvm.ir.structural_equal(retained.value, expr)
    _, unknown_range = last_query(statement, operand='value', stage=stage, form='range')
    assert unknown_range.status == 'unresolved' and unknown_range.bounds is None
    assert 'requested_range_evaluation_unchecked' in unknown_range.reasons
    context = Context({})
    context.bind_range(i, tvm.ir.Range.from_min_extent(0, 8))
    _, bounded = last_query(statement, context, operand='value', stage=stage, form='range')
    assert bounded.status == 'symbolic' and bounded.bounds == (1, 8)
    assert tvm.ir.structural_equal(bounded.value, expr)
    _, known = last_query(statement, Context({i: 2}), operand='value', stage=stage, form='constant')
    assert known.status == 'constant' and int(known.value) == 3


@pytest.mark.parametrize('stage', ['structure', 'workload', 'dependency'])
@pytest.mark.parametrize('producer', ['runtime', 'unknown'])
def test_retained_arithmetic_preserves_producer_status_through_aliases(stage, producer):
    tvm, t, _ = native()
    v, alias = t.Var('v', 'int32'), t.Var('alias', 'int32')
    call = (t.Call('int32', tvm.ir.Op.get('tl.shfl_xor_sync'),
                  [t.IntImm('uint32', 0xffffffff), t.IntImm('int32', 1),
                   t.IntImm('int32', 1), t.IntImm('int32', 31)])
            if producer == 'runtime' else t.call_extern('int32', 'unknown_value'))
    statement = t.SeqStmt([t.Bind(v, call), t.Bind(alias, t.Add(v, t.IntImm('int32', 1))),
                          t.Evaluate(alias)])
    for form in ('symbolic', 'constant', 'range'):
        _, result = last_query(statement, operand='value', stage=stage, form=form)
        assert result.status == ('runtime' if producer == 'runtime' else 'unresolved')
        assert result.bounds is None and result.definition_ids
        assert isinstance(result.value, t.Add)


@pytest.mark.parametrize('mode', ['index', 'predicate'])
@pytest.mark.parametrize('alias', [False, True])
def test_supplied_content_never_consumes_unchecked_arithmetic(mode, alias, monkeypatch):
    _, t, Context = native()
    k, v = t.Var('k', 'int32'), t.Var('v', 'int32')
    a = t.decl_buffer((1,), 'int32', name='A')
    intermediate = t.Add(k, t.IntImm('int32', 2**31 - 1))
    cancellation = t.Sub(intermediate, intermediate)
    expr = v if alias else cancellation
    read = t.BufferLoad(a, [expr if mode == 'index' else 0],
                        predicate=expr == 0 if mode == 'predicate' else None)
    statement = t.Evaluate(read)
    if alias:
        statement = t.SeqStmt([t.Bind(v, cancellation), statement])
    context = Context({})
    context.contents[a.data] = ((1,), ('fill', 7))
    context.content_views[a.data] = a
    def forbidden(*args, **kwargs):
        raise AssertionError('unchecked arithmetic reached content lookup')
    monkeypatch.setattr(Context, '_content', forbidden)
    _, result = last_query(statement, context, operand='value')
    assert result.status == 'unresolved'
    assert 'supplied_input_evaluation_unchecked' in result.reasons


@pytest.mark.parametrize('index', [-1, 2, None])
def test_missing_contents_does_not_classify_unresolved_address_as_runtime(index):
    _, t, _ = native()
    a = t.decl_buffer((2,), 'int32', name='A')
    coord = t.Var('i', 'int32') if index is None else index
    _, result = last_query(t.IfThenElse(t.BufferLoad(a, [coord]) > 0, t.Evaluate(1), t.Evaluate(0)))
    assert result.status == 'unresolved' and 'input_address_unresolved' in result.reasons


@pytest.mark.parametrize('view', ['offset', 'stride', 'dtype', 'missing_metadata'])
def test_supplied_contents_require_coordinate_compatible_view(view):
    _, t, Context = native()
    a = t.decl_buffer((2,), 'int32', name='A')
    options = dict(data=a.data, name='alias')
    if view == 'offset':
        options['elem_offset'] = 1
    if view == 'stride':
        options['strides'] = (2,)
    alias = t.decl_buffer((2,), 'uint32' if view == 'dtype' else 'int32', **options)
    context = Context({})
    context.contents[a.data] = ((2,), (10, 20))
    if view != 'missing_metadata':
        context.content_views[a.data] = a
    _, result = last_query(t.IfThenElse(t.BufferLoad(alias, [0]) > 0, t.Evaluate(1), t.Evaluate(0)), context)
    assert result.status == 'unresolved' and 'supplied_input_view_unresolved' in result.reasons


def test_mixed_views_of_unresolved_loop_state_keep_result_dtypes():
    _, t, _ = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='s')
    u = t.decl_buffer((1,), 'uint32', scope='local.var', name='u', data=s.data)
    k = t.Var('k', 'int32')
    expr = t.And(t.BufferLoad(s, [0]) > 0, t.BufferLoad(u, [0]) > t.IntImm('uint32', 0))
    stmt = t.SeqStmt([t.BufferStore(s, 4, [0]),
        t.For(k, 0, 3, t.ForKind.SERIAL, t.BufferStore(s, t.BufferLoad(s, [0]) + 1, [0])),
        t.IfThenElse(expr, t.Evaluate(1), t.Evaluate(0))])
    _, result = last_query(stmt)
    assert result.status == 'unresolved'


def test_input_view_contract_survives_context_snapshot_roundtrip():
    _, t, _ = native()
    from tilesight_for_tilelang.semantics.context import input_context
    from tilesight_for_tilelang.semantics.scoped_context import snapshot_expressions, restore_expressions
    a = t.decl_buffer((2,), 'int32', name='A')
    stmt = t.IfThenElse(t.BufferLoad(a, [1]) == 20, t.Evaluate(1), t.Evaluate(0))
    func = t.PrimFunc([a.data], stmt, buffer_map={a.data: a})
    context, _, issues = input_context(func, {'A': [10, 20]})
    assert not issues
    restored = restore_expressions(snapshot_expressions(context))
    _, original = last_query(stmt, context)
    _, roundtrip = last_query(stmt, restored)
    assert original.status == roundtrip.status == 'constant'
    assert int(original.value) == int(roundtrip.value) == 1
    assert original.reasons == roundtrip.reasons
