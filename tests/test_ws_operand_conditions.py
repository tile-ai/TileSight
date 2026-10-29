"""Numerical alternatives preserve possible reads without solving tensor data."""
from dataclasses import replace
from unittest.mock import patch
import json
import pytest
from conftest import needs_tilelang

pytestmark = needs_tilelang


def prepared_source(*, effectful=False):
    from tilelang import tvm
    from test_ws_structure import fixture
    from test_execution_structure import run
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    t = tvm.tirx
    source = fixture()
    sums = t.decl_buffer((1,), 'float32', name='logsum', scope='local')
    left = t.decl_buffer((1,), 'float32', name='left', scope='local')
    right = t.decl_buffer((1,), 'float32', name='right', scope='local')
    unknown = t.Var('computed', 'float32')
    other = t.call_extern('float32', 'unknown_effect', right.data) if effectful else right[0] + 1
    choice = t.call_intrin('float32', tvm.ir.Op.get('tirx.if_then_else'),
                          sums[0] > 0, left[0] / sums[0], other)
    numerical = t.SeqStmt([t.BufferStore(sums, unknown, [0]), t.Evaluate(choice)])
    body = t.AttrStmt(source.node.var, WS_SCOPE_ATTRIBUTE, 1,
                     t.SeqStmt([source.body, numerical]))
    return run(t.AttrStmt(source.node, 'thread_extent', 256, body))


def test_unresolved_values_preserve_both_alternatives_and_query_evidence():
    result, report = prepared_source()
    scope, = result.ws_scopes
    guarded = [o for o in scope.operations if o.operand_guards]
    assert guarded and not scope.diagnostics
    assert {g.polarity for o in guarded for g in o.operand_guards} == {True, False}
    assert all(g.status == 'conservative_union' and g.query.status == 'unresolved'
               and 'ws_memory_value_unresolved' in g.reasons
               and 'logsum' in str(g.original_expression)
               for o in guarded for g in o.operand_guards)
    assert {o.site.name for o in guarded} == {'load', 'Div', 'Add'}
    inventory = {o.operation_id: o for o in result.operations}
    for op in guarded:
        assert op.site is inventory[op.source_operation_id].site
        assert op.activation == 'active' and op.cost_weight == (1, 1)
        assert op.participants.exact_membership
    exported = report['ws_scopes'][0]
    assert exported['operand_guard_assumption_count'] == sum(len(o.operand_guards) for o in guarded)
    for op in exported['operations']:
        for guard in op['operand_guards']:
            assert guard['query_status'] == 'unresolved' and guard['use_id']
            assert 'logsum' in guard['original_expression']
            assert guard['modeling'] == 'potential_value_and_read_union; not_definite_execution'
    json.dumps(report)


@pytest.mark.parametrize('kind,name', [
    ('store','store'), ('call','tirx.call_extern'), ('call','tl.shfl_sync'),
    ('call','tirx.ptx_commit_group'), ('call','tirx.ptx_arrive_barrier'),
    ('call','tl.tileop.copy'), ('call','tl.atomic_add'),
])
def test_value_policy_does_not_accept_effectful_sites(kind, name):
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.conditions import prepare_operand_guards
    result, _ = prepared_source()
    scope, = result.ws_scopes
    op = next(o for o in scope.operations if o.operand_guards)
    guards = prepare_operand_guards(replace(op.site, kind=kind, name=name), op.context,
                                    op.bindings, result.selected.queries.index)
    assert all(g.status == 'unresolved' for g in guards)


def test_effectful_sibling_keeps_its_own_diagnostic():
    result, _ = prepared_source(effectful=True)
    scope, = result.ws_scopes
    effect = next(o for o in scope.operations if o.site.name == 'tirx.call_extern')
    pure = [o for o in scope.operations if o.site.kind == 'load' and o.operand_guards]
    assert pure and all(g.status == 'conservative_union' for o in pure for g in o.operand_guards)
    assert any(g.status == 'unresolved' for g in effect.operand_guards)
    assert any(d.code == 'ws_operand_guard_unresolved' and effect.source_operation_id in d.explanation
               for d in scope.diagnostics)


def test_missing_query_and_other_guard_kinds_remain_gaps():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.conditions import prepare_operand_guards
    result, _ = prepared_source()
    op = next(o for o in result.ws_scopes[0].operations if o.operand_guards)
    index = result.selected.queries.index
    assert prepare_operand_guards(op.site, op.context, (), None)[0].status == 'unresolved'
    guard, = op.site.guards
    for modified in (replace(guard,path=('not_a_child',)),
                     replace(guard,kind='access_predicate'), replace(guard,kind='unknown_call_evaluation')):
        out = prepare_operand_guards(replace(op.site,guards=(modified,)),op.context,(),index)
        assert out[0].status == 'unresolved'


def test_false_outer_guard_skips_unknown_inner_query():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.contracts import QueryResult
    from tilesight_for_tilelang.semantics.expression_query import ExpressionResolver
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.conditions import prepare_operand_guards, excludes_operation
    result, _ = prepared_source()
    op = next(o for o in result.ws_scopes[0].operations if o.operand_guards)
    guard, = op.site.guards
    missing = replace(guard,operand='missing_operand')
    site = replace(op.site,guards=(guard,missing))
    def constant(request,*args,**kwargs):
        return QueryResult(request,tvm.tirx.IntImm('bool',int(not guard.polarity)),'constant')
    with patch.object(ExpressionResolver,'resolve',side_effect=constant) as query:
        out = prepare_operand_guards(site,op.context,(),result.selected.queries.index)
    assert query.call_count == 1 and excludes_operation(out)
    assert out[1].status == 'inactive' and out[1].query is None and not out[1].reasons
