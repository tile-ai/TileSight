"""One legal physical CTA owns the complete P1 scenario."""
import json

import pytest
from conftest import needs_tilelang

pytestmark = needs_tilelang


def setup():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
    return tvm.tirx, lambda stmt: select_branches(analyze_structure(stmt))


def launch(t, variable, count, body, tag='blockIdx.x'):
    return t.AttrStmt(t.IterVar(None, variable, t.IterVar.ThreadIndex, tag), 'thread_extent', count, body)


def walk(node):
    yield node
    for _, child in node.children:
        yield from walk(child)


def test_constraints_choose_one_minimum_cta_and_leave_input_immutable():
    from tilesight_for_tilelang.semantics.branch_selection import branch_selection_report
    from tilesight_for_tilelang.semantics.scheduling_plan import normalize_execution_structure, execution_structure_report
    t, select = setup()
    bx = t.Var('bx', 'int32')
    chosen = select(launch(t, bx, 8, t.IfThenElse(bx % 4 < 2,
        t.IfThenElse(bx >= 1, t.Evaluate(1), t.Evaluate(2)), t.Evaluate(3))))
    before = json.dumps(branch_selection_report(chosen), sort_keys=True)
    result = normalize_execution_structure(chosen)
    plan = result.representative_cta
    assert plan.status == 'chosen' and plan.linear_id == 1
    assert dict(plan.coordinates) == {'blockIdx.x': 1, 'blockIdx.y': 0, 'blockIdx.z': 0}
    assert [c['arm'] for c in plan.conditions] == ['then', 'then']
    assert result.selected.coordinate_bindings == plan.coordinate_bindings
    assert not any(n.kind == 'guarded_group' for n in walk(result.root))
    assert json.dumps(branch_selection_report(chosen), sort_keys=True) == before
    assert execution_structure_report(result)['representative_cta']['may_vary_by_cta']


def test_sequential_incompatible_first_arms_fall_back_to_feasible_else():
    from tilesight_for_tilelang.semantics.scheduling_plan.representative_cta import plan_representative_cta
    t, select = setup()
    bx = t.Var('bx', 'int32')
    selected = select(launch(t, bx, 4, t.SeqStmt([
        t.IfThenElse(bx == 0, t.Evaluate(1), t.Evaluate(2)),
        t.IfThenElse(bx == 1, t.Evaluate(3), t.Evaluate(4))])))
    plan = plan_representative_cta(selected)
    assert plan.status == 'chosen' and plan.linear_id == 0
    assert [c['arm'] for c in plan.conditions] == ['then', 'else']
    assert plan.conditions[1]['excluded_infeasible_arms'] == ('then',)


def test_linearization_is_x_fastest_and_all_launch_dimensions_are_bound():
    from tilesight_for_tilelang.semantics.scheduling_plan.representative_cta import plan_representative_cta
    t, select = setup()
    bx, by = t.Var('bx', 'int32'), t.Var('by', 'int32')
    selected = select(launch(t, bx, 4, launch(t, by, 2,
        t.IfThenElse(t.Or(bx == 3, by == 1), t.Evaluate(1), t.Evaluate(2)), 'blockIdx.y')))
    plan = plan_representative_cta(selected)
    assert plan.grid == (4, 2, 1) and plan.linear_id == 3
    assert dict(plan.coordinates)['blockIdx.x'] == 3
    assert dict(plan.coordinates)['blockIdx.y'] == 0
    assert len(plan.coordinate_bindings) == 2


def test_addresses_headers_and_multiplicity_use_same_cta_pipeline_stays_symbolic():
    from tilesight_for_tilelang.semantics.scheduling_plan import normalize_execution_structure
    from tilesight_for_tilelang.semantics.scoped_context import restore_expressions
    t, select = setup()
    bx, k, j = [t.Var(name, 'int32') for name in ('bx', 'k', 'j')]
    a = t.decl_buffer((128,), 'int32')
    body = t.For(k, 0, 4, t.ForKind.SERIAL,
        t.For(j, 0, bx + 1, t.ForKind.SERIAL, t.BufferStore(a, 1, [bx * 16 + k + j])),
        annotations={'tl_pipelined_num_stages': t.IntImm('int32', 2)})
    result = normalize_execution_structure(select(launch(t, bx, 8,
        t.IfThenElse(bx >= 2, body, t.Evaluate(0)))))
    assert result.representative_cta.linear_id == 2
    assert {e.extent for e in result.expansions} == {3}
    assert {p['plan'].mean_occurrences for p in result.multiplicity_plans} == {(3, 1)}
    pipeline = next(n for n in walk(result.root) if n.kind == 'pipeline_loop')
    store = next(o for o in result.operations if o.site.kind == 'store')
    context = restore_expressions(store.context.context.expressions)
    assert context.const(bx, 'chosen CTA') == 2
    address = context.subst(store.site.accesses[0].offsets[0])
    assert 'bx' not in str(address) and 'k' in str(address) and 'j' in str(address)
    assert str(context.subst(k)) == 'k'
    assert pipeline.original.loop.variable.same_as(k)


def test_mixed_loop_guard_specializes_only_cta_coordinate():
    from tilesight_for_tilelang.semantics.scheduling_plan import normalize_execution_structure
    t, select = setup()
    bx, k = t.Var('bx', 'int32'), t.Var('k', 'int32')
    result = normalize_execution_structure(select(launch(t, bx, 4,
        t.For(k, 0, 8, t.ForKind.SERIAL,
            t.IfThenElse(k + bx < 4, t.Evaluate(1), t.Evaluate(2))))))
    assert result.representative_cta.linear_id == 0
    assert not result.representative_cta.conditions
    guard = next(n.original.execution_condition for n in walk(result.root) if n.kind == 'guarded_group')
    assert 'k' in str(guard.condition.value) and 'bx' not in str(guard.condition.value)


def test_unknown_and_budget_are_not_infeasibility():
    from tilesight_for_tilelang.semantics.scheduling_plan import normalize_execution_structure
    from tilesight_for_tilelang.semantics.scheduling_plan.representative_cta import plan_representative_cta
    t, select = setup()
    bx, unknown = t.Var('bx', 'int32'), t.Var('unknown', 'int32')
    selected = select(launch(t, bx, 8, t.IfThenElse(bx > unknown, t.Evaluate(1), t.Evaluate(2))))
    result = normalize_execution_structure(selected)
    assert result.representative_cta.status == 'unresolved'
    assert result.selected is selected
    assert any(n.kind == 'guarded_group' for n in walk(result.root))
    assert not result.multiplicity_plans
    limited = select(launch(t, bx, 8, t.IfThenElse(bx == 7, t.Evaluate(1), t.Evaluate(2))))
    plan = plan_representative_cta(limited, evaluation_limit=3)
    assert plan.status == 'unresolved' and plan.reason == 'cta_search_evaluation_limit'
    assert not plan.coordinate_bindings


def test_unknown_cta_path_keeps_unrelated_pipeline_available():
    from tilesight_for_tilelang.semantics.scheduling_plan import normalize_execution_structure
    t, select = setup()
    bx, unknown, k, j = [t.Var(name, 'int32') for name in ('bx', 'unknown', 'k', 'j')]
    annotations = {'tl_pipelined_num_stages': t.IntImm('int32', 2)}
    a = t.decl_buffer((8,), 'int32')
    guarded = t.IfThenElse(bx > unknown,
        t.For(k, 0, 4, t.ForKind.SERIAL, t.BufferStore(a, 1, [k]), annotations=annotations), None)
    independent = t.For(j, 0, 8, t.ForKind.SERIAL, t.BufferStore(a, 2, [j]), annotations=annotations)
    result = normalize_execution_structure(select(launch(t, bx, 8, t.SeqStmt([guarded, independent]))))
    assert result.representative_cta.status == 'unresolved'
    assert len(result.pipeline_scopes) == 2
    assert all(s.status == 'identified' for s in result.pipeline_scopes)
    assert any(p['plan'].status == 'resolved' for p in result.multiplicity_plans)
    assert any(d.code == 'cta_path_condition_unresolved' for d in result.diagnostics)


def test_runtime_data_arm_does_not_block_representative_cta_or_constant_inner_weight():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    from tilesight_for_tilelang.semantics.scheduling_plan import normalize_execution_structure
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
    t=tvm.tirx
    bx,k,j=(t.Var(name,'int32') for name in ('bx','k','j'))
    data=t.decl_buffer((1,),'int32',name='runtime_data')
    out=t.decl_buffer((1,),'int32')
    context=ExpressionContext({})
    context.input_buffers.add(data.data)
    numerical=t.IfThenElse(t.And(bx>=0,data[0]>0),t.Evaluate(1),t.Evaluate(2))
    pipeline=t.For(k,0,bx+1,t.ForKind.SERIAL,
        t.For(j,0,64,t.ForKind.SERIAL,t.BufferStore(out,1,[0])),
        annotations={'tl_pipelined_num_stages':t.IntImm('int32',2)})
    selected=select_branches(analyze_structure(launch(t,bx,8,t.SeqStmt([numerical,pipeline])),context))
    assert selected.selections[0].basis=='execution_domain'
    result=normalize_execution_structure(selected)
    assert result.representative_cta.status=='chosen' and result.representative_cta.linear_id==0
    assert all(p['plan'].status=='resolved' for p in result.multiplicity_plans)
    expanded=[i for i in result.instances if i.bindings]
    assert expanded and all(i.cost_weight==(4,1) for i in expanded)


def test_cta_guards_under_symbolic_alternatives_do_not_constrain_global_choice():
    from tilesight_for_tilelang.semantics.scheduling_plan import normalize_execution_structure
    t, select = setup()
    bx, k = t.Var('bx', 'int32'), t.Var('k', 'int32')
    result = normalize_execution_structure(select(launch(t, bx, 4,
        t.For(k, 0, 8, t.ForKind.SERIAL, t.IfThenElse(k < 4,
            t.IfThenElse(bx >= 2, t.Evaluate(1), t.Evaluate(2)),
            t.IfThenElse(bx == 1, t.Evaluate(3), t.Evaluate(4)))))))
    assert result.representative_cta.linear_id == 0
    assert not result.representative_cta.conditions
    assert sum(n.kind == 'guarded_group' for n in walk(result.root)) == 1
    assert [s.arm for s in result.selected.selections] == ['preserve_domain', 'else', 'else']


def test_zero_launch_has_no_instances_and_unconditional_launch_selects_zero():
    from tilesight_for_tilelang.semantics.scheduling_plan import normalize_execution_structure
    t, select = setup()
    bx = t.Var('bx', 'int32')
    empty = normalize_execution_structure(select(launch(t, bx, 0, t.Evaluate(1))))
    assert empty.representative_cta.status == 'empty' and not empty.instances
    simple = normalize_execution_structure(select(launch(t, bx, 8, t.Evaluate(1))))
    assert simple.representative_cta.linear_id == 0
    assert not simple.representative_cta.may_vary_by_cta
    absent = select(t.Evaluate(1))
    result = normalize_execution_structure(absent)
    assert result.representative_cta.status == 'not_applicable'
    assert result.selected is absent


def test_existing_explicit_cta_binding_is_preserved_by_p1():
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    from tilesight_for_tilelang.semantics.scheduling_plan import normalize_execution_structure
    t, select = setup()
    bx = t.Var('bx', 'int32')
    unbound = select(launch(t, bx, 8, t.IfThenElse(bx == 2, t.Evaluate(1), t.Evaluate(2))))
    symbol = next(c.symbol_id for c in unbound.queries.index.coordinates if c.kind == 'cta')
    selected = select_branches(unbound.original, coordinate_bindings=((symbol, 2),))
    result = normalize_execution_structure(selected)
    assert result.representative_cta.linear_id == 2
    assert result.selected.coordinate_bindings == ((symbol, 2),)
    assert [s.arm for s in result.selected.selections] == ['then']


@pytest.mark.parametrize('constraint', ['range', 'value'])
def test_entry_cta_constraints_select_minimum_valid_coordinate(constraint):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
    from tilesight_for_tilelang.semantics.scheduling_plan import normalize_execution_structure
    t, _ = setup()
    bx = t.Var('bx', 'int32')
    context = ExpressionContext({})
    if constraint == 'range':
        context.bind_range(bx, tvm.ir.Range.from_min_extent(3, 2))
    else:
        context.vmap[bx] = t.IntImm('int32', 3)
    selected = select_branches(analyze_structure(launch(t, bx, 8, t.Evaluate(1)), context))
    result = normalize_execution_structure(selected)
    assert result.representative_cta.status == 'chosen'
    assert result.representative_cta.linear_id == 3


def test_zero_outer_launch_does_not_require_inactive_inner_geometry():
    from tilesight_for_tilelang.semantics.scheduling_plan import normalize_execution_structure
    t, select = setup()
    bx, by = t.Var('bx', 'int32'), t.Var('by', 'int32')
    result = normalize_execution_structure(select(launch(t, bx, 0,
        launch(t, by, 8, t.Evaluate(1), 'blockIdx.y'))))
    assert result.representative_cta.status == 'empty'
    assert not result.instances


def test_unsafe_candidate_arithmetic_is_unresolved_not_infeasible():
    from tilesight_for_tilelang.semantics.scheduling_plan.representative_cta import plan_representative_cta
    t, select = setup()
    bx = t.Var('bx', 'int32')
    selected = select(launch(t, bx, 8,
        t.IfThenElse(t.floordiv(1, bx) > 0, t.Evaluate(1), t.Evaluate(2))))
    plan = plan_representative_cta(selected)
    assert plan.status == 'unresolved'
    assert not plan.coordinate_bindings
