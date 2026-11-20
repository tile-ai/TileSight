"""Semantic checks for lazy values lowered to ordinary structural branches."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api, stores, value
from tilesight_for_tilelang.frontend.pipeline import analyze_s3, analyze_s5, validate
from tilesight_for_tilelang.frontend.audit import audit_source
from tilesight_for_tilelang.frontend.work.integrate import number

pytestmark = needs_tilelang


def run(body, buffers=(), stage=analyze_s5):
    _, t = api()
    prim = t.PrimFunc([b.data for b in buffers], body, buffer_map={b.data: b for b in buffers})
    original = prim.script()
    m = stage(prim)
    assert prim.script() == original
    assert not validate(m)
    assert not audit_source(prim, m)['errors']
    return m


def lazy(t, condition, yes, no):
    return t.call_intrin('int32', 'tirx.if_then_else', condition, yes, no)


def test_resolved_value_join_exposes_branch_bounds_to_protocol_queries():
    from tilesight_for_tilelang.frontend.query import Query
    _, t = api()
    k = t.Var('task', 'int32')
    out = t.decl_buffer((7,), 'int32', name='out')
    m = run(t.For(k, 0, 7, t.ForKind.SERIAL,
        t.BufferStore(out, k*132 + lazy(t, k%2 == 0, 0, 131), [k])), (out,), stage=analyze_s3)
    q = Query(m)
    joined = next(d for d in m.definitions.values() if d.kind == 'guarded_merge'
                  and m.symbols.get(d.symbol_ref, {}).get('branch_result'))
    ctx = m.contexts[joined.context_ref]
    result = q.definition(joined.definition_id, ctx, 'protocol')
    assert result.state == 'known'
    bound = q.analyzer(ctx).const_int_bound(result.value)
    assert (int(bound.min_value), int(bound.max_value)) == (0, 131)
    # The source branch remains structural; the Select is a value-query result.
    assert any(n.kind == 'branch' for n in m.nodes.values())


@pytest.mark.parametrize('conditional', [False, True])
def test_swizzle_metadata_is_preserved_without_runtime_operations(conditional):
    _, t = api()
    out = t.decl_buffer((1,), 'int32', name='out')
    factor = lazy(t, out[0] > 0, 10, 5) if conditional else t.IntImm('int32', 10)
    config = t.call_intrin('handle', 'tirx.tvm_tuple', 'rasterization2DRow', factor)
    m = run(t.AttrStmt(t.IntImm('int32', 0), 'threadblock_swizzle_pattern', config,
                      t.BufferStore(out, 7, [0])), (out,))
    scope = next(n for n in m.nodes.values() if n.kind == 'scope')
    assert scope.attributes['value_role'] == 'metadata'
    assert m.expressions[scope.expr_refs['value']].raw.same_as(config)
    assert not scope.operation_refs
    assert not m.normalizations
    assert not m.findings
    assert not any(o.semantics['opcode'] == 'buffer_load' for o in m.operations.values())
    assert int(value(stores(m)[0]).value) == 7
    assert all(o.owner_node_ref != scope.node_id for o in m.operations.values())


def test_tuple_outside_metadata_remains_an_unexplained_operation():
    _, t = api()
    expression = t.call_intrin('handle', 'tirx.tvm_tuple', 'unexplained', 10)
    for body in (t.Evaluate(expression),
                 t.AttrStmt(t.IntImm('int32', 0), 'unknown_attribute', expression, t.Evaluate(0))):
        m = run(body)
        assert any(f['code'] == 'unknown_operation_semantics' for f in m.findings)
        assert any(o.semantics['opcode'] == 'tirx.tvm_tuple' for o in m.operations.values())


def test_thread_extent_expression_still_supplies_execution_context():
    tvm, t = api()
    out = t.decl_buffer((32,), 'int32', name='out')
    tx = t.Var('tx', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = run(t.AttrStmt(iv, 'thread_extent', t.Add(16, 16),
                      t.BufferStore(out, 1, [tx])), (out,))
    scope = next(n for n in m.nodes.values() if n.kind == 'scope')
    assert scope.attributes['value_role'] == 'execution'
    ctx = m.contexts[stores(m)[0].execution_context_ref]
    assert any(int(a['extent'].value) == 32 for a in ctx.axes)
    assert not m.findings


def test_swizzle_body_keeps_runtime_commit_and_sync_events():
    _, t = api()
    out = t.decl_buffer((1,), 'int32', name='out')
    config = t.call_intrin('handle', 'tirx.tvm_tuple', 'rasterization2DRow', 10)
    body = t.SeqStmt([
        t.Evaluate(t.call_intrin('handle', 'tirx.ptx_commit_group')),
        t.Evaluate(t.call_intrin('int32', 'tirx.tvm_storage_sync', 'shared')),
        t.BufferStore(out, 7, [0]),
    ])
    m = run(t.AttrStmt(t.IntImm('int32', 0), 'threadblock_swizzle_pattern', config, body), (out,))
    events = [o for o in m.operations.values() if o.semantics['kind'] == 'synchronization']
    assert {o.semantics['opcode'] for o in events} == {'tirx.ptx_commit_group', 'tirx.tvm_storage_sync'}
    assert all(o.semantics['kind'] == 'synchronization' and o.semantics['protocol'] for o in events)
    assert all(o.execution_context_ref and o.work['disposition'] == 'dependency_only' for o in events)
    assert not m.findings


def test_numeric_value_branch_uses_existing_s4_and_unconditional_store():
    _, t = api()
    src, dst = t.decl_buffer((16,), 'int32', name='src'), t.decl_buffer((16,), 'int32', name='dst')
    i = t.Var('i', 'int32')
    m = run(t.For(i, 0, 16, t.ForKind.PARALLEL,
        t.BufferStore(dst, lazy(t, src[i] > 0, src[i] + 1, src[i] - 1), [i])), (src, dst))
    branch = next(n for n in m.nodes.values() if n.attributes.get('s0_expression_branch'))
    assert branch.selected_edge == 'then' and branch.selection == 'modeled_first'
    store = stores(m)[0]
    assert not m.contexts[store.execution_context_ref].source_reachability
    assert not any(f['stage'] == 'S5' for f in m.findings)
    p = next(m.work_profiles[r] for r in store.work['profile_refs'] if m.work_profiles[r]['quantity']['metric'] == 'write_bytes')
    assert number(p['total'].value) == 64
    assert not any(o.local_guard_refs for o in m.operations.values())


def test_nested_branch_merge_keeps_values_and_parent_guards():
    _, t = api()
    src, out = t.decl_buffer((1,), 'int32', name='src'), t.decl_buffer((1,), 'int32', name='out')
    expression = lazy(t, src[0] > 0, lazy(t, src[0] < 10, 7, 8), 9)
    m = run(t.BufferStore(out, expression + 2, [0]), (src, out))
    assert len(m.normalizations) == 2
    assert int(value(stores(m)[0]).value) == 9
    assert all(n.selected_edge == 'then' for n in m.nodes.values() if n.kind == 'branch')


def test_unknown_condition_effect_once_and_arm_effects_stay_guarded():
    _, t = api()
    out = t.decl_buffer((1,), 'int32', name='out')
    condition = t.call_extern('int32', 'condition_once') > 0
    m = run(t.BufferStore(out, lazy(t, condition,
        t.call_extern('int32', 'chosen'), t.call_extern('int32', 'unchosen')), [0]), (out,))
    calls = [o for o in m.operations.values() if o.semantics['opcode'] == 'tirx.call_extern']
    assert len(calls) == 3
    assert sum(o.active for o in calls) == 2  # condition plus modeled first arm
    assert any(s['policy']=='ignore_unresolved_condition' for s in m.selections.values())
    assert sum(not m.contexts[o.execution_context_ref].source_reachability for o in calls if o.active) == 1


def test_eager_select_remains_eager():
    _, t = api()
    src, out = t.decl_buffer((3,), 'int32', name='src'), t.decl_buffer((1,), 'int32', name='out')
    m = run(t.BufferStore(out, t.Select(src[0] > 0, src[1], src[2]), [0]), (src, out))
    assert not m.normalizations
    assert len([o for o in m.operations.values() if o.active and o.semantics['opcode'] == 'buffer_load']) == 3


def test_ws_numerical_branch_joins_the_recorded_first_branch_model():
    _, t = api()
    src, out = t.decl_buffer((1,), 'int32', name='src'), t.decl_buffer((1,), 'int32', name='out')
    m = run(t.AttrStmt(t.IntImm('int32', 0), 'kWarpSpecializationScope', 1,
        t.BufferStore(out, lazy(t, src[0] > 0, 7, 9), [0])), (src, out))
    branch = next(n for n in m.nodes.values() if n.kind == 'branch')
    assert branch.ws_scope and branch.selected_edge == 'then'
    assert m.selections[branch.node_id]['policy']=='modeled_first'
    assert branch.attributes['ws_branch_policy']['reason']=='numerical_value_condition'
    assert int(value(stores(m)[0]).value)==7


def test_expression_let_preserves_shadowed_value():
    _, t = api()
    out = t.decl_buffer((1,), 'int32', name='out')
    v = t.Var('v', 'int32')
    expression = t.Let(v, 3, lazy(t, v > 1, v + 4, v - 4))
    m = run(t.BufferStore(out, expression, [0]), (out,))
    assert int(value(stores(m)[0]).value) == 7


def test_s3_keeps_both_arms_and_store_outside_merge():
    _, t = api()
    src, out = t.decl_buffer((1,), 'int32', name='src'), t.decl_buffer((1,), 'int32', name='out')
    m = run(t.BufferStore(out, lazy(t, src[0] > 0, src[0] + 1, src[0] - 1), [0]), (src, out), analyze_s3)
    assert all(o.active for o in m.operations.values())
    assert len([d for d in m.definitions.values() if d.kind == 'guarded_merge']) == 1
    assert not m.contexts[stores(m)[0].execution_context_ref].source_reachability


def test_repeated_native_expression_keeps_distinct_occurrence_values():
    _, t = api()
    src, out = t.decl_buffer((1,), 'int32', name='src'), t.decl_buffer((1,), 'int32', name='out')
    expression = lazy(t, src[0] > 0, 7, 9)
    m = run(t.BufferStore(out, expression + expression, [0]), (src, out))
    assert len(m.normalizations) == 2
    add = m.expressions['expr:root/value']
    left, right = (m.expressions[r] for _, r in add.children)
    assert left.symbol_ref != right.symbol_ref
    assert not add.raw.a.same_as(add.raw.b)
    assert int(value(stores(m)[0]).value) == 14


def test_thread_branch_is_not_replaced_by_representative_numerical_policy():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    out = t.decl_buffer((32,), 'int32', name='out')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = run(t.AttrStmt(iv, 'thread_extent', 32,
        t.BufferStore(out, lazy(t, tx < 16, tx + 1, tx - 1), [tx])), (out,))
    branch = next(n for n in m.nodes.values() if n.kind == 'branch')
    assert branch.selected_edge is None
    assert branch.attributes['branch_classification'] == 'participant_filter'
    for op in m.operations.values():
        if op.semantics['opcode'] in ('Add', 'Sub'):
            assert len(op.participants.value['exact_points']) == 16


def test_loop_bound_result_is_bound_without_unrolling():
    _, t = api()
    src, out = t.decl_buffer((1,), 'int32', name='src'), t.decl_buffer((8,), 'int32', name='out')
    i = t.Var('i', 'int32')
    m = run(t.For(i, 0, lazy(t, src[0] > 0, 3, 7), t.ForKind.SERIAL,
        t.BufferStore(out, 1, [i])), (src, out))
    assert len([n for n in m.nodes.values() if n.kind == 'loop']) == 1
    store = stores(m)[0]
    axis = m.contexts[store.execution_context_ref].axes[-1]
    assert int(axis['extent'].value) == 3


def test_retained_branch_result_preserves_symbolic_address():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    out = t.decl_buffer((16,), 'int32', name='out')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    index = lazy(t, tx < 16, tx, tx - 16)
    m = run(t.AttrStmt(iv, 'thread_extent', 32, t.BufferStore(out, 1, [index])), (out,))
    address = next(p for p in stores(m)[0].operands if p.role == 'address')
    assert address.address.state == 'known'
    expression = address.address.value['offsets'][0]
    for i in range(32):
        actual = tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(expression, {tx: t.const(i, 'int32')}))
        assert int(actual) == i % 16


def test_later_address_branch_does_not_move_before_store_value_effect():
    _, t = api()
    out = t.decl_buffer((2,), 'int32', name='out')
    body = t.BufferStore(out, t.call_extern('int32', 'value_first'),
        [lazy(t, t.call_extern('int32', 'index_condition') > 0, 0, 1)])
    m = run(body, (out,), analyze_s3)
    order = []
    def walk(ref):
        n = m.nodes[ref]
        for oid in n.operation_refs:
            op = m.operations[oid]
            if op.semantics['opcode'] == 'tirx.call_extern':
                order.append(str(m.expressions[op.operands[0].expr_ref].raw))
        for _, child in n.children:
            walk(child)
    walk(m.root_ref)
    assert 'value_first' in order[0] and 'index_condition' in order[1]


def test_later_locator_effect_does_not_change_earlier_source_coordinate():
    tvm, t = api()
    idx = t.decl_buffer((1,), 'int32', name='idx', scope='local')
    src, dst = t.decl_buffer((8,), 'float32', name='src'), t.decl_buffer((8,), 'float32', name='dst')
    def region(buffer, index, intent):
        return t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.region'), buffer[index], intent, 1)
    target = lazy(t, t.const(True, 'bool'), t.call_extern('int32', 'mutate_idx', idx.data), 0)
    copy = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.copy'),
        region(src, idx[0], 1), region(dst, target, 2)))
    m = run(t.SeqStmt([t.BufferStore(idx, 3, [0]), copy]), (src, dst), analyze_s3)
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.tileop.copy')
    address = op.operands[0].address
    assert address.state == 'known' and int(address.value['offsets'][0]) == 3


def test_alpha_renamed_nested_let_preserves_original_call_inventory():
    _, t = api()
    data, out = t.decl_buffer((1,), 'int32', name='data'), t.decl_buffer((1,), 'int32', name='out')
    a, b = t.Var('a', 'float32'), t.Var('b', 'float32')
    nested = t.Let(b, t.floor(a), t.Cast('int32', b + 1))
    expression = t.Let(a, t.const(3, 'float32'), lazy(t, data[0] > 0, nested, 0))
    m = run(t.BufferStore(out, expression, [0]), (data, out))
    fact = value(stores(m)[0])
    assert fact.state == 'known'
    variables = []
    t.stmt_functor.post_order_visit(fact.value,
        lambda x: variables.append(x) if type(x).__name__ in ('Var', 'SizeVar') else None)
    assert not variables
