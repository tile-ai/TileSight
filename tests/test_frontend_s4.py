"""Semantic obligations for representative scenarios and source/model isolation."""
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.frontend import analyze_s3, analyze_s4
from tilesight_for_tilelang.frontend.scenarios import select_scenarios
from tilesight_for_tilelang.frontend.pipeline import validate
from test_frontend_s3 import api, stores, value

pytestmark = needs_tilelang


def run(body, buffers=(), bindings=None):
    _, t = api()
    return analyze_s4(t.PrimFunc([b.data for b in buffers], body,
                      buffer_map={b.data: b for b in buffers}), bindings=bindings)


def test_representative_selection_preserves_symbolic_address_and_rebinds_merge():
    _, t = api()
    k = t.Var('k', 'int32')
    state = t.decl_buffer((1,), 'int32', name='state', scope='local')
    out = t.decl_buffer((8,), 'int32', name='out')
    body = t.For(k, 0, 8, t.ForKind.SERIAL, t.SeqStmt([
        t.IfThenElse(k < 2, t.BufferStore(state, 1, [0]), t.BufferStore(state, 2, [0])),
        t.BufferStore(out, state[0], [k])]))
    source = analyze_s3(t.PrimFunc([out.data], body, buffer_map={out.data: out}))
    original_contexts = dict(source.contexts)
    m = select_scenarios(source)
    final = stores(m)[-1]
    assert int(value(final).value) == 1
    address = next(p.address for p in final.operands if p.role == 'address')
    assert type(address.value['offsets'][0]).__name__ == 'Var'
    selected = next(iter(m.selections.values()))
    assert list(selected['selection_bindings'].values()) == [0]
    selected_op = stores(m)[0]
    ctx = m.contexts[selected_op.execution_context_ref]
    assert len(ctx.source_reachability) == 1 and not ctx.effective_model_guards
    assert not ctx.condition_facts
    assert not m.coordinate_bindings
    assert source.model_revision == 0 and source.contexts == original_contexts
    assert all(n.selection != 'representative_round' for n in source.nodes.values())
    assert not validate(m)


def test_nested_nonzero_first_iteration_and_work_count_axes():
    _, t = api()
    k, j = t.Var('k', 'int32'), t.Var('j', 'int32')
    out = t.decl_buffer((16,), 'int32', name='out')
    body = t.For(k, 3, 4, t.ForKind.SERIAL,
        t.For(j, k + 1, k + 2, t.ForKind.SERIAL,
            t.IfThenElse(j < 6, t.BufferStore(out, j, [k]), t.BufferStore(out, 0, [k]))))
    m = run(body, (out,))
    assert set(next(iter(m.selections.values()))['selection_bindings'].values()) == {3, 4}
    assert len([n for n in m.nodes.values() if n.kind == 'loop']) == 2
    variation = m.work_variations[stores(m)[0].instance_id]
    assert variation['nested_count_axis_ids'] and variation['averaging_axis_ids']
    assert not validate(m)


def test_logical_mask_and_thread_filter_remain_exact():
    tvm, t = api()
    tx, i = t.Var('tx', 'int32'), t.Var('i', 'int32')
    out = t.decl_buffer((32,), 'int32', name='out')
    body = t.For(i, 0, 32, t.ForKind.PARALLEL,
        t.IfThenElse(i < 16, t.IfThenElse(tx < 8, t.BufferStore(out, 1, [i]), None), None))
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = run(t.AttrStmt(iv, 'thread_extent', 32, body), (out,))
    branches = [n for n in m.nodes.values() if n.kind == 'branch']
    assert {n.attributes['branch_classification'] for n in branches} == {'logical_mask', 'participant_filter'}
    assert all(n.selected_edge is None for n in branches)
    assert int(stores(m)[0].participants.value['count'].value) == 8
    assert len(m.contexts[stores(m)[0].execution_context_ref].condition_facts) == 2


def test_ws_loop_guard_is_not_representative_selected():
    _, t = api()
    k = t.Var('k', 'int32'); out = t.decl_buffer((8,), 'int32', name='out')
    body = t.For(k, 0, 8, t.ForKind.SERIAL, t.IfThenElse(k > 0, t.BufferStore(out, 1, [k]), None))
    source = analyze_s3(t.PrimFunc([out.data], body, buffer_map={out.data: out}))
    for n in source.nodes.values():
        n.ws_scope = True
    m = select_scenarios(source)
    branch = next(n for n in m.nodes.values() if n.kind == 'branch')
    assert branch.selected_edge is None and branch.attributes['branch_classification'] == 'boundary_guard'
    assert not m.selections


def test_cta_zero_is_not_replaced_to_activate_nested_path():
    tvm, t = api()
    bx, by = t.Var('bx', 'int32'), t.Var('by', 'int32')
    out = t.decl_buffer((8,), 'int32', name='out')
    body = t.IfThenElse(bx >= 1, t.IfThenElse(bx + by >= 3, t.BufferStore(out, bx + by * 4, [bx]), None), None)
    for v, tag, n in ((bx, 'blockIdx.x', 4), (by, 'blockIdx.y', 2)):
        body = t.AttrStmt(t.IterVar(tvm.ir.Range(0, n), v, t.IterVar.ThreadIndex, tag), 'thread_extent', n, body)
    m = run(body, (out,))
    named = {m.symbols[s]['name']: v for s, v in m.coordinate_bindings.items()}
    assert named == {'bx': 0, 'by': 0}
    assert not stores(m)
    assert m.scenarios['scenario:0']['policy'] == 'representative_cta_zero'
    assert not validate(m)


def test_unknown_call_and_modulo_topology_are_not_defaulted():
    _, t = api()
    k = t.Var('k', 'int32'); out = t.decl_buffer((8,), 'int32', name='out')
    for guard in (t.call_extern('bool', 'unknown_predicate'), k % 2 == 0):
        m = run(t.For(k, 0, 8, t.ForKind.SERIAL,
            t.IfThenElse(guard, t.BufferStore(out, 1, [k]), None)), (out,))
        if type(guard).__name__ == 'Call':
            assert any(s['policy'] == 'ignore_unresolved_condition' for s in m.selections.values())
            assert any(o.active and o.semantics['opcode']=='tirx.call_extern' for o in m.operations.values())
            continue
        assert not m.selections
        assert any(f['code'] == 'branch_topology_unresolved' for f in m.findings)


def test_zero_trip_loop_has_no_first_iteration():
    _, t = api()
    k = t.Var('k', 'int32'); out = t.decl_buffer((1,), 'int32', name='out')
    m = run(t.For(k, 3, 0, t.ForKind.SERIAL,
        t.IfThenElse(k == 3, t.BufferStore(out, 1, [0]), None)), (out,))
    assert not stores(m)
    assert not any(s['policy'] == 'representative_round' for s in m.selections.values())


def test_first_round_must_have_a_legal_participating_thread():
    tvm, t = api()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    out = t.decl_buffer((8,), 'int32', name='out')
    body = t.For(k, 0, 8, t.ForKind.SERIAL,
        t.IfThenElse(tx < k, t.IfThenElse(k == 0,
            t.BufferStore(out, 1, [k]), t.BufferStore(out, 2, [k])), None))
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = run(t.AttrStmt(iv, 'thread_extent', 32, body), (out,))
    choice = next(s for s in m.selections.values() if s['policy']=='representative_round')
    assert choice['edge'] == 'else' and list(choice['selection_bindings'].values()) == [1]
    assert int(stores(m)[0].participants.value['count'].value)==1
    assert int(value(stores(m)[0]).value) == 2


def test_bitwise_periodic_selector_is_not_first_round_selected():
    _, t = api()
    k = t.Var('k', 'int32'); out = t.decl_buffer((2,), 'int32', name='out')
    m = run(t.For(k, 0, 8, t.ForKind.SERIAL, t.IfThenElse(t.bitwise_and(k, 1) == 0,
        t.BufferStore(out, 1, [0]), t.BufferStore(out, 1, [1]))), (out,))
    assert not m.selections and len(stores(m)) == 2
    assert any(f['code'] == 'branch_topology_unresolved' for f in m.findings)


def test_representative_input_query_precedes_data_fallback():
    _, t = api()
    k = t.Var('k', 'int32'); a = t.decl_buffer((8,), 'int32', name='a')
    out = t.decl_buffer((8,), 'int32', name='out')
    m = run(t.For(k, 0, 8, t.ForKind.SERIAL, t.IfThenElse(a[k] > 0,
        t.BufferStore(out, 1, [k]), t.BufferStore(out, 2, [k]))), (a, out), {'a': [0]+[1]*7})
    choice = next(iter(m.selections.values()))
    assert choice['edge'] == 'else' and list(choice['selection_bindings'].values()) == [0]
    assert choice['policy'] == 'representative_round'


def test_selected_arm_conditions_do_not_escape_into_unconditional_successor():
    _, t = api()
    k = t.Var('k', 'int32'); out = t.decl_buffer((8,), 'int32', name='out')
    m = run(t.For(k, 0, 8, t.ForKind.SERIAL, t.SeqStmt([
        t.IfThenElse(k < 2, t.BufferStore(out, 1, [k]), None),
        t.BufferStore(out, 2, [k])])), (out,))
    arm, successor = stores(m)
    assert m.contexts[arm.execution_context_ref].source_reachability
    c = m.contexts[successor.execution_context_ref]
    assert not c.source_reachability and not c.effective_model_guards and not c.condition_facts


def test_cta_input_query_keeps_inactive_zero_instead_of_searching():
    tvm, t = api()
    bx = t.Var('bx', 'int32'); a = t.decl_buffer((2,), 'int32', name='a')
    out = t.decl_buffer((2,), 'int32', name='out')
    body = t.IfThenElse(a[bx] > 0, t.BufferStore(out, 1, [bx]), None)
    iv = t.IterVar(tvm.ir.Range(0, 2), bx, t.IterVar.ThreadIndex, 'blockIdx.x')
    m = run(t.AttrStmt(iv, 'thread_extent', 2, body), (a, out), {'a': [0, 1]})
    assert list(m.coordinate_bindings.values()) == [0]
    assert not stores(m)
    assert m.scenarios['scenario:0']['status'] == 'selected'


def test_periodic_read_address_is_not_evidence_of_a_slot_branch():
    _, t = api()
    k = t.Var('k', 'int32'); a = t.decl_buffer((2,), 'int32', name='a')
    out = t.decl_buffer((2,), 'int32', name='out')
    m = run(t.For(k, 0, 8, t.ForKind.SERIAL, t.IfThenElse(a[k % 2] > 0,
        t.BufferStore(out, 1, [0]), t.BufferStore(out, 1, [1]))), (a, out))
    assert next(iter(m.selections.values()))['policy'] == 'modeled_first'
    assert len(stores(m)) == 1
    branch = next(n for n in m.nodes.values() if n.kind == 'branch')
    attr = branch.attributes['predicate_attribution']
    assert attr['address_axis_ids'] and not attr['value_axis_ids']
    assert not branch.attributes.get('potential_periodic_selector')


def test_unrelated_unknown_inner_extent_does_not_block_round_selection():
    _, t = api()
    round_, s, count = (t.Var(n, 'int32') for n in ('round', 's', 'count'))
    out = t.decl_buffer((4,), 'int32', name='out')
    m = run(t.For(round_, 0, 4, t.ForKind.SERIAL,
        t.For(s, 0, count, t.ForKind.SERIAL, t.IfThenElse(round_ == 3,
            t.BufferStore(out, 1, [round_]), t.BufferStore(out, 2, [round_])))), (out,))
    choice = next(iter(m.selections.values()))
    assert choice['policy'] == 'representative_round' and choice['edge'] == 'else'
    assert {m.symbols[k]['name']: v for k, v in choice['selection_bindings'].items()} == {'round': 0}
    assert not m.coordinate_bindings and not validate(m)


def test_unknown_relevant_extent_still_blocks_coordinate_selection():
    _, t = api()
    s, count = t.Var('s', 'int32'), t.Var('count', 'int32')
    out = t.decl_buffer((4,), 'int32', name='out')
    m = run(t.For(s, 0, count, t.ForKind.SERIAL, t.IfThenElse(s == 3,
        t.BufferStore(out, 1, [s]), None)), (out,))
    assert not m.selections
    assert any(f['code'] == 'representative_iteration_unresolved' for f in m.findings)


def test_unknown_scores_are_numerical_even_when_local_state_is_recurrent():
    _, t = api()
    j = t.Var('j', 'int32')
    scores = t.decl_buffer((8,), 'float32', name='scores')
    best = t.decl_buffer((1,), 'float32', name='best', scope='local')
    out = t.decl_buffer((8,), 'float32', name='out')
    body = t.SeqStmt([t.BufferStore(best, t.const(0, 'float32'), [0]),
        t.For(j, 0, 8, t.ForKind.SERIAL, t.IfThenElse(scores[j] > best[0],
            t.SeqStmt([t.BufferStore(best, scores[j], [0]), t.BufferStore(out, best[0], [j])]), None))])
    source = analyze_s3(t.PrimFunc([scores.data, out.data], body,
        buffer_map={scores.data: scores, out.data: out}))
    branch = next(n for n in source.nodes.values() if n.kind == 'branch')
    attr = branch.attributes['predicate_attribution']
    assert attr['complete'] and attr['data_refs'] and attr['address_axis_ids']
    assert not attr['value_axis_ids']
    m = select_scenarios(source)
    assert next(iter(m.selections.values()))['policy'] == 'modeled_first'
    assert not validate(m)


def test_thread_coordinate_alias_stays_a_participant_guard():
    tvm, t = api()
    tx, s = t.Var('tx', 'int32'), t.Var('s', 'int32')
    limit = t.decl_buffer((1,), 'int32', name='limit')
    out = t.decl_buffer((32,), 'int32', name='out')
    body = t.SeqStmt([t.Bind(s, tx), t.IfThenElse(s < limit[0], t.BufferStore(out, 1, [tx]), None)])
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = run(t.AttrStmt(iv, 'thread_extent', 32, body), (limit, out))
    assert any(s['policy'] == 'ignore_unresolved_condition' for s in m.selections.values())
    branch = next(n for n in m.nodes.values() if n.kind == 'branch')
    assert branch.attributes.get('source_branch_classification', branch.attributes['branch_classification']) == 'participant_filter'


def test_inactive_cta_zero_does_not_select_inner_unknown_data_branch():
    tvm, t = api()
    bx, i = t.Var('bx', 'int32'), t.Var('i', 'int32')
    slots = t.decl_buffer((16,), 'int32', name='slots')
    out = t.decl_buffer((16,), 'int32', name='out')
    body = t.IfThenElse(bx >= 1, t.For(i, 0, 8, t.ForKind.PARALLEL,
        t.IfThenElse(slots[bx*8+i] >= 0, t.BufferStore(out, 1, [bx*8+i]), None)), None)
    iv = t.IterVar(tvm.ir.Range(0, 2), bx, t.IterVar.ThreadIndex, 'blockIdx.x')
    m = run(t.AttrStmt(iv, 'thread_extent', 2, body), (slots, out))
    assert list(m.coordinate_bindings.values()) == [0]
    assert m.scenarios['scenario:0']['status'] == 'selected'
    assert not stores(m)
    assert not any(s['policy'] == 'modeled_first' for s in m.selections.values())
    assert not validate(m)


def test_unknown_effect_does_not_become_a_numerical_model_assumption():
    _, t = api()
    state = t.decl_buffer((1,), 'int32', name='state', scope='local')
    out = t.decl_buffer((1,), 'int32', name='out')
    body = t.SeqStmt([t.BufferStore(state, 1, [0]),
        t.Evaluate(t.call_extern('int32', 'unknown_write', state.data)),
        t.IfThenElse(state[0] > 0, t.BufferStore(out, 1, [0]), None)])
    m = run(body, (out,))
    assert any(s['policy'] == 'ignore_unresolved_condition' for s in m.selections.values())
    attr = next(n for n in m.nodes.values() if n.kind == 'branch').attributes['predicate_attribution']
    assert not attr['complete'] and attr['unresolved_refs']


def test_thread_branch_carried_by_a_flag_preserves_control_provenance():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    flag = t.decl_buffer((1,), 'int32', name='flag', scope='local')
    out = t.decl_buffer((32,), 'int32', name='out')
    body = t.SeqStmt([t.IfThenElse(tx < 16, t.BufferStore(flag, 1, [0]),
                                 t.BufferStore(flag, 0, [0])),
        t.IfThenElse(flag[0] > 0, t.BufferStore(out, 1, [tx]), None)])
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = run(t.AttrStmt(iv, 'thread_extent', 32, body), (out,))
    assert any(s['policy'] == 'ignore_unresolved_condition' for s in m.selections.values())
    branches = [n for n in m.nodes.values() if n.kind == 'branch']
    assert all(n.attributes.get('source_branch_classification', n.attributes['branch_classification']) == 'participant_filter' for n in branches)


def test_resolved_recurrence_slot_remains_a_coordinate_condition():
    _, t = api()
    k = t.Var('k', 'int32')
    slot = t.decl_buffer((1,), 'int32', name='slot', scope='local')
    out = t.decl_buffer((2,), 'int32', name='out')
    body = t.SeqStmt([t.BufferStore(slot, 0, [0]), t.For(k, 0, 8, t.ForKind.SERIAL,
        t.SeqStmt([t.IfThenElse(slot[0] % 2 == 0, t.BufferStore(out, 1, [0]),
                              t.BufferStore(out, 1, [1])),
                   t.BufferStore(slot, slot[0]+1, [0])]))])
    m = run(body, (out,))
    assert not m.selections
    attr = next(n for n in m.nodes.values() if n.kind == 'branch').attributes['predicate_attribution']
    assert attr['periodic_value_axis_ids'] and not attr['data_refs']


def test_unrelated_store_cannot_erase_the_read_elements_thread_origin():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    state = t.decl_buffer((2,), 'int32', name='state', scope='local')
    out = t.decl_buffer((32,), 'int32', name='out')
    body = t.SeqStmt([t.BufferStore(state, tx, [0]), t.BufferStore(state, 0, [1]),
        t.IfThenElse(state[0] < 16, t.BufferStore(out, 1, [tx]), None)])
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = run(t.AttrStmt(iv, 'thread_extent', 32, body), (out,))
    assert not m.selections
    assert next(n for n in m.nodes.values() if n.kind == 'branch').attributes['branch_classification'] == 'participant_filter'


@pytest.mark.parametrize('old_data', [False, True])
def test_unsolved_toggle_recurrence_is_not_a_complete_numerical_leaf(old_data):
    _, t = api()
    k = t.Var('k', 'int32')
    slot = t.decl_buffer((1,), 'int32', name='slot', scope='local')
    data = t.decl_buffer((1,), 'int32', name='data')
    out = t.decl_buffer((2,), 'int32', name='out')
    initial = [t.BufferStore(slot, data[0], [0])] if old_data else []
    body = t.SeqStmt(initial + [t.BufferStore(slot, 0, [0]), t.For(k, 0, 8, t.ForKind.SERIAL,
        t.SeqStmt([t.BufferStore(slot, 1-slot[0], [0]),
            t.IfThenElse(slot[0] == 0, t.BufferStore(out, 1, [0]), t.BufferStore(out, 1, [1]))]))])
    m = run(body, (data, out))
    assert not m.selections
    attr = next(n for n in m.nodes.values() if n.kind == 'branch').attributes['predicate_attribution']
    assert attr['recurrence_refs'] and not attr['complete']


def test_definition_attribution_visits_a_merged_graph_without_path_replay():
    from tilesight_for_tilelang.frontend.attribution import AttributionQuery
    from tilesight_for_tilelang.frontend.query import Query
    _, t = api()
    data = t.decl_buffer((24,), 'int32', name='data')
    state = t.decl_buffer((1,), 'int32', name='state', scope='local')
    out = t.decl_buffer((1,), 'int32', name='out')
    body = t.SeqStmt([t.BufferStore(state, 0, [0])] + [
        t.IfThenElse(data[i] > 0, t.BufferStore(state, i, [0]), None) for i in range(24)] + [
        t.IfThenElse(state[0] > 0, t.BufferStore(out, 1, [0]), None)])
    m = analyze_s3(t.PrimFunc([data.data, out.data], body, buffer_map={data.data:data, out.data:out}))
    branch = [n for n in m.nodes.values() if n.kind == 'branch'][-1]
    query = AttributionQuery(Query(m))
    attr = query.get(branch.expr_refs['predicate'], m.contexts[branch.entry_context_ref])
    assert attr['complete'] and attr['data_refs']
    assert len(query.graph) < 24 * 15


def test_ws_activation_axis_is_marked_for_work_profile():
    _, t = api()
    k = t.Var('k', 'int32'); out = t.decl_buffer((8,), 'int32', name='out')
    source = analyze_s3(t.PrimFunc([out.data], t.For(k, 0, 8, t.ForKind.SERIAL,
        t.IfThenElse(k > 0, t.BufferStore(out, 1, [k]), None)), buffer_map={out.data: out}))
    for n in source.nodes.values():
        n.ws_scope = True
    m = select_scenarios(source)
    variation = m.work_variations[stores(m)[0].instance_id]
    assert variation['activation_axis_ids'] == variation['averaging_axis_ids']
    assert len(variation['averaging_axis_ids']) == 1


def test_model_recurrence_uses_selected_guard_and_ignores_inactive_effects():
    _, t = api()
    k = t.Var('k', 'int32')
    state = t.decl_buffer((1,), 'int32', name='state', scope='local')
    out = t.decl_buffer((1,), 'int32', name='out')
    body = t.SeqStmt([t.BufferStore(state, 2, [0]),
        t.For(k, 0, 8, t.ForKind.SERIAL, t.IfThenElse(k < 2,
            t.BufferStore(state, state[0] + 1, [0]),
            t.Evaluate(t.call_extern('int32', 'inactive_opaque_call', state.data)))),
        t.BufferStore(out, state[0], [0])])
    m = run(body, (out,))
    assert value(stores(m)[-1]).state == 'known'
    assert int(value(stores(m)[-1]).value) == 10
    assert not validate(m)


@pytest.mark.parametrize('dtype,size', [('int32', 1), ('float32', 1), ('int32', 2)])
def test_unknown_write_keeps_its_provenance_for_every_storage_shape(dtype, size):
    _, t = api()
    state = t.decl_buffer((size,), dtype, name='state', scope='local')
    out = t.decl_buffer((1,), 'int32', name='out')
    m = run(t.SeqStmt([t.BufferStore(state, t.const(1, dtype), [0]),
        t.Evaluate(t.call_extern('int32', 'unknown_write', state.data)),
        t.IfThenElse(state[0] > 0, t.BufferStore(out, 1, [0]), None)]), (out,))
    assert any(s['policy'] == 'ignore_unresolved_condition' for s in m.selections.values())
    attr = next(n for n in m.nodes.values() if n.kind == 'branch').attributes['predicate_attribution']
    assert attr['unresolved_refs'] and not attr['complete']


def test_uncertain_array_store_preserves_possible_thread_origin():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    state = t.decl_buffer((2,), 'int32', name='state', scope='local')
    index = t.decl_buffer((1,), 'int32', name='index')
    out = t.decl_buffer((32,), 'int32', name='out')
    body = t.SeqStmt([t.BufferStore(state, 0, [0]), t.BufferStore(state, tx, [index[0]]),
        t.IfThenElse(state[0] < 16, t.BufferStore(out, 1, [tx]), None)])
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = run(t.AttrStmt(iv, 'thread_extent', 32, body), (index, out))
    branch = next(n for n in m.nodes.values() if n.kind == 'branch')
    assert any(s['policy'] == 'ignore_unresolved_condition' for s in m.selections.values())
    assert branch.attributes.get('source_branch_classification', branch.attributes['branch_classification']) == 'participant_filter'
    assert branch.attributes['predicate_attribution']['address_unresolved_refs']


def test_float_recurrence_preserves_thread_origin_without_value_evaluation():
    tvm, t = api()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    state = t.decl_buffer((1,), 'float32', name='state', scope='local')
    out = t.decl_buffer((32,), 'int32', name='out')
    body = t.SeqStmt([t.BufferStore(state, t.Cast('float32', tx), [0]),
        t.For(k, 0, 4, t.ForKind.SERIAL, t.SeqStmt([
            t.IfThenElse(state[0] < 16, t.BufferStore(out, 1, [tx]), None),
            t.BufferStore(state, state[0] + t.const(1, 'float32'), [0])]))])
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = run(t.AttrStmt(iv, 'thread_extent', 32, body), (out,))
    assert any(s['policy'] == 'ignore_unresolved_condition' for s in m.selections.values())
    assert next(n for n in m.nodes.values() if n.kind == 'branch').attributes['source_branch_classification'] == 'participant_filter'


def test_known_round_selection_does_not_require_unknown_ancestor_activation():
    tvm, t = api()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    limits = t.decl_buffer((4,), 'int32', name='limits')
    out = t.decl_buffer((32,), 'int32', name='out')
    body = t.For(k, 0, 4, t.ForKind.SERIAL, t.IfThenElse(tx < limits[k],
        t.IfThenElse(k == 3, t.BufferStore(out, 1, [tx]), t.BufferStore(out, 2, [tx])), None))
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = run(t.AttrStmt(iv, 'thread_extent', 32, body), (limits, out))
    # The unknown outer filter is now modeled immediately; its insertion
    # order must not determine which record represents the inner round choice.
    choice = next(s for s in m.selections.values() if s['policy'] == 'representative_round')
    assert choice['edge'] == 'else' and list(choice['selection_bindings'].values()) == [0]
    active = stores(m)[0]
    assert m.contexts[active.execution_context_ref].source_reachability
    assert not m.contexts[active.execution_context_ref].effective_model_guards
    assert int(active.participants.value['count'].value) == 32
    assert any(s['policy'] == 'ignore_unresolved_condition' for s in m.selections.values())


def test_coordinate_independent_unknown_parameter_uses_existing_default_policy():
    _, t = api()
    flag = t.Var('flag', 'bool')
    out = t.decl_buffer((1,), 'int32', name='out')
    m = analyze_s4(t.PrimFunc([flag, out.data],
        t.IfThenElse(flag, t.BufferStore(out, 1, [0]), t.BufferStore(out, 2, [0])),
        buffer_map={out.data: out}))
    assert next(iter(m.selections.values()))['policy'] == 'modeled_first'


@pytest.mark.parametrize('pattern', ['region_source', 'partial_destination', 'atomic_value', 'early_exit'])
def test_memory_effect_provenance_does_not_erase_thread_coordinates(pattern):
    tvm, t = api()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    src = t.decl_buffer((2,), 'float32', scope='local', name='src')
    dst = t.decl_buffer((2,), 'float32', scope='local', name='dst')
    data = t.decl_buffer((1,), 'float32', name='data')
    out = t.decl_buffer((32,), 'int32', name='out')
    def region(buffer, count, intent):
        return t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.region'), buffer[0], intent, count)
    def copy(count):
        return t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.copy'),
            region(src, count, 1), region(dst, count, 2)))
    index = 1
    if pattern == 'region_source':
        prefix = [t.BufferStore(src, t.const(0, 'float32'), [0]),
                  t.BufferStore(src, t.Cast('float32', tx), [1]), copy(2)]
    elif pattern == 'partial_destination':
        prefix = [t.BufferStore(src, t.const(0, 'float32'), [0]),
                  t.BufferStore(dst, t.Cast('float32', tx), [1]), copy(1)]
    elif pattern == 'atomic_value':
        index = 0
        prefix = [t.BufferStore(dst, t.const(0, 'float32'), [0]),
            t.Evaluate(t.call_intrin('float32', tvm.ir.Op.get('tl.atomic_add_elem_op'), dst[0], t.Cast('float32', tx)))]
    else:
        index = 0
        prefix = [t.BufferStore(dst, t.Cast('float32', tx), [0]),
            t.For(k, 0, 4, t.ForKind.SERIAL, t.SeqStmt([
                t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.loop_break'))),
                t.BufferStore(dst, data[0], [0])]))]
    body = t.SeqStmt(prefix + [t.IfThenElse(dst[index] < 16, t.BufferStore(out, 1, [tx]), None)])
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = run(t.AttrStmt(iv, 'thread_extent', 32, body), (data, out))
    assert any(s['policy'] == 'ignore_unresolved_condition' for s in m.selections.values())
    attr = next(n for n in m.nodes.values() if n.kind == 'branch').attributes['predicate_attribution']
    assert attr['value_axis_ids']


def test_pointer_cast_escape_invalidates_preceding_memory_value():
    _, t = api()
    state = t.decl_buffer((1,), 'int32', scope='local', name='state')
    out = t.decl_buffer((1,), 'int32', name='out')
    m = run(t.SeqStmt([t.BufferStore(state, 1, [0]),
        t.Evaluate(t.call_extern('int32', 'write_by_address', t.Cast('uint64', state.data))),
        t.IfThenElse(state[0] > 0, t.BufferStore(out, 1, [0]), None)]), (out,))
    assert any(s['policy'] == 'ignore_unresolved_condition' for s in m.selections.values())


def test_copy_destination_does_not_include_source_index_state():
    tvm, t = api()
    k = t.Var('k', 'int32')
    index = t.decl_buffer((1,), 'int32', scope='local', name='index')
    src = t.decl_buffer((8,), 'float32', name='src')
    dst = t.decl_buffer((1,), 'float32', scope='local', name='dst')
    out = t.decl_buffer((1,), 'int32', name='out')
    body = t.SeqStmt([t.BufferStore(index, 3, [0]), t.For(k, 0, 4, t.ForKind.SERIAL,
        t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.copy'),
            t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.region'), src[index[0]], 1, 1),
            t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.region'), dst[0], 2, 1)))), t.BufferStore(out, index[0], [0])])
    m = run(body, (src, out))
    assert value(stores(m)[-1]).state == 'known'
    assert int(value(stores(m)[-1]).value) == 3


def test_conditional_fill_preserves_source_origin_before_model_selection():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    state = t.decl_buffer((1,), 'float32', scope='local', name='state')
    data = t.decl_buffer((1,), 'int32', name='data')
    out = t.decl_buffer((32,), 'int32', name='out')
    region = t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.region'), state[0], 2, 1)
    fill = t.call_intrin('int32', tvm.ir.Op.get('tl.tileop.fill'), region, t.const(0, 'float32'))
    body = t.SeqStmt([t.BufferStore(state, t.Cast('float32', tx), [0]),
        t.Evaluate(t.call_intrin('int32', 'tirx.if_then_else', data[0] > 0, fill, 0)),
        t.IfThenElse(state[0] < 16, t.BufferStore(out, 1, [tx]), None)])
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    prim = t.PrimFunc([data.data, out.data], t.AttrStmt(iv, 'thread_extent', 32, body),
                     buffer_map={data.data: data, out.data: out})
    source = analyze_s3(prim)
    from tilesight_for_tilelang.frontend.query import Query
    from tilesight_for_tilelang.frontend.attribution import AttributionQuery
    branch = source.nodes['node:root/body/item:2']
    attr = AttributionQuery(Query(source)).get(branch.expr_refs['predicate'],
        source.contexts[branch.entry_context_ref])
    assert any(source.symbols[s]['name'] == 'tx' for s in attr['value_axis_ids'])
    m = select_scenarios(source)
    # S0 exposes the fill's numerical guard as an ordinary structural branch.
    # Selecting it is an explicit model decision, never a source-level proof.
    selected = m.selections['node:root/body/item:1/value/s0/branch']
    assert selected['certainty'] == 'modeled' and selected['edge'] == 'then'
    assert not source.selections


def test_equal_layout_of_different_allocations_is_not_write_coverage():
    tvm, t = api()
    tx, pointer = t.Var('tx', 'int32'), t.Var('pointer', 'handle')
    state = t.decl_buffer((1,), 'float32', scope='local', name='state')
    dst = t.decl_buffer((1,), 'float32', scope='local', name='dst')
    src = t.decl_buffer((1,), 'float32', name='src')
    out = t.decl_buffer((32,), 'int32', name='out')
    body = t.SeqStmt([t.BufferStore(state, t.Cast('float32', tx), [0]),
        t.Bind(pointer, t.call_intrin('handle', 'tirx.address_of', dst[0])),
        t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.copy'),
            t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.region'), src[0], 1, 1), pointer)),
        t.IfThenElse(state[0] < 16, t.BufferStore(out, 1, [tx]), None)])
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = run(t.AttrStmt(iv, 'thread_extent', 32, body), (src, out))
    assert any(s['policy'] == 'ignore_unresolved_condition' for s in m.selections.values())


def test_grid_sync_has_protocol_identity_without_unknown_write():
    tvm, t = api()
    state = t.decl_buffer((1,), 'int32', scope='local', name='state')
    out = t.decl_buffer((1,), 'int32', name='out')
    m = run(t.SeqStmt([t.BufferStore(state, 1, [0]),
        t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.sync_grid'))),
        t.BufferStore(out, state[0], [0])]), (out,))
    sync = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.sync_grid')
    assert sync.semantics['kind'] == 'synchronization' and sync.semantics['protocol']
    assert int(value(stores(m)[-1]).value) == 1


def test_mutually_exclusive_cta_paths_share_zero_without_prequery(monkeypatch):
    from tilesight_for_tilelang.frontend.scenarios import ScenarioBuilder
    tvm, t = api()
    bx = t.Var('bx', 'int32')
    data = t.decl_buffer((2,), 'int32', name='data')
    out = t.decl_buffer((2,), 'int32', name='out')
    body = t.SeqStmt([
        t.IfThenElse(bx == 0, t.IfThenElse(data[bx] > 0,
            t.BufferStore(out, 7, [bx]), t.BufferStore(out, 8, [bx])), None),
        t.IfThenElse(bx == 1, t.BufferStore(out, 9, [bx]), None)])
    iv = t.IterVar(tvm.ir.Range(0, 2), bx, t.IterVar.ThreadIndex, 'blockIdx.x')
    source = analyze_s3(t.PrimFunc([data.data, out.data],
        t.AttrStmt(iv, 'thread_extent', 2, body), buffer_map={data.data: data, out.data: out}))
    builder = ScenarioBuilder(source)
    # The pre-binding query must not inspect predicates or values to pick a CTA.
    monkeypatch.setattr(builder.q, 'resolve', lambda *a, **kw: pytest.fail('CTA prequery'))
    m = builder.run()
    assert list(m.coordinate_bindings.values()) == [0]
    assert [int(value(o).value) for o in stores(m)] == [7]
    assert any(s['policy'] == 'modeled_first' for s in m.selections.values())
    assert not source.coordinate_bindings and not source.selections
    assert m.scenarios['scenario:0']['approximations'] == [
        'representative_cta_zero', 'cta_work_variation_not_covered']
    assert not validate(m)


def test_branchless_cta_address_is_bound_and_assumption_reaches_program_table():
    from tilesight_for_tilelang.frontend import analyze_s6
    tvm, t = api()
    bx = t.Var('bx', 'int32')
    out = t.decl_buffer((4,), 'int32', name='out')
    iv = t.IterVar(tvm.ir.Range(0, 4), bx, t.IterVar.ThreadIndex, 'blockIdx.x')
    m = analyze_s6(t.PrimFunc([out.data], t.AttrStmt(iv, 'thread_extent', 4,
        t.BufferStore(out, 3, [bx])), buffer_map={out.data: out}))
    assert list(m.coordinate_bindings.values()) == [0]
    address = next(p.address for p in stores(m)[0].operands if p.role == 'address')
    assert int(address.value['offsets'][0]) == 0
    from tilesight_for_tilelang.frontend.assembly import build_draft
    table = build_draft(m)
    assert ('scenario:0', 'representative_cta_zero') in table.assumptions
    assert ('scenario:0', 'cta_work_variation_not_covered') in table.assumptions
    assert not validate(m)
