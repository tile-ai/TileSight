"""Condition roles, candidate threads and ordinary model choices stay distinct."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api, stores
from test_frontend_s4 import run
from tilesight_for_tilelang.frontend import analyze_s3
from tilesight_for_tilelang.frontend.scenarios import select_scenarios
from tilesight_for_tilelang.frontend.work import bind_work
from test_frontend_s5 import profile
from tilesight_for_tilelang.frontend.work.integrate import number
from tilesight_for_tilelang.frontend.pipeline import validate

pytestmark = needs_tilelang


@pytest.mark.parametrize('form,expected', [('and',128),('negated_or',128),('or',256),('nested',128)])
@pytest.mark.parametrize('uniform',[False,True])
def test_ws_boolean_factoring_keeps_membership_activation_and_work_distinct(form,expected,uniform):
    tvm,t=api();tx=t.Var('tx','int32')
    data=t.decl_buffer((1,),'int32',name='data',scope='global' if uniform else 'local')
    out=t.decl_buffer((256,),'int32',name='out')
    value=data[0]>0
    predicate={'and':t.And(tx>=128,value), 'negated_or':t.Not(t.Or(tx<128,t.Not(value))),
               'or':t.Or(tx>=128,value), 'nested':value}[form]
    body=t.IfThenElse(predicate,t.BufferStore(out,1,[tx]),None)
    if form=='nested':body=t.IfThenElse(tx>=128,body,None)
    body=t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,body)
    buffers=(data,out) if uniform else (out,)
    source=analyze_s3(t.PrimFunc([b.data for b in buffers],thread_body(tvm,t,tx,body,256),
                               buffer_map={b.data:b for b in buffers}))
    for m in (source, select_scenarios(source)):
        domain=stores(m)[0].participants.value
        assert int(domain['candidate_domain']['count'].value)==expected
        if m.selections:
            assert m is not source and uniform and form != 'or'
            assert all(s['policy'] in ('modeled_first','modeled_conjuncts') for s in m.selections.values())
            assert int(domain['count'].value)==128
            assert number(profile(bind_work(m))['total'].value)==128*4
            assert not validate(m)
            continue
        if uniform and form!='or':
            assert int(domain['count'].value)==128
            assert domain['exact_membership_when_active']
            assert domain['activation'].state=='unresolved'
            assert len(domain['membership_guards'])==len(domain['activation_guards'])==1
        else:
            assert domain['count'].state=='unresolved'
        # An issuer bound does not make the conditional store execute.
        assert profile(bind_work(m))['total'].state=='unresolved'


def test_published_shuffle_value_does_not_turn_selector_into_thread_membership():
    tvm, t = api()
    tx, stage = t.Var('tx', 'int32'), t.Var('stage', 'int32')
    data = t.decl_buffer((32,), 'float32', name='data')
    shared = t.decl_buffer((32,), 'float32', name='shared', scope='shared')
    out = t.decl_buffer((32,), 'int32', name='out')
    sync = t.Evaluate(t.call_intrin('int32', 'tirx.tvm_storage_sync', 'shared'))
    shuffle = t.call_intrin('float32', 'tirx.tvm_warp_shuffle_down',
                           t.const(0xffffffff, 'uint32'), data[tx], stage, 31, 32)
    body = thread_body(tvm, t, tx, t.For(stage, 0, 4, t.ForKind.SERIAL,
        t.SeqStmt([t.BufferStore(shared, shuffle, [tx]), sync,
            t.IfThenElse(t.And(tx < 16, shared[tx] > 0), t.BufferStore(out, 1, [tx]), None)])), 32)
    m = run(body, (data, out))
    assert len(m.selections) == 1
    from tilesight_for_tilelang.frontend.attribution import AttributionQuery
    from tilesight_for_tilelang.frontend.query import Query
    q = AttributionQuery(Query(m))
    load = next(o for o in m.operations.values() if o.semantics['opcode'] == 'buffer_load'
                and m.expressions[m.source_operations[o.source_id]['expr_ref']].raw.buffer.name == 'shared')
    ref = m.source_operations[load.source_id]['expr_ref']
    ctx = m.contexts[load.execution_context_ref]
    stage_id = next(a['axis_id'] for a in ctx.axes if a['kind'] == 'temporal_loop')
    assert stage_id in q.get(ref, ctx)['value_axis_ids']
    assert stage_id not in q.payload(ref, ctx)['value_axis_ids']
    work = bind_work(m)
    assert number(profile(work, stores(work)[-1])['total'].value) == 4 * 16 * 4


def thread_body(tvm, t, tx, body, extent=512):
    iv = t.IterVar(tvm.ir.Range(0, extent), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    return t.AttrStmt(iv, 'thread_extent', extent, body)


@pytest.mark.parametrize('physical', [True, False])
def test_lexicographic_data_selection_preserves_outer_domain(physical):
    tvm, t = api()
    x = t.Var('tx' if physical else 'i', 'int32')
    score = t.decl_buffer((512,), 'float32', name='score')
    best = t.decl_buffer((1,), 'float32', name='best')
    best_idx = t.decl_buffer((1,), 'int32', name='best_idx')
    out = t.decl_buffer((512,), 'int32', name='out')
    condition = t.Or(score[x] > best[0], t.And(score[x] == best[0], x < best_idx[0]))
    inner = t.IfThenElse(condition, t.BufferStore(out, x, [x]), None)
    body = t.IfThenElse(x < 256, inner, None)
    body = thread_body(tvm, t, x, body) if physical else t.For(x, 0, 512, t.ForKind.PARALLEL, body)
    buffers = (score, best, best_idx, out)
    source = analyze_s3(t.PrimFunc([b.data for b in buffers], body,
                                  buffer_map={b.data:b for b in buffers}))
    if physical:
        members = stores(source)[0].participants.value
        assert members['count'].state == 'unresolved'
        assert int(members['candidate_domain']['count'].value) == 256
        assert members['candidate_domain']['residual_guard_refs']
    model = select_scenarios(source)
    assert all(p.attribution['context_ref'] == op.execution_context_ref
               and p.attribution['context_revision'] == model.model_revision
               for op in model.operations.values() if op.active for p in op.operands)
    assert len(model.selections) == 1
    assert next(iter(model.selections.values()))['policy'] == 'modeled_first'
    if physical:
        assert int(stores(model)[0].participants.value['count'].value) == 256
    m = bind_work(model)
    assert number(profile(m)['total'].value) == 256 * 4


def test_dynamic_thread_bound_does_not_become_a_numerical_choice():
    tvm, t = api()
    tx, alias = t.Var('tx', 'int32'), t.Var('alias', 'int32')
    end = t.decl_buffer((1,), 'int32', name='end')
    out = t.decl_buffer((512,), 'int32', name='out')
    body = thread_body(tvm, t, tx, t.SeqStmt([t.Bind(alias, tx),
        t.IfThenElse(tx < 256, t.IfThenElse(alias < end[0], t.BufferStore(out, 1, [tx]), None), None)]))
    m = run(body, (end, out))
    assert any(s['policy'] == 'ignore_unresolved_condition' for s in m.selections.values())
    members = stores(m)[0].participants.value
    assert int(members['count'].value) == 256
    assert int(members['candidate_domain']['count'].value) == 256
    assert number(profile(bind_work(m))['total'].value) == 256 * 4
    bound = run(body, (end, out), {'end': [17]})
    assert int(stores(bound)[0].participants.value['count'].value) == 17
    assert number(profile(bind_work(bound))['total'].value) == 17 * 4


@pytest.mark.parametrize('bounded', [False, True])
def test_unresolved_thread_filter_is_modeled_on_first_visit(bounded):
    from tilesight_for_tilelang.frontend.scenarios import ScenarioBuilder
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    limit = t.decl_buffer((1,), 'int32', name='limit')
    out = t.decl_buffer((256,), 'int32', name='out')
    predicate = tx < limit[0]
    if bounded:
        predicate = t.And(tx < 128, predicate)
    body = thread_body(tvm, t, tx, t.IfThenElse(predicate,
        t.BufferStore(out, 1, [tx]), t.BufferStore(out, 2, [tx])), 256)
    source = analyze_s3(t.PrimFunc([limit.data, out.data], body,
                                 buffer_map={limit.data: limit, out.data: out}))
    builder = ScenarioBuilder(source)
    builder.rebind()
    node = next(n for n in builder.m.nodes.values() if n.kind == 'branch')
    assert builder.choose(node)  # No global fixed-point/fallback sweep required.
    record = builder.m.selections[node.node_id]
    assert record['policy'] == 'ignore_unresolved_condition'
    assert record['certainty'] == 'modeled'
    assert len(record['terms']) == 1
    assert record['warning'] == 'candidate_work_may_overestimate_selected_path'
    assert node.selected_edge == (None if bounded else 'then')
    model = select_scenarios(source)
    selected = next(o for o in stores(model) if str(
        next(p.resolved_value.value for p in o.operands if p.operand_id.endswith('/value'))) == '1')
    assert int(selected.participants.value['count'].value) == (128 if bounded else 256)
    assert not validate(model)


def test_supplied_range_table_binds_its_symbolic_shape_before_query():
    tvm, t = api()
    tx, n = t.Var('tx', 'int32'), t.Var('n', 'int32')
    starts = t.decl_buffer((n,), 'int32', name='starts')
    ends = t.decl_buffer((n,), 'int32', name='ends')
    out = t.decl_buffer((512,), 'int32', name='out')
    body = thread_body(tvm, t, tx, t.IfThenElse(t.And(starts[0] <= tx, tx < ends[0]),
        t.BufferStore(out, 1, [tx]), None))
    m = run(body, (starts,ends,out), {'n':1, 'starts':[3], 'ends':[17]})
    assert not m.selections
    assert int(stores(m)[0].participants.value['count'].value) == 14
    assert number(profile(bind_work(m))['total'].value) == 56


def test_unrelated_equality_is_not_a_lexicographic_tie_break():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    data = t.decl_buffer((4,), 'float32', name='data')
    limit = t.decl_buffer((1,), 'int32', name='limit')
    out = t.decl_buffer((512,), 'int32', name='out')
    predicate = t.Or(data[0] > data[1], t.And(data[2] == data[3], tx < limit[0]))
    m = run(thread_body(tvm, t, tx, t.IfThenElse(predicate, t.BufferStore(out, 1, [tx]), None)),
            (data, limit, out))
    assert any(s['policy'] == 'ignore_unresolved_condition' for s in m.selections.values())


@pytest.mark.parametrize('nested', [False, True])
def test_mixed_range_and_data_condition_is_not_selected_wholesale(nested):
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    data = t.decl_buffer((512,), 'float32', name='data')
    out = t.decl_buffer((512,), 'int32', name='out')
    store = t.BufferStore(out, 1, [tx])
    inner = t.IfThenElse(tx < 16, t.IfThenElse(data[tx] > 0, store, None), None) if nested else t.IfThenElse(
        t.And(tx < 16, data[tx] > 0), store, None)
    body = thread_body(tvm, t, tx, inner)
    source = analyze_s3(t.PrimFunc([data.data,out.data], body, buffer_map={data.data:data,out.data:out}))
    assert int(stores(source)[0].participants.value['candidate_domain']['count'].value) == 16
    m = select_scenarios(source)
    assert not validate(m)
    assert len(m.selections) == 1
    assert int(stores(m)[0].participants.value['count'].value) == 16
    assert number(profile(bind_work(m))['total'].value) == 64


def test_disjunction_is_not_intersected_into_a_thread_range():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    data = t.decl_buffer((512,), 'float32', name='data')
    out = t.decl_buffer((512,), 'int32', name='out')
    m = run(thread_body(tvm, t, tx, t.IfThenElse(t.Or(tx < 16, data[tx] > 0),
        t.BufferStore(out, 1, [tx]), None)), (data, out))
    assert any(s['policy'] == 'ignore_unresolved_condition' for s in m.selections.values())
    assert int(stores(m)[0].participants.value['candidate_domain']['count'].value) == 512


@pytest.mark.parametrize('active', [True, False])
def test_cta_loop_thread_and_data_conjuncts_use_separate_policies(active):
    tvm, t = api()
    bx, tx, k = (t.Var(n, 'int32') for n in ('bx', 'tx', 'k'))
    data = t.decl_buffer((512,), 'float32', name='data')
    out = t.decl_buffer((512,), 'int32', name='out')
    condition = t.And(bx == 0 if active else bx > 0, t.And(k < 2, t.And(tx < 16, data[tx] > 0)))
    body = thread_body(tvm, t, tx, t.For(k, 0, 8, t.ForKind.SERIAL,
        t.IfThenElse(condition, t.BufferStore(out, 1, [tx]), None)))
    iv = t.IterVar(tvm.ir.Range(0, 2), bx, t.IterVar.ThreadIndex, 'blockIdx.x')
    m = run(t.AttrStmt(iv, 'thread_extent', 2, body), (data,out))
    assert list(m.coordinate_bindings.values()) == [0]
    if not active:
        assert not stores(m) and not validate(m)
        return
    assert number(profile(bind_work(m))['total'].value) == 8 * 16 * 4
    choice = next(iter(m.selections.values()))
    assert not validate(m)
    assert len(choice['terms']) == 2
    assert {r['policy'] for r in choice['terms']} == {'representative_round', 'modeled_first'}


def test_negated_or_extracts_only_logically_required_factors():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    data = t.decl_buffer((512,), 'float32', name='data')
    out = t.decl_buffer((512,), 'int32', name='out')
    condition = t.Not(t.Or(tx >= 16, data[tx] > 0))
    m = run(thread_body(tvm, t, tx, t.IfThenElse(condition, t.BufferStore(out, 1, [tx]), None)), (data,out))
    assert number(profile(bind_work(m))['total'].value) == 64
    assert next(iter(m.selections.values()))['terms'][0]['value'] is False


def test_selected_false_temporal_factor_deactivates_the_arm():
    tvm, t = api()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    out = t.decl_buffer((512,), 'int32', name='out')
    m = run(thread_body(tvm, t, tx, t.For(k, 0, 8, t.ForKind.SERIAL,
        t.IfThenElse(t.And(k >= 2, tx < 16), t.BufferStore(out, 1, [tx]), None))), (out,))
    assert not stores(m)
    assert next(iter(m.selections.values()))['edge'] == 'else'


def test_s0_value_merge_uses_factored_model_condition():
    from test_frontend_s3 import value
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    data = t.decl_buffer((512,), 'float32', name='data')
    out = t.decl_buffer((512,), 'int32', name='out')
    m = run(thread_body(tvm, t, tx, t.BufferStore(out,
        t.if_then_else(t.And(tx < 16, data[tx] > 0), 3, 7), [tx])), (data,out))
    result = value(stores(m)[0])
    assert result.state == 'known'
    assert 'data' not in str(result.value)
    assert 'tx' in str(result.value)
    assert not validate(m)
    # Both source polarities need their recorded replacement, not a blanket
    # permission to erase the original guard from the else arm.
    from dataclasses import replace
    choice = next(iter(m.selections.values()))
    candidate = next(c for c in m.contexts.values()
                     if (choice['condition_ref'], False) in c.source_reachability)
    m.contexts[candidate.context_id] = replace(candidate, effective_model_guards=())
    assert any(code == 'model_guard_removed_without_selection' for _, code in validate(m))


def test_shuffle_selector_does_not_turn_data_ordering_into_a_periodic_branch():
    tvm, t = api()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    data = t.decl_buffer((512,), 'float32', name='data')
    out = t.decl_buffer((512,), 'int32', name='out')
    shuffled = t.call_intrin('float32', tvm.ir.Op.get('tl.shfl_xor_sync'),
                            t.const(0xffffffff, 'uint32'), data[tx], t.shift_right(16, k), 32)
    body = thread_body(tvm, t, tx, t.For(k, 0, 5, t.ForKind.SERIAL,
        t.IfThenElse(shuffled > data[tx], t.BufferStore(out, 1, [tx]), None)))
    m = run(body, (data,out))
    assert next(iter(m.selections.values()))['policy'] == 'modeled_first'
    assert not validate(m)


def test_scalar_external_load_nan_choice_has_read_cost_and_no_false_write():
    tvm, t = api()
    i, kw = t.Var('i', 'int32'), t.Var('kw', 'int32')
    src = t.decl_buffer((48,), 'float16', name='src')
    out = t.decl_buffer((16,), 'float16', name='out')
    flag = t.decl_buffer((1,), 'bool', name='flag', scope='local')
    load = t.call_extern('float16', 'tileops::load_evict_first', t.call_intrin('handle', 'tirx.address_of', src[i*3+kw]))
    body = t.For(i, 0, 16, t.ForKind.PARALLEL, t.SeqStmt([
        t.BufferStore(flag, t.const(False, 'bool'), [0]),
        t.For(kw, 0, 3, t.ForKind.SERIAL, t.BufferStore(flag, t.bitwise_or(flag[0], t.isnan(load)), [0])),
        t.BufferStore(out, t.if_then_else(flag[0], t.const(float('nan'), 'float16'), t.const(0, 'float16')), [i])]))
    m = run(body, (src, out))
    assert next(iter(m.selections.values()))['policy'] == 'modeled_first'
    load_op = next(o for o in m.operations.values() if o.semantics.get('external_symbol') == 'tileops::load_evict_first')
    assert load_op.semantics['effects'] == [(1, 'read')]
    w = bind_work(m)
    assert number(profile(w, w.operations[load_op.instance_id], 'read_bytes')['total'].value) == 16 * 3 * 2


def test_ws_data_selection_is_a_model_not_a_source_participation_proof():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    data = t.decl_buffer((512,), 'float32', name='data')
    out = t.decl_buffer((512,), 'int32', name='out')
    body = thread_body(tvm, t, tx, t.IfThenElse(data[tx] > 0, t.BufferStore(out, 1, [tx]), None))
    source = analyze_s3(t.PrimFunc([data.data,out.data], body, buffer_map={data.data:data,out.data:out}))
    for n in source.nodes.values():
        n.ws_scope = True
    m = select_scenarios(source)
    assert next(iter(m.selections.values()))['policy']=='modeled_first'
    assert not validate(m)
    domain = stores(m)[0].participants.value
    assert domain['candidate_domain']['exact_points']
    assert int(domain['count'].value)==512
    original=stores(source)[0].participants.value
    assert original['candidate_domain']['residual_guard_refs']
    assert original['count'].state=='unresolved'
    assert not original['exact_membership_when_active']
