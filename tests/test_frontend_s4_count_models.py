"""Selection/count assumptions do not become source values or memory proofs."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api, analyze
from tilesight_for_tilelang.frontend.scenarios import select_scenarios
from tilesight_for_tilelang.frontend.query import Query
from tilesight_for_tilelang.frontend.work import bind_work
from tilesight_for_tilelang.frontend.dependency import analyze_dependencies

pytestmark = needs_tilelang


def loop_axis(module, node):
    return next(a for c in module.contexts.values() for a in c.axes
                if a['axis_id'] == node.attributes['axis_id'])


def test_cap_is_a_model_domain_and_preserves_source_extent_and_axis():
    _, t = api()
    k = t.Var('k', 'int32')
    count = t.decl_buffer((1,), 'int32', name='count', scope='shared')
    out = t.decl_buffer((4096,), 'int32', name='out')
    source = analyze(t.For(k, 0, (t.min(count[0], 4096)+1023)//1024,
                          t.ForKind.SERIAL, t.BufferStore(out, k, [k])), (out,))
    node = next(n for n in source.nodes.values() if n.kind == 'loop')
    original_ref = node.expr_refs['extent']
    assert loop_axis(source, node)['extent'].state == 'unresolved'
    model = select_scenarios(source)
    axis = loop_axis(model, node)
    assert int(axis['extent'].value) == 4 and axis['extent'].certainty == 'modeled'
    assert axis['source_extent'].state == 'unresolved'
    assert node.expr_refs['extent'] == model.nodes[node.node_id].expr_refs['extent'] == original_ref
    assert 'extent_model' not in node.attributes
    assert model.nodes[node.node_id].attributes['extent_model']['exit_values'] == 'source_semantics_only'
    q = Query(model)
    assert q.resolve(original_ref, model.contexts[model.nodes[node.node_id].entry_context_ref], 'structure').state == 'unresolved'
    dep = analyze_dependencies(bind_work(model))
    assert not any(f['stage']=='S6' and f['code']=='loop_extent_unresolved' for f in dep.findings)
    assert any('k' in str(x) for r in dep.dependency_plan.regions.values()
               for e in r.events.values() for a in e.accesses for x in a.offsets)


@pytest.mark.parametrize('form', ['unbounded', 'overflow', 'known_symbolic', 'ws'])
def test_no_upper_bound_model_without_the_required_premises(form):
    _, t = api()
    k, j = t.Var('k', 'int32'), t.Var('j', 'int32')
    data = t.decl_buffer((1,), 'int32', name='data')
    out = t.decl_buffer((8,), 'int32', name='out')
    extent = data[0] if form == 'unbounded' else (t.min(data[0], 2147483647)+1023)//1024 if form == 'overflow' else j+1 if form == 'known_symbolic' else t.min(data[0],4)
    # Repeated writes to one element supply no independent access-capacity
    # bound. This test isolates the value-derived upper-bound premises.
    body = t.For(k, 0, extent, t.ForKind.SERIAL, t.BufferStore(out, 1, [0]))
    if form == 'known_symbolic':
        body = t.For(j,0,4,t.ForKind.SERIAL,body)
    source = analyze(body, (data,out))
    if form == 'ws':
        for n in source.nodes.values():
            n.ws_scope = 'test-ws'
    model = select_scenarios(source)
    assert not any(n.attributes.get('extent_model') for n in model.nodes.values())


def test_optional_atomic_counter_is_numerical_without_static_initialization_proof():
    tvm, t = api()
    tx, j, k, scan = [t.Var(n, 'int32') for n in ('tx','j','k','scan')]
    iv = t.IterVar(tvm.ir.Range(0,32),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    counter = t.decl_buffer((2,), 'int32', name='counter', scope='shared')
    data = t.decl_buffer((32,), 'int32', name='data')
    span = t.decl_buffer((1,), 'int32', name='span', scope='local')
    out = t.decl_buffer((8,), 'int32', name='out')
    ptr = t.call_intrin('handle',tvm.ir.Op.get('tl.access_ptr'),counter[0],1,3)
    atomic = t.Evaluate(t.call_intrin('int32',tvm.ir.Op.get('tl.atomic_add_elem_op'),ptr,1))
    sync = lambda: t.Evaluate(t.call_intrin('int32','tirx.tvm_storage_sync','shared'))
    body = t.SeqStmt([
        t.IfThenElse(tx==0,t.BufferStore(counter,0,[0]),None), sync(),
        t.For(j,0,3,t.ForKind.SERIAL,t.IfThenElse(data[tx]>j,atomic,None)),
        t.For(k,0,4,t.ForKind.SERIAL,t.SeqStmt([
            t.IfThenElse(tx==0,t.BufferStore(counter,0,[t.bitwise_xor(k%2,1)]),None),sync(),
            t.BufferStore(span,t.if_then_else(counter[k%2]>2048,8192,t.min(counter[k%2],2048)),[0]),
            t.For(scan,0,(span[0]+1023)//1024,t.ForKind.SERIAL,t.BufferStore(out,1,[scan]))]))])
    model = select_scenarios(analyze(t.AttrStmt(iv,'thread_extent',32,body),(data,out)))
    branch = next(n for n in model.nodes.values() if n.attributes.get('s0_expression_branch'))
    assert branch.selected_edge == 'then'
    assert model.selections[branch.node_id]['policy'] == 'modeled_first'
    loop = next(n for n in model.nodes.values() if n.kind=='loop' and model.symbols[n.attributes['axis_id']]['name']=='scan')
    assert int(loop_axis(model,loop)['extent'].value) == 8
    assert 'extent_model' not in loop.attributes


def test_missing_value_or_unknown_writer_is_not_a_no_write_alternative():
    _, t = api()
    state = t.decl_buffer((1,), 'int32', name='state', scope='local')
    out = t.decl_buffer((1,), 'int32', name='out')
    body = t.SeqStmt([t.Evaluate(t.call_extern('int32','unknown_writer',state.data)),
        t.IfThenElse(state[0]>0,t.BufferStore(out,1,[0]),t.BufferStore(out,2,[0]))])
    model = select_scenarios(analyze(body,(out,)))
    assert not any(s['policy']=='modeled_first' for s in model.selections.values())


@pytest.mark.parametrize('clobber', [False, True])
def test_cap_through_local_store_requires_a_proved_reaching_writer(clobber):
    _, t = api()
    k = t.Var('k', 'int32')
    data = t.decl_buffer((1,), 'int32', name='data')
    span = t.decl_buffer((1,), 'int32', name='span', scope='local')
    out = t.decl_buffer((4,), 'int32', name='out')
    statements = [t.BufferStore(span, t.min(data[0],4096), [0])]
    if clobber:
        statements.append(t.Evaluate(t.call_extern('int32','unknown_writer',span.data)))
    # Keep destination capacity independent of the cap being traced here.
    statements.append(t.For(k,0,(span[0]+1023)//1024,t.ForKind.SERIAL,t.BufferStore(out,1,[0])))
    source = analyze(t.SeqStmt(statements), (data,out))
    model = select_scenarios(source)
    loop = next(n for n in model.nodes.values() if n.kind=='loop')
    assert bool(loop.attributes.get('extent_model')) == (not clobber)
    if not clobber:
        assert loop.attributes['extent_model']['upper'] == 4
    assert Query(model).resolve(loop.expr_refs['extent'],model.contexts[loop.entry_context_ref],'structure').state == 'unresolved'
