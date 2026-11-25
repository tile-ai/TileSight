"""Shared source selection obligations for value and provenance consumers."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api, analyze, stores, value
from tilesight_for_tilelang.frontend.query import Query
from tilesight_for_tilelang.frontend.attribution import AttributionQuery

pytestmark = needs_tilelang


@pytest.mark.parametrize('tasks', [1, 2, 8])
def test_nested_counter_uses_outer_exit_summary_without_loop_replay(tasks):
    _, t = api()
    w, k = t.Var('w', 'int32'), t.Var('k', 'int32')
    counter = t.decl_buffer((1,), 'int32', name='counter', scope='local')
    out = t.decl_buffer((tasks, 9), 'int32')
    m = analyze(t.SeqStmt([t.BufferStore(counter, 0, [0]),
        t.For(w, 0, tasks, t.ForKind.SERIAL,
            t.For(k, 0, 9, t.ForKind.SERIAL, t.SeqStmt([
                t.BufferStore(out, counter[0], [w, k]),
                t.BufferStore(counter, counter[0] + 1, [0])])))]), (out,))
    op = stores(m)[1]
    f = value(op)
    assert f.state == 'known', f
    q = Query(m)
    ctx = m.contexts[op.execution_context_ref]
    for task in range(tasks):
        for iteration in range(9):
            bindings = tuple((a['axis_id'], v) for a, v in zip(ctx.axes, (task, iteration)))
            assert int(q.simplify(f.value, q.session.bound_context(ctx, bindings))) == task * 9 + iteration
    assert len(stores(m)) == 3


@pytest.mark.parametrize('runtime', [False, True])
@pytest.mark.parametrize('skip_first_else', [False, True])
def test_nested_counter_sums_coordinate_guards_but_not_runtime_state(runtime, skip_first_else):
    _, t = api()
    w, k = t.Var('w', 'int32'), t.Var('k', 'int32')
    counter = t.decl_buffer((1,), 'int32', scope='local')
    out = t.decl_buffer((2, 9), 'int32')
    flags = t.decl_buffer((9,), 'int32')
    m = analyze(t.SeqStmt([t.BufferStore(counter, 0, [0]),
        t.For(w, 0, 2, t.ForKind.SERIAL,
            t.For(k, 0, 9, t.ForKind.SERIAL, t.SeqStmt([
                t.BufferStore(out, counter[0], [w, k]),
                (t.IfThenElse(flags[k] == 0 if runtime else k == 0, t.Evaluate(0),
                    t.BufferStore(counter, counter[0] + 1, [0])) if skip_first_else else
                 t.IfThenElse(flags[k] > 0 if runtime else k > 0,
                    t.BufferStore(counter, counter[0] + 1, [0]), None))])))]), (out, flags))
    f = value(stores(m)[1])
    if runtime:
        assert f.state == 'unresolved'
    else:
        assert f.state == 'known', f
        q = Query(m)
        ctx = m.contexts[stores(m)[1].execution_context_ref]
        for task in range(2):
            for iteration in range(9):
                bindings = tuple((a['axis_id'], v) for a, v in zip(ctx.axes, (task, iteration)))
                assert int(q.simplify(f.value, q.session.bound_context(ctx, bindings))) == task * 8 + max(iteration - 1, 0)


def test_persistent_counter_inherits_role_and_valid_task_context():
    from tilesight_for_tilelang.frontend.scenarios import select_scenarios
    from test_frontend_call_effects import intrin
    tvm, t = api()
    tx, w, k = [t.Var(n, 'int32') for n in ('tx', 'w', 'k')]
    iv = t.IterVar(tvm.ir.Range(0, 256), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    counter = t.decl_buffer((1,), 'int32', scope='local')
    out = t.decl_buffer((8, 9), 'int32')
    body = t.SeqStmt([t.BufferStore(counter, 0, [0]),
        t.IfThenElse(tx < 128, t.For(w, 0, 8, t.ForKind.SERIAL, t.SeqStmt([
            t.IfThenElse(w * 132 >= 1024, t.Evaluate(intrin(t, 'handle', 'tl.loop_break')), None),
            t.IfThenElse(w * 33 < 256, t.For(k, 0, 9, t.ForKind.SERIAL, t.SeqStmt([
                t.BufferStore(out, counter[0], [w, k]),
                t.IfThenElse(k > 0, t.BufferStore(counter, counter[0] + 1, [0]), None)])), None),
            t.IfThenElse(w * 33 < 256, t.BufferStore(counter, counter[0] + 1, [0]), None)])), None)])
    source = analyze(t.AttrStmt(iv, 'thread_extent', 256, body), (out,))
    for node in source.nodes.values():
        node.ws_scope = True
    m = select_scenarios(source)
    op = next(o for o in stores(m) if o.active and any(
        p.operand_id.endswith('/value') and m.expressions[p.expr_ref].opcode == 'BufferLoad'
        for p in o.operands))
    f = value(op)
    assert f.state == 'known', f
    q = Query(m)
    ctx = m.contexts[op.execution_context_ref]
    temporal = [a for a in ctx.axes if a['kind'] == 'temporal_loop']
    for task in range(8):
        for step in range(9):
            bindings = tuple((a['axis_id'], v) for a, v in zip(temporal, (task, step)))
            assert int(q.simplify(f.value, q.session.bound_context(ctx, bindings))) == task * 9 + max(step - 1, 0)


@pytest.mark.parametrize('lower',[0,3])
def test_previous_overwrite_needs_no_entry_value_after_first_round(lower):
    _,t=api();k=t.Var('k','int32')
    ps=t.decl_buffer((1,),'int32',name='ps',scope='local')
    out=t.decl_buffer((128,),'int32')
    m=analyze(t.For(k,lower,128,t.ForKind.SERIAL,t.SeqStmt([
        t.IfThenElse(k>lower,t.BufferStore(out,ps[0],[k-lower]),None),
        t.BufferStore(ps,k%4,[0])])),(out,))
    op=stores(m)[0]
    f=value(op);assert f.state=='known'
    q=Query(m);ctx=m.contexts[op.execution_context_ref]
    assert int(q.simplify(f.value-(k-1)%4,ctx))==0
    assert any(m.definitions[r].kind=='loop_header' for r in f.origins if r in m.definitions)


@pytest.mark.parametrize('variant',['first_round','conditional_write','different_element','recursive'])
def test_previous_overwrite_does_not_invent_missing_definition(variant):
    _,t=api();k=t.Var('k','int32')
    ps=t.decl_buffer((2,),'int32',name='ps',scope='local')
    out=t.decl_buffer((128,),'int32')
    write=t.BufferStore(ps,ps[0]+1 if variant=='recursive' else k%4,[1 if variant=='different_element' else 0])
    if variant=='conditional_write':write=t.IfThenElse(k%2==0,write,None)
    read=t.BufferStore(out,ps[0],[k])
    if variant!='first_round':read=t.IfThenElse(k>0,read,None)
    m=analyze(t.For(k,0,128,t.ForKind.SERIAL,t.SeqStmt([read,write])),(out,))
    assert value(stores(m)[0]).state=='unresolved'


@pytest.mark.parametrize('scope', ['local', 'shared'])
def test_disjoint_latest_store_preserves_element_and_source(scope):
    _, t = api()
    a = t.decl_buffer((2,), 'int32', name='a', scope=scope)
    out = t.decl_buffer((1,), 'int32', name='out')
    m = analyze(t.SeqStmt([t.BufferStore(a, 7, [0]), t.BufferStore(a, 9, [1]),
                          t.BufferStore(out, a[0], [0])]), (out,))
    op = stores(m)[-1]
    f = value(op)
    assert f.state == 'known' and int(f.value) == 7
    operand = next(p for p in op.operands if p.operand_id.endswith('/value'))
    q = Query(m)
    ctx = m.contexts[op.execution_context_ref]
    read = m.expressions[operand.expr_ref]
    root = q.sources.node(ctx.memory_env[read.storage_ref], read.expr_id, ctx)
    assert root.coverage == 'disjoint' and root.edges[0].kind == 'prior'
    assert root.edges[0].ref in f.origins
    assert AttributionQuery(q).get(read.expr_id, ctx)['complete']


def test_unknown_pointer_is_not_treated_as_disjoint_allocation():
    _, t = api()
    a = t.decl_buffer((1,), 'int32', scope='local')
    ptr = t.Var('unresolved_pointer', 'handle')
    out = t.decl_buffer((1,), 'int32')
    m = analyze(t.SeqStmt([t.BufferStore(a, 7, [0]), t.Evaluate(t.call_extern('int32', 'opaque', ptr)),
                          t.BufferStore(out, a[0], [0])]), (out,))
    assert value(stores(m)[-1]).state == 'unresolved'


@pytest.mark.parametrize('count,lower,expected', [(0, 3, 2), (3, 4, 16)])
def test_loop_exit_uses_last_coordinate_without_cloning(count, lower, expected):
    _, t = api()
    a = t.decl_buffer((1,), 'int32', scope='local')
    out = t.decl_buffer((1,), 'int32')
    k = t.Var('k', 'int32')
    m = analyze(t.SeqStmt([t.BufferStore(a, 2, [0]),
        t.For(k, lower, count, t.ForKind.SERIAL, t.BufferStore(a, k + 10, [0])),
        t.BufferStore(out, a[0], [0])]), (out,))
    f = value(stores(m)[-1])
    assert f.state == 'known' and int(f.value) == expected
    assert sum(n.kind == 'loop' for n in m.nodes.values()) == 1


def test_conditional_loop_update_does_not_become_last_unconditional_write():
    _, t = api()
    a = t.decl_buffer((1,), 'int32', scope='local')
    data = t.decl_buffer((4,), 'int32')
    out = t.decl_buffer((1,), 'int32')
    k = t.Var('k', 'int32')
    m = analyze(t.SeqStmt([t.BufferStore(a, 2, [0]),
        t.For(k, 0, 4, t.ForKind.SERIAL, t.IfThenElse(data[k] > 0, t.BufferStore(a, k + 10, [0]), None)),
        t.BufferStore(out, a[0], [0])]), (data, out))
    assert value(stores(m)[-1]).state == 'unresolved'


def test_bool_alias_factors_keep_original_evaluation_version():
    _, t = api()
    i = t.Var('i', 'int32')
    b = t.Var('take', 'bool')
    data = t.decl_buffer((4,), 'int32')
    out = t.decl_buffer((4,), 'int32')
    body = t.For(i, 0, 4, t.ForKind.SERIAL,
        t.SeqStmt([t.Bind(b, t.And(i < 3, data[i] > 0)),
                   t.IfThenElse(b, t.BufferStore(out, 1, [i]), None)]))
    m = analyze(body, (data, out))
    branch = next(n for n in m.nodes.values() if n.kind == 'branch')
    q = Query(m)
    ctx = m.contexts[branch.entry_context_ref]
    terms = q.condition_terms(branch.expr_refs['predicate'], ctx)
    assert [m.expressions[r].opcode for r, _ in terms] == ['LT', 'GT']
    assert all(p for _, p in terms)
    assert len(q.condition_terms(branch.expr_refs['predicate'], ctx, False)) == 1


def test_shared_competing_same_value_writers_are_not_a_constant_proof():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    a = t.decl_buffer((1,), 'int32', scope='shared')
    out = t.decl_buffer((32,), 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    body = t.AttrStmt(iv, 'thread_extent', 32,
        t.SeqStmt([t.BufferStore(a, 7, [0]), t.BufferStore(out, a[0], [tx])]))
    m = analyze(body, (out,))
    assert value(stores(m)[-1]).state == 'unresolved'


def test_session_invalidates_pending_backedge_and_purposes_preserve_exact_values():
    _, t = api()
    a = t.decl_buffer((1,), 'int32', scope='local')
    out = t.decl_buffer((1,), 'int32')
    m = analyze(t.SeqStmt([t.BufferStore(a, 7, [0]), t.BufferStore(out, a[0], [0])]), (out,))
    op = stores(m)[-1]
    ref = next(p.expr_ref for p in op.operands if p.operand_id.endswith('/value'))
    ctx = m.contexts[op.execution_context_ref]
    q = Query(m)
    first = q.resolve(ref, ctx, 'structure')
    work = q.resolve(ref, ctx, 'work')
    assert work == first
    assert work is not first  # Purpose-specific evidence must not share entries.
    q.invalidate(sealed=True)
    assert not q.cache and not q.session.nodes and q.session.sealed
    assert int(q.resolve(ref, ctx).value) == 7


@pytest.mark.parametrize('competing', [False, True])
def test_singleton_thread_shared_writer_checks_previous_competing_actor(competing):
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    a = t.decl_buffer((1,), 'int32', scope='shared')
    out = t.decl_buffer((32,), 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    prefix = [t.IfThenElse(tx == 1, t.BufferStore(a, 9, [0]), None)] if competing else [t.Evaluate(0)]
    body = t.AttrStmt(iv, 'thread_extent', 32, t.SeqStmt(prefix + [
        t.IfThenElse(tx == 0, t.SeqStmt([t.BufferStore(a, 7, [0]),
            t.BufferStore(out, a[0], [tx])]), None)]))
    m = analyze(body, (out,))
    f = value(stores(m)[-1])
    if competing:
        assert f.state == 'unresolved'
    else:
        assert f.state == 'known' and int(f.value) == 7


@pytest.mark.parametrize('index', [0, 1])
def test_publication_invalidation_is_element_scoped(index):
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    a = t.decl_buffer((2,), 'int32', scope='shared')
    out = t.decl_buffer((32,), 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    sync = t.Evaluate(t.call_intrin('int32', 'tirx.tvm_storage_sync', 'shared'))
    body = t.AttrStmt(iv, 'thread_extent', 32, t.SeqStmt([
        t.IfThenElse(tx == 0, t.BufferStore(a, 7, [0]), None), sync,
        t.BufferStore(a, 9, [index]), t.BufferStore(out, a[0], [tx])]))
    m = analyze(body, (out,))
    f = value(stores(m)[-1])
    if index == 0:
        assert f.state == 'unresolved'
    else:
        assert f.state == 'known' and int(f.value) == 7


@pytest.mark.parametrize('other_value', [7, 9])
def test_reader_path_does_not_exclude_sibling_shared_writer(other_value):
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    a = t.decl_buffer((1,), 'int32', scope='shared')
    out = t.decl_buffer((32,), 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    body = t.AttrStmt(iv, 'thread_extent', 32, t.SeqStmt([
        t.IfThenElse(tx == 0, t.BufferStore(a, 7, [0]), t.BufferStore(a, other_value, [0])),
        t.IfThenElse(tx == 0, t.BufferStore(out, a[0], [tx]), None)]))
    m = analyze(body, (out,))
    assert value(stores(m)[-1]).state == 'unresolved'


@pytest.mark.parametrize('reader, competing_index, known', [
    (0, None, True), (1, None, False), (0, 0, False), (0, 1, True),
])
def test_separate_shared_branches_use_element_writer_and_reader_domains(reader, competing_index, known):
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    a = t.decl_buffer((2,), 'int32', scope='shared')
    out = t.decl_buffer((32,), 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    rows = [t.IfThenElse(tx == 0, t.BufferStore(a, 7, [0]), None)]
    if competing_index is not None:
        rows.append(t.IfThenElse(tx == 1, t.BufferStore(a, 9, [competing_index]), None))
    rows.append(t.IfThenElse(tx == reader, t.BufferStore(out, a[0], [tx]), None))
    m = analyze(t.AttrStmt(iv, 'thread_extent', 32, t.SeqStmt(rows)), (out,))
    f = value(stores(m)[-1])
    if known:
        assert f.state == 'known' and int(f.value) == 7
    else:
        assert f.state == 'unresolved'


@pytest.mark.parametrize('scope', ['local', 'shared'])
def test_affine_recurrence_uses_visibility_evidence_not_storage_admission(scope):
    _, t = api()
    k = t.Var('k', 'int32')
    a = t.decl_buffer((1,), 'int32', scope=scope)
    out = t.decl_buffer((1,), 'int32')
    m = analyze(t.SeqStmt([t.BufferStore(a, 5, [0]),
        t.For(k, 3, 4, t.ForKind.SERIAL, t.BufferStore(a, a[0] + 2, [0])),
        t.BufferStore(out, a[0], [0])]), (out,))
    assert value(stores(m)[-1]).state == 'known'
    assert int(value(stores(m)[-1]).value) == 13


def test_assumption_context_preserves_capture_time_memory_version():
    _, t = api()
    a = t.decl_buffer((1,), 'int32', scope='local')
    out = t.decl_buffer((1,), 'int32')
    saved = t.Var('saved', 'int32')
    m = analyze(t.SeqStmt([t.BufferStore(a, 7, [0]), t.Bind(saved, a[0]),
        t.BufferStore(a, 99, [0]), t.IfThenElse(a[0] > 10, t.BufferStore(out, saved, [0]), None)]), (out,))
    assert int(value(stores(m)[-1]).value) == 7


def test_later_stable_input_fact_can_select_an_earlier_definition():
    _, t = api()
    from tilesight_for_tilelang.frontend import analyze_s3
    flag = t.Var('flag', 'int32')
    a = t.decl_buffer((1,), 'int32', scope='local')
    out = t.decl_buffer((1,), 'int32')
    saved = t.Var('saved', 'int32')
    body = t.SeqStmt([t.IfThenElse(flag > 0, t.BufferStore(a, 7, [0]), t.BufferStore(a, 9, [0])),
        t.Bind(saved, a[0]), t.IfThenElse(flag > 0, t.BufferStore(out, saved, [0]), None)])
    m = analyze_s3(t.PrimFunc([flag, out.data], body, buffer_map={out.data: out}))
    assert value(stores(m)[-1]).state == 'known'
    assert int(value(stores(m)[-1]).value) == 7


def test_join_dag_is_not_replayed_as_exponentially_many_paths():
    _, t = api()
    a = t.decl_buffer((2,), 'int32', scope='local')
    flags = t.decl_buffer((12,), 'int32')
    out = t.decl_buffer((1,), 'int32')
    body = [t.BufferStore(a, 7, [0])]
    body += [t.IfThenElse(flags[i] > 0, t.BufferStore(a, i, [1]),
                         t.BufferStore(a, i + 1, [1])) for i in range(12)]
    body.append(t.BufferStore(out, a[0], [0]))
    m = analyze(t.SeqStmt(body), (flags, out))
    q = Query(m)
    lookup, visits = q.sources.node, []
    def counted(*args, **kwargs):
        visits.append(args[0])
        return lookup(*args, **kwargs)
    q.sources.node = counted
    op = stores(m)[-1]
    operand = next(p for p in op.operands if p.operand_id.endswith('/value'))
    f = q.resolve(operand.expr_ref, m.contexts[op.execution_context_ref])
    assert f.state == 'known' and int(f.value) == 7
    # There are 2**12 paths but fewer than 40 source definitions. This guards
    # query cost, independently of the wall-clock speed of the test machine.
    assert len(visits) < 100


@pytest.mark.parametrize('read_index', [0, 1])
def test_explicit_stride_keeps_exact_match_but_not_false_disjointness(read_index):
    _, t = api()
    a = t.decl_buffer((2,), 'int32', scope='local', strides=[0])
    out = t.decl_buffer((1,), 'int32')
    m = analyze(t.SeqStmt([t.BufferStore(a, 7, [0]), t.BufferStore(a, 9, [1]),
                          t.BufferStore(out, a[read_index], [0])]), (out,))
    f = value(stores(m)[-1])
    if read_index == 1:
        assert f.state == 'known' and int(f.value) == 9
    else:
        # No stride-inversion rule is being introduced in this migration.
        assert f.state == 'unresolved'


@needs_tilelang
def test_nested_variable_task_counts_preserve_symbolic_counter_prefix():
    _,t=api()
    w,s,k=(t.Var(n,'int32') for n in ('task','sub','step'))
    counter=t.decl_buffer((1,),'int32',scope='local',name='counter')
    out=t.decl_buffer((4,2,64),'int32',name='out')
    n=w+s*(63-2*w)+1
    body=t.SeqStmt([t.BufferStore(counter,0,[0]),
        t.For(w,0,4,t.ForKind.SERIAL,t.For(s,0,2,t.ForKind.SERIAL,
            t.For(k,0,n,t.ForKind.SERIAL,t.SeqStmt([
                t.BufferStore(out,counter[0],[w,s,k]),
                t.BufferStore(counter,counter[0]+1,[0])]))))])
    m=analyze(body,(out,))
    op=next(o for o in stores(m) if m.storages[next(x.address.value['storage_ref'] for x in o.operands if x.role=='address')]['name']==out.name)
    q=Query(m);ctx=m.contexts[op.execution_context_ref]
    ref=next(x.expr_ref for x in op.operands if x.operand_id.endswith('/value'))
    f=q.resolve(ref,ctx)
    assert f.state=='known',f
    from tilesight_for_tilelang.frontend.extraction import key
    axes={key(raw):sid for sid,raw in m.symbol_objects.items()}
    for task in range(4):
        for sub in range(2):
            count=task+sub*(63-2*task)+1
            for step in (0,count-1):
                point=q.session.bound_context(ctx, {axes[key(w)]:task,axes[key(s)]:sub,axes[key(k)]:step})
                assert int(q.simplify(f.value,point))==65*task+sub*(task+1)+step


@pytest.mark.parametrize('scope', ['local', 'shared'])
def test_disjoint_writer_needs_no_actor_visibility_proof(monkeypatch, scope):
    from tilesight_for_tilelang.frontend.queries import sources
    _, t = api()
    a = t.decl_buffer((2,), 'int32', name='a', scope=scope)
    out = t.decl_buffer((1,), 'int32', name='out')
    m = analyze(t.SeqStmt([t.BufferStore(a, 7, [0]), t.BufferStore(a, 9, [1]),
                          t.BufferStore(out, a[0], [0])]), (out,))
    q = Query(m)
    op = stores(m)[-1]
    ref = next(p.expr_ref for p in op.operands if p.operand_id.endswith('/value'))
    ctx = m.contexts[op.execution_context_ref]
    sid = m.expressions[ref].storage_ref
    did = ctx.memory_env[sid]
    before = m.definitions[did].context_ref
    visibility = sources.same_actor_visible
    def checked(q, storage, writer, *args):
        assert writer.context_id != before, 'disjoint write queried actor visibility'
        return visibility(q, storage, writer, *args)
    monkeypatch.setattr(sources, 'same_actor_visible', checked)
    node = q.sources.node(did, ref, ctx)
    assert node.coverage == 'disjoint'
    f = q.resolve(ref, ctx)
    assert f.state == 'known' and int(f.value) == 7
    provenance = AttributionQuery(q).get(ref, ctx)
    assert provenance['complete']


def test_competing_writer_proof_skips_disjoint_elements_before_thread_queries(monkeypatch):
    from tilesight_for_tilelang.frontend.queries import access
    _, t = api()
    a = t.decl_buffer((2,), 'int32', name='a', scope='shared')
    out = t.decl_buffer((1,), 'int32', name='out')
    m = analyze(t.SeqStmt([t.BufferStore(a, 7, [0]), t.BufferStore(a, 9, [1]),
                          t.BufferStore(out, a[0], [0])]), (out,))
    q = Query(m)
    op = stores(m)[-1]
    ref = next(p.expr_ref for p in op.operands if p.operand_id.endswith('/value'))
    ctx = m.contexts[op.execution_context_ref]
    sid = m.expressions[ref].storage_ref
    did = ctx.memory_env[sid]
    irrelevant = m.definitions[did].context_ref
    singleton = access.singleton_actor
    def checked(q, context):
        assert context.context_id != irrelevant, 'unrelated element needs no actor query'
        return singleton(q, context)
    monkeypatch.setattr(access, 'singleton_actor', checked)
    assert access.same_actor_visible(q, m.storages[sid], ctx, did, ref)
