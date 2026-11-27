"""Average tasks retain shared interval cuts and modeled recurrence geometry."""
import pytest
from conftest import needs_tilelang


@needs_tilelang
@pytest.mark.parametrize('tasks', [3, 4])
def test_adjacent_variable_intervals_share_one_average_cut(tasks):
    from math import ceil
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.dependency.facts import Facts, integer
    from tilesight_for_tilelang.frontend.dependency.ws.prepare import prepare
    from tilesight_for_tilelang.frontend.dependency.ws.averaging import project
    tvm,t=api()
    tx=t.Var('tx','int32'); task=t.Var('task','int32')
    a,b=t.Var('a','int32'),t.Var('b','int32')
    iv=t.IterVar(tvm.ir.Range(0,128),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    bar=t.decl_buffer((1,), 'uint64', name='bar', scope='shared.barrier')
    out=t.decl_buffer((128,), 'float32', name='out')
    def sync():
        return t.SeqStmt([
            t.BufferStore(out,t.const(1,'float32'),[tx]),
            t.Evaluate(intrin(t,'handle','tirx.ptx_arrive_barrier',bar[0])),
            t.Evaluate(intrin(t,'handle','tl.mbarrier_wait_parity',bar[0],0))])
    cut=3+task//2
    body=t.For(task,0,tasks,t.ForKind.SERIAL,t.SeqStmt([
        t.For(a,1,cut-1,t.ForKind.SERIAL,sync()),
        t.For(b,cut,1,t.ForKind.SERIAL,sync())]))
    scope=t.AttrStmt(tvm.runtime.convert([128]),'kWarpSpecializationScope',0,body)
    source=bind(t.AttrStmt(iv,'thread_extent',128,scope),(out,))
    f=Facts(source); p=prepare(f,next(n for n in source.nodes.values() if n.ws_scope))
    original={r:dict(v['axis']) for r,v in p.loops.items()}
    source_profiles = source.work_profiles
    profile_rows = dict(source_profiles)
    original_profiles = repr(source_profiles)
    q,modeled,spec=project(f,p)
    assert spec is not None, (p.task_analysis, [(x['mechanism'],x['action']) for x in p.protocol_inputs])
    assert spec['status']=='ready'
    means=spec['means']; assert len(means)==2
    expected=ceil(sum(3+k//2 for k in range(tasks))/tasks)
    assert means[0]['modeled_lower']==1
    assert means[0]['modeled_upper']==means[1]['modeled_lower']==expected
    assert means[1]['modeled_upper']==expected+1
    assert len(modeled.events)==len(p.events)  # No task/main-loop unrolling.
    for row in means:
        ref=row['loop_ref']; ctx=q.m.contexts[q.m.nodes[ref].entry_context_ref]
        for field in ('lower','extent'):
            result=q.q.values.resolve(q.m.nodes[ref].expr_refs[field],ctx,'structure')
            assert integer(result.value)==integer(spec['axes'][ref][field].value)
        assert tvm.ir.structural_equal(p.loops[ref]['axis']['lower'].value,original[ref]['lower'].value)
    # S6 owns its projected work view; S5 facts remain immutable. This fixture
    # has no changed work formulas, so individual profile rows can be reused.
    assert source.work_profiles is source_profiles
    assert repr(source_profiles) == original_profiles
    assert q.m.work_profiles.keys() == profile_rows.keys()
    assert all(q.m.work_profiles[ref] is row for ref, row in profile_rows.items())


@needs_tilelang
def test_first_iteration_reads_entry_without_solving_variable_recurrence():
    from test_frontend_s3 import api, analyze
    from tilesight_for_tilelang.frontend.query import Query
    _,t=api()
    task=t.Var('task','int32')
    state=t.decl_buffer((1,), 'int32', name='state', scope='local')
    out=t.decl_buffer((4,), 'int32', name='out')
    source=analyze(t.SeqStmt([t.BufferStore(state,7,[0]),
        t.For(task,0,4,t.ForKind.SERIAL,t.SeqStmt([
            t.BufferStore(out,state[0],[task]),
            t.BufferStore(state,state[0]*state[0]+task,[0])]))]),(out,))
    query=Query(source)
    read=next(e for e in source.expressions.values()
              if e.opcode=='BufferLoad' and '/item:0/value' in e.expr_id)
    ctx=source.contexts[source.expression_contexts[read.expr_id]]
    axis=next(a['axis_id'] for a in ctx.axes if a['kind']=='temporal_loop')
    first=query.resolve(read.expr_id,query.session.bound_context(ctx,{axis:0}))
    later=query.resolve(read.expr_id,query.session.bound_context(ctx,{axis:1}))
    assert first.state=='known' and int(first.value)==7
    assert later.state=='unresolved'  # No nonlinear recurrence simulation.


@needs_tilelang
@pytest.mark.parametrize('form,expected',[('left',19),('right',19),('subtract',-5),('reverse',None)])
def test_additive_recurrence_follows_lexical_operand_bindings(form,expected):
    from test_frontend_s3 import api,analyze,stores,value
    _,t=api()
    k,x,d=[t.Var(n,'int32') for n in ('k','x','d')]
    state=t.decl_buffer((1,),'int32',name='state',scope='local')
    out=t.decl_buffer((1,),'int32',name='out')
    update={'left':x+d,'right':d+x,'subtract':x-d,'reverse':d-x}[form]
    body=t.SeqStmt([t.BufferStore(state,7,[0]),
        t.For(k,0,4,t.ForKind.SERIAL,t.SeqStmt([
            t.Bind(x,state[0]),t.Bind(d,3),t.BufferStore(state,update,[0])])),
        t.BufferStore(out,state[0],[0])])
    result=value(stores(analyze(body,(out,)))[-1])
    if expected is None:
        assert result.state=='unresolved'
    else:
        assert result.state=='known' and int(result.value)==expected


@needs_tilelang
def test_finite_wait_uses_modeled_bound_but_transaction_bytes_do_not():
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.dependency.facts import Facts, integer
    from tilesight_for_tilelang.frontend.dependency.ws.prepare import prepare
    from tilesight_for_tilelang.frontend.dependency.ws.averaging import project
    tvm,t=api()
    tx,task,k=[t.Var(n,'int32') for n in ('tx','task','k')]
    bound=t.decl_buffer((1,),'int32',name='bound',scope='local')
    flag=t.decl_buffer((1,),'bool',name='flag',scope='local')
    bar=t.decl_buffer((2,),'uint64',name='bar',scope='shared.barrier')
    out=t.decl_buffer((128,),'float32',name='out')
    iv=t.IterVar(tvm.ir.Range(0,128),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    call=lambda name,*args:t.Evaluate(intrin(t,'handle',name,*args))
    body=t.For(task,0,3,t.ForKind.SERIAL,t.SeqStmt([
        t.BufferStore(bound,task+3,[0]),
        t.BufferStore(flag,bound[0]<task+4,[0]),
        t.For(k,0,bound[0],t.ForKind.SERIAL,t.SeqStmt([
            t.BufferStore(out,t.const(1,'float32'),[tx]),
            call('tirx.ptx_arrive_barrier',bar[k%2]),
            call('tl.mbarrier_wait_parity',bar[k%2],k%2)])),
        t.IfThenElse(flag[0],call('tl.mbarrier_wait_parity',bar[bound[0]%2],bound[0]%2),None),
        call('tl.mbarrier_expect_tx',bar[bound[0]%2],bound[0])]))
    scope=t.AttrStmt(tvm.runtime.convert([128]),'kWarpSpecializationScope',0,body)
    source=bind(t.AttrStmt(iv,'thread_extent',128,scope),(out,))
    f=Facts(source); p=prepare(f,next(n for n in source.nodes.values() if n.ws_scope))
    q,p,spec=project(f,p)
    assert spec['means'][0]['modeled_round_count']==4
    assert spec['projected_boundary_aliases']
    waits=[r for r in p.protocol_inputs if r['action']=='wait']
    finite=waits[-1]
    assert integer(finite['parameters']['arg:1']['value'].value)==0
    assert integer(finite['resource']['offsets'][0])==0
    expect=next(r for r in p.protocol_inputs if r['action']=='expect_tx')
    assert integer(expect['parameters']['arg:1']['value'].value)==3
    assert integer(expect['resource']['offsets'][0])==0
    assert spec['source_task_guards']
    from tilesight_for_tilelang.frontend.dependency.ws.normalize import normalize
    streams=normalize(q,p)['streams']
    assert any(r['event_ref']==finite['event_ref'] for r in streams)

    # Neither one sample nor a matching mean establishes a coordinate alias.
    from tilesight_for_tilelang.frontend.dependency.ws.average_bounds import BoundAliases
    proof=BoundAliases(f,prepare(f,next(n for n in source.nodes.values() if n.ws_scope)),spec)
    axis_id=next(iter(spec['task_bindings']))
    symbol=source.symbol_objects[axis_id]
    origin=next(c for c in source.contexts.values() if any(a['axis_id']==axis_id for a in c.axes))
    delta=t.Select(t.EQ(symbol,0),0,t.Select(t.EQ(symbol,1),1,-1))
    assert proof._offset(symbol+3+delta,symbol+3,origin) is None


@needs_tilelang
def test_repeated_model_uses_same_cut_for_inline_carried_counter_increment():
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.ws.prepare import prepare
    from tilesight_for_tilelang.frontend.dependency.ws.averaging import project
    from tilesight_for_tilelang.frontend.dependency.ws.normalize import normalize
    tvm,t=api()
    tx,task,k=[t.Var(n,'int32') for n in ('tx','task','k')]
    g=t.decl_buffer((1,),'int32',name='g',scope='local')
    bar=t.decl_buffer((2,),'uint64',name='bar',scope='shared.barrier')
    out=t.decl_buffer((128,),'float32',name='out')
    iv=t.IterVar(tvm.ir.Range(0,128),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    call=lambda name,*args:t.Evaluate(intrin(t,'handle',name,*args))
    body=t.SeqStmt([t.BufferStore(g,0,[0]),
        t.For(task,0,4,t.ForKind.SERIAL,t.SeqStmt([
            t.For(k,0,task+1,t.ForKind.SERIAL,t.SeqStmt([
                t.BufferStore(out,t.const(1,'float32'),[tx]),
                call('tirx.ptx_arrive_barrier',bar[(g[0]+k)%2]),
                call('tl.mbarrier_wait_parity',bar[(g[0]+k)%2],(g[0]+k)//2%2)])),
            t.IfThenElse(task+1<4,call('tl.mbarrier_wait_parity',bar[0],0),None),
            t.BufferStore(g,g[0]+(task+1),[0])]))])
    scope=t.AttrStmt(tvm.runtime.convert([128]),'kWarpSpecializationScope',0,body)
    source=bind(t.AttrStmt(iv,'thread_extent',128,scope),(out,))
    f=Facts(source); original=prepare(f,next(n for n in source.nodes.values() if n.ws_scope))
    q,p,spec=project(f,original,repeat_tasks=True)
    assert spec['means'][0]['modeled_round_count']==3  # Odd average-task slot period.
    assert spec['protocol_task_domain']=='repeated_average_task'
    assert len(p.events)==len(original.events)
    normalized=normalize(q,p)
    assert not normalized['requirements'],normalized['requirements']
    assert sum(r['count'] for r in normalized['streams'] if r['action']=='arrive')==12
    finite=next(r for r in p.protocol_inputs if r['action']=='wait' and '/then/value' in r['event_ref'])
    assert sum(r['count'] for r in normalized['streams'] if r['event_ref']==finite['event_ref'])==3
    assert source.work_profiles is q.m.work_profiles

