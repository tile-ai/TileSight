import pytest
from dataclasses import replace
from conftest import needs_tilelang
from test_frontend_s3 import api,analyze,stores,value
from tilesight_for_tilelang.frontend.query import Query

pytestmark=needs_tilelang


def test_resolved_child_is_not_lost_when_it_shares_a_descendant():
    _,t=api();x=t.Var('x','int32');y=t.Var('y','int32')
    out=t.decl_buffer((1,),'int32')
    m=analyze(t.SeqStmt([t.Bind(x,1),t.Bind(y,2),t.BufferStore(out,x+(x+y),[0])]),(out,))
    f=value(stores(m)[-1]);assert f.state=='known' and int(f.value)==4


@pytest.mark.parametrize('op,initial,expected',[('Min',99,2),('Max',-99,11)])
@pytest.mark.parametrize('count',[0,4])
@pytest.mark.parametrize('scope',['local','shared'])
def test_integer_extrema_exit_queries_keep_source_loop(op,initial,expected,count,scope):
    _,t=api();k=t.Var('k','int32')
    a=t.decl_buffer((1,),'int32',name='acc',scope=scope)
    data=t.decl_buffer((8,),'int32',name='data');out=t.decl_buffer((1,),'int32')
    combine=getattr(t,op)
    body=t.SeqStmt([t.BufferStore(a,initial,[0]),
        t.For(k,2,count,t.ForKind.SERIAL,t.BufferStore(a,combine(a[0],data[k]),[0])),
        t.BufferStore(out,a[0],[0])])
    m=analyze(body,(data,out),{'data':[20,30,7,2,11,5,40,50]})
    f=value(stores(m)[-1]);assert f.state=='known' and int(f.value)==(expected if count else initial)
    assert sum(n.kind=='loop' for n in m.nodes.values())==1
    q=Query(m);sink=stores(m)[-1]
    ref=next(p.expr_ref for p in sink.operands if p.operand_id.endswith('/value'))
    ctx=m.contexts[sink.execution_context_ref]
    assert int(q.resolve(ref,ctx,'structure').value)==int(q.resolve(ref,ctx,'work').value)


@pytest.mark.parametrize('ws',[False,True])
def test_supplied_shape_is_a_fact_in_both_execution_modes(ws):
    _,t=api();n=t.Var('n','int32')
    data=t.decl_buffer((n,),'int32',name='data');out=t.decl_buffer((1,),'int32')
    m=analyze(t.BufferStore(out,data[1],[0]),(data,out),{'n':2,'data':[3,7]})
    sink=stores(m)[-1];q=Query(m)
    ref=next(p.expr_ref for p in sink.operands if p.operand_id.endswith('/value'))
    ctx=replace(m.contexts[sink.execution_context_ref],ws_scope=ws)
    result=q.resolve(ref,ctx,'structure')
    assert result.state=='known' and int(result.value)==7


@pytest.mark.parametrize('mode',['conditional','carried_term','unknown_input','oversized'])
def test_extrema_rule_does_not_evaluate_arbitrary_loop_state(mode):
    _,t=api();k=t.Var('k','int32')
    a=t.decl_buffer((1,),'int32',scope='local');b=t.decl_buffer((1,),'int32',scope='local')
    data=t.decl_buffer((300,),'int32',name='data');out=t.decl_buffer((1,),'int32')
    term=b[0] if mode=='carried_term' else data[k]
    update=t.BufferStore(a,t.Min(a[0],term),[0])
    if mode=='conditional':update=t.IfThenElse(data[k]>0,update,None)
    if mode=='carried_term':update=t.SeqStmt([update,t.BufferStore(b,b[0]+1,[0])])
    count=300 if mode=='oversized' else 4
    bindings={} if mode in ('unknown_input','conditional') else {'data':{'fill':7}}
    m=analyze(t.SeqStmt([t.BufferStore(a,99,[0]),t.BufferStore(b,0,[0]),
        t.For(k,0,count,t.ForKind.SERIAL,update),t.BufferStore(out,a[0],[0])]),(data,out),bindings)
    assert value(stores(m)[-1]).state=='unresolved'
