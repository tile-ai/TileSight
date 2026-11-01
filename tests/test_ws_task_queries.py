"""Persistent task headers and conditional exits use exact historical domains."""
from dataclasses import replace
from types import SimpleNamespace as NS
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.ws_query_domains import select_domain
from tilesight_for_tilelang.semantics.contracts import QueryLoopDomain,SourceRef


def test_domain_matches_history_before_current_task_and_requires_snapshot():
    scope=SourceRef(('root',));loop=SourceRef(('root','loop'));index=object();variable=object()
    defs={'outer':NS(kind='coordinate',symbol_id='v')};syms={'v':NS(variable=variable)}
    a=QueryLoopDomain('a',scope,loop,(('outer',0),),3,2,index)
    b=replace(a,fact_id='b',outer_coordinates=(('outer',1),),extent=7)
    def select(overrides=(),fixed=None,facts=(a,b),snapshot=index,owner=scope):
        return select_domain(facts,owner,loop,overrides,fixed or {},defs,syms,snapshot)
    assert select((('outer',0),),{variable:1}) is a
    assert select(fixed={variable:1}) is b
    assert select() is None
    assert select(fixed={variable:1},snapshot=object()) is None
    assert select(fixed={variable:1},owner=SourceRef(('other',))) is None
    assert select(fixed={variable:1},facts=(b,replace(b,extent=8))) is None


def test_domain_requires_matching_cta_and_distinct_coordinate_identity():
    index=object();scope=SourceRef(('root',));loop=SourceRef(('root','loop'))
    v0,v1,cta=object(),object(),object()
    defs={s:NS(kind='coordinate',symbol_id=s) for s in ('a','b','cta')}
    symbols={s:NS(variable=v) for s,v in zip(('a','b','cta'),(v0,v1,cta))}
    fact=QueryLoopDomain('f',scope,loop,(('a',2),('cta',0)),0,64,index)
    assert select_domain((fact,),scope,loop,(),{v1:2,cta:0},defs,symbols,index) is None
    assert select_domain((fact,),scope,loop,(),{v0:2,cta:1},defs,symbols,index) is None
    assert select_domain((fact,),scope,loop,(),{v0:2,cta:0},defs,symbols,index) is fact


def query_fixture(stmt,context,domains):
    from tilesight_for_tilelang.semantics.structure import extract_structure
    from tilesight_for_tilelang.semantics.expression_index import build_query_index
    from tilesight_for_tilelang.semantics.expression_query import ExpressionResolver
    from tilesight_for_tilelang.semantics.contracts import ExpressionQuery
    tree=extract_structure(stmt);index=build_query_index(tree)
    condition=[u for u in index.uses if u.operand=='condition'][-1]
    facts=domains(tree,index)
    request=ExpressionQuery(condition.use_id,ws_scope=tree.source)
    result=ExpressionResolver(index).resolve(request,context,ws_loop_domains=facts)
    return result,index


@needs_tilelang
def test_conditional_counter_drain_uses_exact_summary_without_reset():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    t=tvm.tirx;k=t.Var('k','int32');s=t.decl_buffer((1,),'int32',scope='local.var')
    stmt=t.SeqStmt([t.BufferStore(s,11,[0]),t.For(k,3,64,t.ForKind.SERIAL,
        t.IfThenElse(k>3,t.BufferStore(s,s[0]+1,[0]),None)),
        t.IfThenElse(s[0]==74,t.Evaluate(1),None)])
    def facts(tree,index):
        loop=index.loops[0]
        return (QueryLoopDomain('loop',tree.source,loop.source,(),3,64,index),)
    result,_=query_fixture(stmt,ExpressionContext({}),facts)
    assert result.status=='constant' and int(result.value)==1
    assert result.loop_domain_facts==('loop',)
    assert any(s.kind=='ws_exact_counter_prefix' for s in result.loop_summaries)


@needs_tilelang
def test_task_exit_uses_each_prior_tasks_prepared_extent():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    t=tvm.tirx;w=t.Var('w','int32');k=t.Var('k','int32');unresolved=t.Var('opaque_bound','int32')
    s=t.decl_buffer((1,),'int32',scope='local.var')
    inner=t.For(k,5,unresolved,t.ForKind.SERIAL,t.BufferStore(s,s[0]+1,[0]))
    stmt=t.SeqStmt([t.BufferStore(s,7,[0]),t.For(w,0,2,t.ForKind.SERIAL,inner),
        t.IfThenElse(s[0]==16,t.Evaluate(1),None)])
    def facts(tree,index):
        outer=next(l for l in index.loops if l.attribute('loop_var').same_as(w))
        inner=next(l for l in index.loops if l.attribute('loop_var').same_as(k))
        coordinate=next(d for d in index.definitions if d.kind=='coordinate' and d.source==outer.source)
        return (QueryLoopDomain('outer',tree.source,outer.source,(),0,2,index),
            QueryLoopDomain('first',tree.source,inner.source,((coordinate.definition_id,0),),5,2,index),
            QueryLoopDomain('second',tree.source,inner.source,((coordinate.definition_id,1),),5,7,index))
    result,_=query_fixture(stmt,ExpressionContext({}),facts)
    assert result.status=='constant' and int(result.value)==1
    assert {'first','second'}<=set(result.loop_domain_facts)


@needs_tilelang
def test_runtime_condition_remains_unresolved_with_prepared_domain():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    t=tvm.tirx;k=t.Var('k','int32');data=t.decl_buffer((1,),'int32');s=t.decl_buffer((1,),'int32',scope='local.var')
    stmt=t.SeqStmt([t.BufferStore(s,0,[0]),t.For(k,0,3,t.ForKind.SERIAL,
        t.IfThenElse(data[0]>0,t.BufferStore(s,s[0]+1,[0]),None)),
        t.IfThenElse(s[0]==3,t.Evaluate(1),None)])
    def facts(tree,index):return (QueryLoopDomain('loop',tree.source,index.loops[0].source,(),0,3,index),)
    result,_=query_fixture(stmt,ExpressionContext({}),facts)
    assert result.status not in ('constant',)


@needs_tilelang
def test_terminal_constant_overwrite_does_not_demand_runtime_history():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    t=tvm.tirx;k=t.Var('k','int32');data=t.decl_buffer((1,),'int32');s=t.decl_buffer((1,),'int32',scope='local.var')
    stmt=t.SeqStmt([t.BufferStore(s,data[0],[0]),t.For(k,0,64,t.ForKind.SERIAL,
        t.BufferStore(s,5,[0])),t.IfThenElse(s[0]==5,t.Evaluate(1),None)])
    def facts(tree,index):return (QueryLoopDomain('loop',tree.source,index.loops[0].source,(),0,64,index),)
    result,_=query_fixture(stmt,ExpressionContext({}),facts)
    assert result.status=='constant' and int(result.value)==1


@needs_tilelang
def test_conditional_final_overwrite_bypasses_unrelated_history():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    t=tvm.tirx;k=t.Var('k','int32');data=t.decl_buffer((1,),'int32');s=t.decl_buffer((1,),'int32',scope='local.var')
    body=t.IfThenElse(k==4095,t.BufferStore(s,5,[0]),t.BufferStore(s,s[0]+data[0],[0]))
    stmt=t.SeqStmt([t.BufferStore(s,0,[0]),t.For(k,0,4096,t.ForKind.SERIAL,body),
        t.IfThenElse(s[0]==5,t.Evaluate(1),None)])
    def facts(tree,index):return (QueryLoopDomain('loop',tree.source,index.loops[0].source,(),0,4096,index),)
    result,_=query_fixture(stmt,ExpressionContext({}),facts)
    assert result.status=='constant' and int(result.value)==1


@needs_tilelang
@pytest.mark.parametrize('mismatch',['snapshot','scope'])
def test_unmatched_domain_does_not_change_existing_demand_order(mismatch):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    t=tvm.tirx;k=t.Var('k','int32');s=t.decl_buffer((1,),'int32',scope='local.var')
    stmt=t.SeqStmt([t.BufferStore(s,0,[0]),t.For(k,0,64,t.ForKind.SERIAL,
        t.IfThenElse(k>0,t.BufferStore(s,s[0]+1,[0]),None)),
        t.IfThenElse(s[0]==63,t.Evaluate(1),None)])
    def facts(tree,index):
        return (QueryLoopDomain('wrong',SourceRef(('wrong',)) if mismatch=='scope' else tree.source,
            index.loops[0].source,(),0,64,object() if mismatch=='snapshot' else index),)
    ordinary,_=query_fixture(stmt,ExpressionContext({}),lambda tree,index:())
    unmatched,_=query_fixture(stmt,ExpressionContext({}),facts)
    assert unmatched.status==ordinary.status and unmatched.reasons==ordinary.reasons
    assert not unmatched.loop_domain_facts


@needs_tilelang
def test_symbolic_counter_prefix_preserves_intervals_and_subtraction():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    t=tvm.tirx;k=t.Var('k','int32');s=t.decl_buffer((1,),'int32',scope='local.var')
    update=t.IfThenElse(k<5,t.BufferStore(s,s[0]+2,[0]),t.BufferStore(s,s[0]-1,[0]))
    expected=t.Select(k<5,10+2*(k-2),14-(k-4))
    body=t.SeqStmt([update,t.IfThenElse(s[0]==expected,t.Evaluate(1),None)])
    stmt=t.SeqStmt([t.BufferStore(s,10,[0]),t.For(k,3,5,t.ForKind.SERIAL,body)])
    def facts(tree,index):return (QueryLoopDomain('loop',tree.source,index.loops[0].source,(),3,5,index),)
    result,_=query_fixture(stmt,ExpressionContext({}),facts)
    assert result.status in ('constant','symbolic')
    assert any(s.kind=='ws_exact_counter_prefix' for s in result.loop_summaries)
    for i in range(3,8):
        evaluated=tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(result.value,{k:t.IntImm('int32',i)}))
        assert int(evaluated)==1


@needs_tilelang
def test_counter_dependent_condition_keeps_existing_rule():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    t=tvm.tirx;k=t.Var('k','int32');s=t.decl_buffer((1,),'int32',scope='local.var')
    stmt=t.SeqStmt([t.BufferStore(s,0,[0]),t.For(k,0,4,t.ForKind.SERIAL,
        t.IfThenElse(s[0]<2,t.BufferStore(s,s[0]+1,[0]),None)),
        t.IfThenElse(s[0]==2,t.Evaluate(1),None)])
    def facts(tree,index):return (QueryLoopDomain('loop',tree.source,index.loops[0].source,(),0,4,index),)
    result,_=query_fixture(stmt,ExpressionContext({}),facts)
    assert not any(s.kind=='ws_exact_counter_prefix' for s in result.loop_summaries)


@needs_tilelang
def test_predicated_counter_read_is_not_an_unconditional_increment():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    t=tvm.tirx;k=t.Var('k','int32');flag=t.Var('flag','bool')
    s=t.decl_buffer((1,),'int32',scope='local.var')
    read=t.BufferLoad(s,[0],predicate=flag)
    stmt=t.SeqStmt([t.BufferStore(s,0,[0]),t.For(k,0,4,t.ForKind.SERIAL,
        t.BufferStore(s,read+1,[0])),t.IfThenElse(s[0]==4,t.Evaluate(1),None)])
    def facts(tree,index):return (QueryLoopDomain('loop',tree.source,index.loops[0].source,(),0,4,index),)
    result,_=query_fixture(stmt,ExpressionContext({}),facts)
    assert result.status!='constant'
    assert not any(s.kind=='ws_exact_counter_prefix' for s in result.loop_summaries)


@needs_tilelang
def test_nested_counter_summary_composes_prefix_inner_and_drain():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    t=tvm.tirx;w=t.Var('w','int32');k=t.Var('k','int32')
    bound=t.Var('bound','int32');s=t.decl_buffer((1,),'int32',scope='local.var')
    inner=t.For(k,0,bound,t.ForKind.SERIAL,
        t.IfThenElse(k>0,t.BufferStore(s,s[0]+1,[0]),None))
    body=t.SeqStmt([t.BufferStore(s,s[0]+3,[0]),inner,t.BufferStore(s,s[0]+1,[0])])
    stmt=t.SeqStmt([t.BufferStore(s,7,[0]),t.For(w,0,8,t.ForKind.SERIAL,body),
        t.IfThenElse(s[0]==67,t.Evaluate(1),None)]) # 7 + sum(3 + w + 1)
    def facts(tree,index):
        outer,inner=index.loops
        coord=next(d for d in index.definitions if d.kind=='coordinate' and d.source==outer.source)
        return (QueryLoopDomain('outer',tree.source,outer.source,(),0,8,index),)+tuple(
            QueryLoopDomain('inner:'+str(i),tree.source,inner.source,((coord.definition_id,i),),0,i+1,index)
            for i in range(8))
    result,_=query_fixture(stmt,ExpressionContext({}),facts)
    assert result.status=='constant' and int(result.value)==1
    assert any(s.kind=='ws_exact_counter_prefix' and s.iterations==8 and s.final==67
               for s in result.loop_summaries)


@needs_tilelang
def test_nested_zero_net_delta_does_not_hide_intermediate_overflow():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    t=tvm.tirx;w=t.Var('w','int32');k=t.Var('k','int32')
    s=t.decl_buffer((1,),'int32',scope='local.var')
    inner=t.For(k,0,1,t.ForKind.SERIAL,t.SeqStmt([
        t.BufferStore(s,s[0]+1,[0]),t.BufferStore(s,s[0]-1,[0])]))
    stmt=t.SeqStmt([t.BufferStore(s,2**31-1,[0]),t.For(w,0,1,t.ForKind.SERIAL,inner),
        t.IfThenElse(s[0]==2**31-1,t.Evaluate(1),None)])
    def facts(tree,index):
        outer,inner=index.loops
        coord=next(d for d in index.definitions if d.kind=='coordinate' and d.source==outer.source)
        return (QueryLoopDomain('outer',tree.source,outer.source,(),0,1,index),
            QueryLoopDomain('inner',tree.source,inner.source,((coord.definition_id,0),),0,1,index))
    result,_=query_fixture(stmt,ExpressionContext({}),facts)
    assert not any(s.kind=='ws_exact_counter_prefix' for s in result.loop_summaries)


@needs_tilelang
@pytest.mark.parametrize('denominator',[4,0])
def test_summary_folds_resolved_division_but_not_zero_denominators(denominator):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    t=tvm.tirx;k=t.Var('k','int32');s=t.decl_buffer((1,),'int32',scope='local.var')
    condition=t.Div(k,t.IntImm('int32',denominator))<256
    stmt=t.SeqStmt([t.BufferStore(s,0,[0]),t.For(k,0,8,t.ForKind.SERIAL,
        t.IfThenElse(condition,t.BufferStore(s,s[0]+1,[0]),None)),
        t.IfThenElse(s[0]==8,t.Evaluate(1),None)])
    def facts(tree,index):return (QueryLoopDomain('loop',tree.source,index.loops[0].source,(),0,8,index),)
    result,_=query_fixture(stmt,ExpressionContext({}),facts)
    summaries=[s for s in result.loop_summaries if s.kind=='ws_exact_counter_prefix']
    if denominator:
        assert result.status=='constant' and int(result.value)==1 and summaries
    else:
        assert result.status!='constant' and not summaries


@needs_tilelang
def test_task_protocol_rebinding_preserves_identity_and_excludes_one_time_work(monkeypatch):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent import queries
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.contracts import (
        PersistentCandidate,RoleTask,TaskRegion,TaskDomain,TaskInstance)
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.contracts import ProtocolScalar,ProtocolInput,BarrierAddress
    t=tvm.tirx;request=object()
    scalar=ProtocolScalar(('arg:0','index:0'),t.IntImm('int32',0),None,'unresolved',('old',),NS(request=request))
    address=BarrierAddress('storage','view',(scalar,),(),t.IntImm('int32',0))
    protocol=ProtocolInput('body','wait','active',(scalar,),((('arg:0',),address),),
        (('protocol_operand_unresolved',scalar.path,('old',)),))
    role=RoleTask('r','source-r',(),'loop',(1,),
        (TaskRegion((1,),'sequence','body',('body',)),),(),('setup',),('final',))
    domain=TaskDomain('r',(),(TaskInstance((0,),'active',0,2),TaskInstance((1,),'active',0,3)),
        'complete',2,5,(5,2),True,4096)
    candidate=PersistentCandidate('c','h',(role,),(0,),domains=(domain,))
    op=NS(instance_id='body',source_operation_id='source-body',bindings=(),predicates=(('guard',True,(),'coordinate'),),
        context=NS(context=NS(axes=(),predicates=())))
    scope=NS(persistent_candidates=(candidate,),operations=(op,),
        protocol_inputs=(replace(protocol,operation_ref='setup'),protocol,replace(protocol,operation_ref='final')))
    fact=NS(fact_id='domain',loop_source=SourceRef(('loop',)),outer_coordinates=(),minimum=0,extent=2)
    monkeypatch.setattr(queries,'loop_domain_facts',lambda *args: (fact,))
    monkeypatch.setattr(queries,'task_query_context',lambda op,role,row:NS(fixed_coordinates={},task=row.coordinates[0]))
    class Resolver:
        def __init__(self,index):pass
        def resolve(self,requested,context,**kwargs):
            assert requested is request and kwargs['ws_loop_domains']==(fact,)
            return NS(request=request,status='constant',value=t.IntImm('int32',context.task),
                reasons=(),loop_domain_facts=('domain',))
    monkeypatch.setattr(queries,'ExpressionResolver',Resolver)
    result,=queries.prepare_task_queries(scope,(),object())
    assert result.task_query_state=='operands_prepared' and result.protocol_state=='not_rebased'
    assert len({x.task_ref for x in result.task_protocols})==2
    for i,task in enumerate(result.task_protocols):
        assert [p.operation_ref for p in task.protocols]==['body']
        bound=task.protocols[0];a=bound.addresses[0][1]
        assert (a.storage_ref,a.view_ref)==('storage','view')
        assert a.indices[0] is bound.scalars[0] and int(a.indices[0].value)==i
        assert task.operation_contexts==(('body','source-body',op.predicates),)
    assert protocol.scalars[0].status=='unresolved' and candidate.task_protocols==()
    assert result.query_domains==(('domain',fact.loop_source.node_id,(),0,2),)
    scope.persistent_candidates=(replace(candidate,status='incomplete_candidate'),)
    partial,=queries.prepare_task_queries(scope,(),object())
    assert partial.task_query_state=='partial'
