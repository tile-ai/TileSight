from types import SimpleNamespace
from dataclasses import replace
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.frontend.contracts import Fact
from tilesight_for_tilelang.frontend.dependency.contracts import Event


def profile(expr, domains, symbols, participants=None):
    from tilesight_for_tilelang.frontend.work.integrate import Integrator
    p = dict(quantity=dict(metric='operation_count'), integrand=expr, domains=domains,
             unresolved_fields=[], total=Integrator(symbols).run(expr, domains))
    fact = Fact.known(participants or {})
    module = SimpleNamespace(work_profiles={'p':p}, symbol_objects=symbols,
                             operations={'op':SimpleNamespace(participants=fact)})
    event = Event('event','op','source','ctx',fact,(),{},('p',))
    return module, event


@needs_tilelang
def test_cap16_is_an_allocation_of_source_total_not_a_second_repeat_scale():
    from test_frontend_s3 import api
    from tilesight_for_tilelang.frontend.assembly.work import quantities
    _, t = api(); k, j = t.Var('k','int32'), t.Var('j','int32')
    domains = [dict(axis_id=a,kind='temporal_loop',lower=t.IntImm('int32',0),extent=t.IntImm('int32',n),step=1)
               for a,n in (('k',4),('j',32))]
    m,e = profile(j+1, domains, {'k':k,'j':j})
    e.work_allocation = dict(restrictions={},aggregate_axis_ids=('j',),aggregate_share=(1,16))
    values, pending = quantities(m,e,(dict(axis_id='k',extent=Fact.known(4)),))
    assert not pending
    assert values[0][1] == 33 and 16*values[0][1] == sum(range(1,33))


@needs_tilelang
def test_folded_slot_profiles_count_once_and_finite_core_parts_conserve_work():
    from test_frontend_s3 import api
    from tilesight_for_tilelang.frontend.assembly.work import quantities
    _,t = api(); k,j = t.Var('k','int32'),t.Var('j','int32')
    domains = [dict(axis_id=a,kind='temporal_loop',lower=t.IntImm('int32',0),extent=t.IntImm('int32',n),step=1)
               for a,n in (('k',8),('j',2))]
    m,e = profile(t.if_then_else(k%2==j,5,0),domains,{'k':k,'j':j})
    def piece(first,step,count,slot):
        return dict(axis_id='k',coordinates=dict(first=first,step=step,count=count),
                    allocation=dict(restrictions={'j':(slot,slot+1)},aggregate_share=(1,1)))
    def evaluate(parts,count):
        ev=replace(e,work_allocation=dict(source_domains=parts,normalization_count=count,normalized_axis_id='common'))
        q,p=quantities(m,ev,(dict(axis_id='common',extent=Fact.known(count)),))
        assert not p
        return q[0][1]
    assert evaluate((piece(0,2,4,0),piece(1,2,4,1)),8) == 5
    prefix=evaluate((piece(0,1,1,0),),1)
    core=evaluate((piece(2,2,3,0),piece(1,2,4,1)),7)
    assert prefix+7*core == 40


@needs_tilelang
def test_split_actor_partitions_scalar_count_without_rescaling_collective():
    from test_frontend_s3 import api
    from tilesight_for_tilelang.frontend.assembly.work import quantities
    _,t=api(); tx=t.Var('tx','int32')
    full=dict(frame=('tx',),exact_points=tuple((i,) for i in range(256)))
    m,e=profile(t.IntImm('int32',1),[dict(axis_id='tx',kind='physical_thread',lower=t.IntImm('int32',0),
                        extent=t.IntImm('int32',256),step=1)],{'tx':tx},full)
    left=replace(e,participants=Fact.known(dict(frame=('tx',),exact_points=tuple((i,) for i in range(128)))))
    right=replace(e,participants=Fact.known(dict(frame=('tx',),exact_points=tuple((i,) for i in range(128,256)))))
    assert quantities(m,left,())[0][0][1] == quantities(m,right,())[0][0][1] == 128


@needs_tilelang
def test_integral_cache_reuses_frozen_domains_but_not_scaling_or_other_partitions(monkeypatch):
    from test_frontend_s3 import api
    from tilesight_for_tilelang.frontend.assembly.work import quantities,IntegralCache,Integrator
    _,t=api(); tx,k=t.Var('tx','int32'),t.Var('k','int32')
    full=dict(frame=('tx',),exact_points=tuple((i,) for i in range(8)))
    domains=[dict(axis_id=a,kind=kind,lower=t.IntImm('int32',0),extent=t.IntImm('int32',n),step=1)
             for a,n,kind in [('tx',8,'physical_thread'),('k',4,'temporal_loop')]]
    m,e=profile(tx+k+1,domains,{'tx':tx,'k':k},full)
    cache=IntegralCache(m); calls=[]; original=Integrator.run
    def run(self,*args,**kwargs):
        calls.append(1)
        return original(self,*args,**kwargs)
    monkeypatch.setattr(Integrator,'run',run)
    def event(first=0,step=1,count=4,threads=(0,1,2,3),share=(1,1)):
        return replace(e,participants=Fact.known(dict(frame=('tx',),exact_points=tuple((x,) for x in threads))),
            work_allocation=dict(normalization_count=1,source_domains=(dict(axis_id='k',
                coordinates=dict(first=first,step=step,count=count),
                allocation=dict(restrictions={},aggregate_share=share)),)))
    base=quantities(m,event(),(),integrals=cache)[0][0][1]
    before=len(calls)
    scaled=quantities(m,event(share=(1,2)),(dict(axis_id='repeat',extent=Fact.known(2)),),integrals=cache)
    assert scaled[0][0][1]==base/4 and len(calls)==before
    for ev in (event(threads=(4,5,6,7)),event(step=2,count=2),event(count=3),event(first=1,count=3)):
        before=len(calls)
        cached=quantities(m,ev,(),integrals=cache)
        assert len(calls)>before
        assert cached==quantities(m,ev,())
    with pytest.raises(ValueError,match='different frozen module'):
        quantities(SimpleNamespace(**vars(m)),event(),(),integrals=cache)


@needs_tilelang
@pytest.mark.parametrize('selected_count', (1,31))
def test_symbolic_election_keeps_s5_cardinality_through_actor_partition(selected_count):
    from test_frontend_s3 import api
    from tilesight_for_tilelang.frontend.assembly.work import quantities
    from tilesight_for_tilelang.frontend.dependency.ws.execution import partition_thread_events
    _,t=api()
    source=dict(frame=('tx',),exact_points=None,count=Fact.known(selected_count),
                selection=dict(kind='warp_election',count_when_active=selected_count))
    m,e=profile(t.IntImm('int32',selected_count),[],{},source)
    m.operations['op'].semantics=dict(kind='compute')
    e.completion='immediate'
    cells=[dict(frame=('tx',),points=((0,),),domain_refs=('event',)),
           dict(frame=('tx',),points=tuple((i,) for i in range(1,32)),domain_refs=('event',))]
    graph=SimpleNamespace(views={'event':dict(source_event_ref='event')})
    events,_=partition_thread_events(SimpleNamespace(m=m),graph,{'event':e},cells)
    results=[quantities(m,event,()) for event in events.values()]
    assert all(not pending for _,pending in results)
    assert sum(q[0][1] for q,_ in results)==selected_count


def test_coordinate_cost_policy_is_explicit_ws_only_and_data_vetoes_it():
    from tilesight_for_tilelang.frontend.work.control_policy import coordinate_condition
    context=SimpleNamespace(ws_scope=True,axes=({'axis_id':'k'},))
    node=SimpleNamespace(kind='branch',expr_refs={'predicate':'predicate'},attributes={
        'predicate_attribution':dict(value_axis_ids=('k',),complete=True)})
    op=SimpleNamespace(execution_context_ref='ctx',owner_node_ref='node',
        semantics=dict(completion='immediate',effects=()),result_specs=({'result_id':'predicate'},))
    m=SimpleNamespace(contexts={'ctx':context},nodes={'node':node})
    assert coordinate_condition(m,op)
    context.ws_scope=False
    assert not coordinate_condition(m,op)
    context.ws_scope=True;node.attributes['predicate_attribution']['data_refs']=('runtime',)
    assert not coordinate_condition(m,op)


@needs_tilelang
def test_assembly_consumes_frozen_facts_without_query_or_profile_preparation(monkeypatch):
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    from tilesight_for_tilelang.frontend.contracts import payload
    from tilesight_for_tilelang.frontend.assembly import assemble
    import tilesight_for_tilelang.frontend.query as query
    from tilesight_for_tilelang.frontend.work.profiles import ProfileBuilder
    _, t = api()
    a = t.decl_buffer((8,), 'float32', name='a')
    b = t.decl_buffer((8,), 'float32', name='b')
    i = t.Var('i','int32')
    module = analyze_dependencies(bind(t.For(i,0,8,t.ForKind.SERIAL,t.BufferStore(b,a[i]+1.0,[i])),(a,b)))
    before = payload(module)
    def forbidden(*args, **kwargs):
        raise AssertionError('assembly must not re-enter a frontend parser')
    monkeypatch.setattr(query, 'Query', forbidden)
    monkeypatch.setattr(ProfileBuilder, 'prepare', forbidden)
    result = assemble(module)
    assert result.table is not None, result.requirements
    assert payload(module) == before
