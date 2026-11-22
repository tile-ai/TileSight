"""A tile operation is not a set of independently partitionable scalar calls."""
from types import SimpleNamespace
from conftest import needs_tilelang
from tilesight_for_tilelang.frontend.contracts import Fact
from tilesight_for_tilelang.frontend.dependency.contracts import Event
from tilesight_for_tilelang.frontend.dependency.ws.execution import partition_thread_events


def test_local_tile_copy_stays_whole_while_scalar_work_splits():
    source=dict(frame=('tx',),exact_points=tuple((i,) for i in range(128)),
                exact_membership_when_active=True)
    events={name:Event(name,name,name,'ctx',Fact.known(source),(),{},('work:'+name,),
                accesses=(SimpleNamespace(scope='local.fragment'),),completion='synchronous')
            for name in ('tile','scalar')}
    # A scalar Access is rewritten on split; use the real dataclass there.
    from tilesight_for_tilelang.frontend.dependency.contracts import Access
    for name,event in events.items():
        event.accesses=(Access(name+'/read',name,'read','buf','local.fragment','view',(),(),True),)
    module=SimpleNamespace(operations={
        'tile':SimpleNamespace(semantics=dict(kind='memory',tile_family='copy')),
        'scalar':SimpleNamespace(semantics=dict(kind='compute'))})
    graph=SimpleNamespace(views={name:dict(source_event_ref=name) for name in events})
    cells=[dict(frame=('tx',),points=tuple((i,) for i in range(128) if (i%32==0)==leader),
                domain_refs=('tile','scalar')) for leader in (True,False)]
    result,_=partition_thread_events(SimpleNamespace(m=module),graph,events,cells)
    assert 'tile' in result and result['tile'].participants is events['tile'].participants
    assert len([e for e in result.values() if e.operation_ref=='tile'])==1
    scalar=[e for e in result.values() if e.operation_ref=='scalar']
    assert sorted(len(e.participants.value['exact_points']) for e in scalar)==[4,124]
    assert graph.views['tile']['actor_cells']==(0,1)


def test_elected_candidate_hull_is_not_partitioned_into_exact_executions():
    from dataclasses import replace
    source=dict(frame=('tx',),exact_points=None,count=Fact.known(1),
        selection=dict(kind='warp_election',count_when_active=1),
        exact_membership_when_active=False)
    event=Event('elect_value','op','op','ctx',Fact.known(source),(),{},('profile',),
                completion='immediate')
    cells=[dict(frame=('tx',),points=((0,),),domain_refs=('elect_value',)),
           dict(frame=('tx',),points=tuple((i,) for i in range(1,32)),domain_refs=('elect_value',))]
    facts=SimpleNamespace(m=SimpleNamespace(operations={'op':SimpleNamespace(semantics=dict(kind='compute'))}))
    graph=SimpleNamespace(views={'elect_value':dict(source_event_ref='elect_value')})
    output,_=partition_thread_events(facts,graph,{'elect_value':event},cells)
    assert tuple(output)==('elect_value',)
    assert output['elect_value'].participants is event.participants
    assert output['elect_value'].participants.value['count'].value==1
    assert graph.views['elect_value']['actor_cells']==(0,1)
    assert output['elect_value'].work_profile_refs==('profile',)
    # A genuinely exact set still admits independent per-thread splitting.
    exact=replace(event,participants=Fact.known(dict(source,exact_points=tuple((i,) for i in range(32)))))
    graph=SimpleNamespace(views={'elect_value':dict(source_event_ref='elect_value')})
    output,_=partition_thread_events(facts,graph,{'elect_value':exact},cells)
    assert sorted(len(e.participants.value['exact_points']) for e in output.values())==[1,31]


@needs_tilelang
def test_s1_register_copy_carries_tile_semantics():
    from test_frontend_s3 import api
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.semantics import describe
    _,t=api()
    a=t.decl_buffer((16,),'float32',scope='local.fragment')
    b=t.decl_buffer((16,),'float16',scope='local.fragment')
    addr=lambda buffer:intrin(t,'handle','tirx.address_of',buffer[0])
    semantic,_=describe(intrin(t,'handle','tl.tileop.copy',addr(a),addr(b)))
    assert semantic['tile_family']=='copy'
    assert semantic['effects']==[(0,'read'),(1,'write')]
