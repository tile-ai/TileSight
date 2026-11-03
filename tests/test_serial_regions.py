"""One-time protocol regions execute serially without becoming periodic loops."""
from dataclasses import replace
from types import SimpleNamespace as NS
import pytest
from tilesight_for_tilelang.semantics.model_facts import Operation,Quantity,Dependency,Pipeline
from tilesight_for_tilelang.semantics.serial_regions import serialize_region
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import ProgramTable,Region
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.validation import validate_table
from tilesight_for_tilelang.semantics.program_binding.regions import bind_regions,operation_loop_axes


def test_arrive_and_wait_endpoints_do_not_create_a_fake_operation_cycle():
    sync=Operation('sync','sync','consumer','control','sync_threads','int32')
    flip=Operation('flip','flip','protocol','synchronization','barrier_flip','int32')
    value=Operation('compute','compute','producer','scalar','add','float32',
                    (Quantity('operation_count','operations',7.,'scalar_invocation'),))
    edges=(Dependency('sync','start','flip','done',0),
           Dependency('compute','done','flip','done',0),Dependency('flip','done','sync','done',0))
    rows,deps,audit,issues=serialize_region((sync,flip,value),edges)
    assert not issues
    ordinal={o.instance_id:i for i,o in enumerate(rows)}
    assert ordinal['sync:serial:start']<ordinal['flip:serial:done']<ordinal['sync:serial:done']
    assert ordinal['compute']<ordinal['flip:serial:done']
    assert all(ordinal[e.source]<ordinal[e.target] for e in deps)
    assert [o for o in rows if o.quantities]==[value]
    assert ('sync','sync:serial:start','sync:serial:done') in audit


def test_unknown_empty_work_is_not_treated_as_a_zero_cost_protocol():
    unknown=Operation('x','x','actor','unknown','extern','float32')
    _,_,audit,issues=serialize_region((unknown,),())
    assert not issues and audit==(('x','x','x'),)


def test_real_cost_cycle_is_kept_as_a_finding():
    a=Operation('a','a','actor','scalar','add','float32')
    b=replace(a,instance_id='b')
    _,_,_,issues=serialize_region((a,b),(Dependency('a','done','b','start',0),Dependency('b','done','a','start',0)))
    assert issues[0][0]=='serial_region_event_cycle'


def test_detached_serial_region_binds_to_sequence_without_pipeline_search():
    ops=tuple(Operation(i,i,'actor','scalar','add','float32') for i in ('a','b'))
    p=Pipeline('serial',('a','b'),(Dependency('a','done','b','start',0),),serial=True)
    node=Region('serial-body','serial',pipeline='serial')
    root=Region('outer','loop',(node,),trip_count=2,coordinate_ref='k')
    table=ProgramTable('test',root,(p,),ops)
    validate_table(table)
    assert ProgramTable.from_payload(table.payload())==table
    assert operation_loop_axes(table)=={'a':{'k':'region_0'},'b':{'k':'region_0'}}
    class Sight:
        Sequence=staticmethod(lambda children,**kw:NS(children=children,**kw))
        Loop=staticmethod(lambda name,count,body:NS(name=name,count=count,body=body))
        Pipeline=staticmethod(lambda *a,**kw:pytest.fail('serial must not create Pipeline'))
    bound={i:NS(op_id=i,actor='actor',reads=(),writes=()) for i in ('a','b')}
    result=bind_regions(table,Sight,bound)
    assert result.body.count==2 and result.body.body.children==(bound['a'],bound['b'])
    broken=replace(table,pipelines=(replace(p,operations=('b','a')),))
    with pytest.raises(ValueError,match='violates'):validate_table(broken)


def test_serial_done_targets_are_not_expanded_into_unordered_markers():
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.events import normalize_table_events
    rows=tuple(Operation(i,i,'actor','control','sync','int32') for i in ('a','b'))
    p=Pipeline('serial',('a','b'),(Dependency('a','done','b','done',0),),serial=True)
    table=ProgramTable('test',Region('root','serial',pipeline='serial'),(p,),rows)
    assert normalize_table_events(table)==table
    validate_table(table)
