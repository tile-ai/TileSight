"""Compact output conserves source work and merges relation fragments by domain."""
from types import SimpleNamespace as NS
from unittest.mock import patch
from tilesight_for_tilelang.semantics.model_facts import Operation,Quantity
from tilesight_for_tilelang.semantics.ws_projection.periodic import project_periodic
from tilesight_for_tilelang.semantics.ws_projection.coordinates import CoordinateMap,project_relation
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.contracts import MappedRelation
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.series import Series


def test_slot_work_values_do_not_control_dependency_mapping():
    q=lambda value:Quantity('read_bytes','bytes',value,'collective_invocation')
    ops={e:Operation(e,'same_source','actor','scalar','load','float32',(q(v),))
         for e,v in (('even',10.),('odd',20.))}
    events=tuple(NS(event_id=e,role_ref='r',source=NS(node_ref='root'),
        operation=NS(context=NS(context=NS(axes=())))) for e in ops)
    root=NS(node_id='root',kind='role_loop',loop_ref='k',children=())
    plan=NS(scope_id='scope',rounds=(NS(minimum=0,extent=4,activation='active',source_variable='k',
        role_ref='r',loop_ref='k'),),events=events,prepared=NS(root=root),flips=())
    members=tuple(NS(event_ref=e,coordinates=(Series(i,2,2),)) for i,e in enumerate(ops))
    candidate=NS(families=(NS(loop_ref='k',members=members,dense_domain=True),))
    work=NS(status='complete',events=tuple(NS(event_ref=e,ownership='local',total_quantities=(q(v*2),))
        for e,v in (('even',10.),('odd',20.))))
    relations=(MappedRelation('even','done','odd','start','k','k',Series(0,2,2),Series(1,2,2),'data'),
               MappedRelation('odd','done','even','start','k','k',Series(1,0,1),Series(2,0,1),'data'))
    projected=tuple(project_relation(r,{'k':CoordinateMap('k','scope')},relation_ref=str(i))
                    for i,r in enumerate(relations))
    with patch('tilesight_for_tilelang.semantics.ws_projection.periodic.bind_event_operations',return_value=ops), \
         patch('tilesight_for_tilelang.semantics.ws_projection.dispatch.selector_events',return_value=()):
        out=project_periodic(plan,candidate,projected,work,None,None)
    assert not out.requirements
    assert out.trip_count==4 and len(out.pipeline.operations)==1
    assert out.operations[0].quantities[0].value==15.
    assert out.pipeline.dependencies[0].distance==1
    assert len(out.pipeline.dependencies)==1
    assert len(out.mapping)==2
    assert out.template_projection.status=='complete'
    assert out.work_projection.status=='complete'
    assert out.relation_projection.status=='complete'
    assert out.assembly_projection.status=='complete'
    assert len(out.template_projection.dispositions)==2
    assert len(out.relation_projection.relations)==2
