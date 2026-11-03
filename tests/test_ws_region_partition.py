"""C-only conversion preserves source work and paired boundary relationships."""
from types import SimpleNamespace as NS

from tilesight_for_tilelang.semantics.model_facts import Operation,Quantity
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.series import Series
from tilesight_for_tilelang.semantics.ws_projection.coordinates import CoordinateDomain,ProjectedRelation
from tilesight_for_tilelang.semantics.ws_projection.templates import FamilyMember,EventFamily
from tilesight_for_tilelang.semantics.ws_projection.work import EventWork
from tilesight_for_tilelang.semantics.ws_projection.regions import index_parts,paired_parts,partition_regions


def test_large_loop_is_cut_in_constant_number_of_records():
    assert index_parts(Series(0,1,10**12),1,10**12-2)==(
        ('pre',Series(0,1,1)),('body',Series(1,1,10**12-2)),('post',Series(10**12-1,1,1)))


def test_pairs_are_cut_at_the_same_index_not_independently():
    assert tuple(paired_parts(Series(0,1,4),Series(1,1,4),1,3))==(
        ('pre','body',Series(0,1,1),Series(1,1,1)),
        ('body','body',Series(1,1,2),Series(2,1,2)),
        ('body','post',Series(3,1,1),Series(4,1,1)))


def test_broadcast_one_time_source_remains_once_across_body_and_drain():
    rows=tuple(paired_parts(Series(0,0,4),Series(1,1,4),1,3,left_once='pre'))
    assert rows==(('pre','body',Series(0,0,3),Series(1,1,3)),
                  ('pre','post',Series(0,0,1),Series(4,1,1)))


def fixture():
    records=(('producer',0,4,'k'),('consumer',1,3,'j'),
             ('initialize',0,1,None),('peeled',0,1,None),('drain',0,1,None),('normalize',0,1,None))
    ops,work,families={},{},[]
    for identity,first,count,loop in records:
        coords=(Series(first,1 if loop else 0,count),)
        q=Quantity('flops','flops',10.,'collective_invocation')
        total=Quantity('flops','flops',10.*count,'collective_invocation')
        ops[identity]=Operation(identity,identity,identity,'scalar','add','float32',(q,))
        work[identity]=EventWork(identity,identity,identity,loop,coords,'resolved','local',count,
                                 (1,1),(q,),(total,),(1,1))
        member=FamilyMember(identity,identity,loop,coords,'resolved',None)
        families.append(EventFamily(identity,identity,identity,loop,'collective',(),
                                     'local',(member,),True,(),'checked'))
    return NS(flips=()),NS(families=tuple(families)),ops,work,dict(
        initialize='pre',peeled='pre',drain='post',normalize='post')


def relation(a,b,ac,bc,a_once=False,b_once=False):
    def d(s,once):return CoordinateDomain(None if once else 'k',None if once else 'ws',
        'one_time_event' if once else 'logical_round',s,'one_time' if once else 'recurrent')
    return ProjectedRelation(a+'->'+b,a,'done',b,'start',d(ac,a_once),d(bc,b_once),
                             'boundary' if a_once or b_once else 'periodic',None,'data',
                             provenance=(('original',0,('RAW',)),))


def test_producer_first_load_is_pre_and_peeled_drained_work_is_not_averaged():
    plan,candidate,ops,work,places=fixture()
    relations=(relation('producer','consumer',Series(0,1,3),Series(1,1,3)),
               relation('producer','drain',Series(3,0,1),Series(0,0,1),b_once=True))
    out=partition_regions(plan,candidate,relations,ops,work,places,1,3)
    assert not out.issues
    assert out.work['producer:region:pre'].total_quantities[0].value==10
    assert out.work['producer:region:body'].total_quantities[0].value==30
    assert out.work['consumer:region:body'].total_quantities[0].value==30
    for identity,part in places.items():
        assert out.placements[identity+':region:'+part]==part
        assert out.work[identity+':region:'+part].occurrence_count==1
        assert out.work[identity+':region:'+part].total_quantities[0].value==10
    assert sum(w.total_quantities[0].value for w in out.work.values())==sum(
        w.total_quantities[0].value for w in work.values())
    first,body,last=out.relations
    assert (first.source,first.target)==('producer:region:pre','consumer:region:body')
    assert body.distance==1 and body.source_domain.coordinates==Series(1,1,2)
    assert (last.source,last.target)==('producer:region:body','drain:region:post')
    assert all(r.provenance==relations[0].provenance for r in out.relations)


def test_reversed_region_edge_survives_for_common_converter_to_report():
    plan,candidate,ops,work,places=fixture()
    r=relation('consumer','peeled',Series(1,0,1),Series(0,0,1),b_once=True)
    out=partition_regions(plan,candidate,(r,),ops,work,places,1,3)
    assert not out.issues
    assert (out.relations[0].source,out.relations[0].target)==(
        'consumer:region:body','peeled:region:pre')


def test_larger_boundary_is_diagnostic_not_silently_collapsed():
    plan,candidate,ops,work,places=fixture()
    out=partition_regions(plan,candidate,(),ops,work,places,2,2)
    assert ('producer','pre','boundary_repetition_pending') in out.issues


def test_common_role_condition_is_before_its_own_participant_loop():
    from tilesight_for_tilelang.semantics.ws_projection.periodic import event_placements
    def node(i,kind='operation',loop=None,children=()):
        return NS(node_id=i,kind=kind,loop_ref=loop,children=children)
    root=node('root',children=(('producer',node('p_loop','role_loop','p')),
        ('condition',node('cmp')),('setup',node('setup')),
        ('consumer',node('c_loop','role_loop','c')),('final',node('final'))))
    def event(i,role,lo,hi):
        return NS(event_id=i,role_ref=role,source=NS(node_ref=i),
            participants=NS(frame=('tx',),box=NS(bounds=((lo,hi),))))
    plan=NS(prepared=NS(root=root),rounds=(NS(role_ref='p',loop_ref='p'),NS(role_ref='c',loop_ref='c')),
        events=(event('p_loop','p',256,288),event('cmp',None,0,32),
                event('setup','c',0,128),event('c_loop','c',0,128),event('final',None,0,32)))
    places=event_placements(plan)
    assert places['cmp']=='pre' and places['setup']=='pre' and places['final']=='post'
