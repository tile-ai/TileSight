"""Regional dependency contracts, independent of ordinary/WS input adapters."""
from dataclasses import replace
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind
from tilesight_for_tilelang.frontend.contracts import Fact
from tilesight_for_tilelang.frontend.dependency.contracts import Access, Region, Edges, OrderEvidence
from tilesight_for_tilelang.frontend.dependency.facts import Facts
from tilesight_for_tilelang.frontend.dependency.solve import Memory
from tilesight_for_tilelang.frontend.dependency.memory_closure import close_memory

pytestmark = needs_tilelang


def fixture(count=256, scope='local'):
    _, t = api()
    k = t.Var('k', 'int32')
    a = t.decl_buffer((4096,), 'int32', name='a', scope=scope)
    m = bind(t.For(k, 0, count, t.ForKind.SERIAL, t.BufferStore(a, 1, [0])))
    f = Facts(m)
    op = next(o for o in m.operations.values() if o.semantics['opcode']=='buffer_store')
    template = f.event(op.instance_id, {}, '')
    axis = next(x for x in m.contexts[template.context_ref].axes if x['kind']=='temporal_loop')
    r = Region('test', 'pipeline', m.root_ref, 'contract_test', axis)
    edges = Edges(); memory = Memory(f,r,edges)
    def access(name, mode, offset=0, size=1, actor=None):
        p = template.participants
        if actor is not None:
            p = Fact.known(dict(p.value, frame=('test-thread',), exact_points=((actor,),), full_cta_when_active=False))
        e = replace(template, event_id=name, participants=p, accesses=())
        r.events[name] = e
        a = replace(template.accesses[0], event_ref=name, access_id=name+'/access', mode=mode,
            offsets=(t.IntImm('int32',offset) if isinstance(offset,int) else offset,), extents=(t.IntImm('int32',size),))
        e.accesses=(a,)
        return a
    return f,r,edges,memory,access,k


def intervals(f, r, accesses):
    return [(a.event_ref, f.regions.project(a,r.events[a.event_ref]).dimensions[0].start.constant,
             f.regions.project(a,r.events[a.event_ref]).dimensions[0].extent) for a in accesses]


def test_partial_write_splits_state_but_preserves_source_identity():
    f,r,edges,m,make,_=fixture()
    for a in (make('W1','write',0,8),make('W2','write',0,4),make('R','read',0,8)):
        m.consumes(a)
    assert intervals(f,r,m.writes)==[('W1',4,4),('W2',0,4)]
    assert not m.incoming
    assert {(e.source,e.target) for e in edges.snapshot() if 'RAW' in e.reasons}=={('W1','R'),('W2','R')}
    assert m.writes[0].access_id=='W1/access'


def test_multiple_writes_collectively_cover_read():
    f,r,_,m,make,_=fixture()
    for a in (make('W1','write',0,4),make('W2','write',4,4),make('R','read',0,8)):
        m.consumes(a)
    assert not m.incoming
    assert intervals(f,r,m.first_writes)==[('W1',0,4),('W2',4,4)]


def test_read_input_and_war_keep_only_uncovered_regions():
    f,r,edges,m,make,_=fixture()
    for a in (make('W','write',2,4),make('R','read',0,8),make('W1','write',0,4),make('W2','write',0,4),make('W3','write',4,4)):
        m.consumes(a)
    assert intervals(f,r,m.incoming)==[('R',0,2),('R',6,2)]
    assert {(e.source,e.target) for e in edges.snapshot() if 'WAR' in e.reasons}=={('R','W1'),('R','W3')}
    assert not m.reads


@pytest.mark.parametrize('distance', [2,128])
def test_symbolic_distance_not_limited_by_search_rounds(distance):
    f,r,edges,m,make,k=fixture()
    m.consumes(make('W','write',k));m.consumes(make('R','read',k-distance))
    close_memory(f,r,m,edges,256)
    assert {(e.source,e.target,e.distance) for e in edges.snapshot() if 'RAW' in e.reasons}=={('W','R',distance)}
    assert not r.requirements
    assert r.boundary['cross_round']['pieces_examined'] < 10


def test_broad_read_requeries_same_writer_at_multiple_distances():
    f,r,edges,m,make,k=fixture()
    m.consumes(make('W','write',k));m.consumes(make('R','read',k-2,2))
    close_memory(f,r,m,edges,256)
    assert {(e.source,e.target,e.distance) for e in edges.snapshot() if 'RAW' in e.reasons}=={('W','R',1),('W','R',2)}


def test_read_only_storage_has_no_candidate_not_budget_failure():
    f,r,edges,m,make,k=fixture()
    m.consumes(make('R','read',k))
    close_memory(f,r,m,edges,256)
    assert not edges.snapshot() and not r.requirements
    assert all(x['status']=='no_candidate' for x in r.boundary['cross_round']['remaining'])


def test_ordinal_distance_accounts_for_nonunit_loop_step():
    f,r,edges,m,make,k=fixture()
    r.axis=dict(r.axis,step=2)
    for ref, context in list(f.m.contexts.items()):
        f.m.contexts[ref]=replace(context, axes=tuple(r.axis if x['axis_id']==r.axis['axis_id'] else x for x in context.axes))
    m.consumes(make('W','write',k));m.consumes(make('R','read',k-4))
    close_memory(f,r,m,edges,256)
    assert {(e.source,e.target,e.distance) for e in edges.snapshot() if 'RAW' in e.reasons}=={('W','R',2)}


@pytest.mark.parametrize('protocol', [False,True])
def test_ws_ring_uses_established_handoffs_not_actor_visit_order(protocol):
    f,r,edges,m,make,k=fixture(scope='shared')
    p=make('copy','write',k%3,actor=0)
    c=make('gemm','read',k%3,actor=1)
    if protocol:
        # This is the solved protocol input, not an invented address-based
        # ordering: ready pairs equal logical rounds, free permits reuse +3.
        r.order_evidence=(OrderEvidence('copy','gemm',0,(0,256),'ready-generation',True),
                          OrderEvidence('gemm','copy',3,(0,253),'free-generation',True))
    m.consumes(p);m.consumes(c)
    close_memory(f,r,m,edges,256)
    data={(e.source,e.target,e.distance) for e in edges.snapshot()}
    assert (('copy','gemm',0) in data)==protocol
    assert (('gemm','copy',3) in data)==protocol
    assert ('gemm','copy',1) not in data
    if protocol:
        assert not m.incoming and not r.requirements
    else:
        assert m.incoming and any(x['code']=='cross_actor_order_unresolved' for x in r.requirements)


def test_protocol_proof_for_only_first_round_does_not_cover_whole_cycle():
    f,r,edges,m,make,k=fixture(scope='shared')
    p=make('copy','write',k%3,actor=0);c=make('gemm','read',k%3,actor=1)
    r.order_evidence=(OrderEvidence('copy','gemm',0,(0,1),'first-generation',True),)
    m.consumes(p);m.consumes(c)
    assert m.incoming
    assert not any('RAW' in e.reasons for e in edges.snapshot())


def test_nonunit_axis_does_not_prove_narrowing_cast_safe():
    f,r,_,_,make,k=fixture()
    for ref, context in list(f.m.contexts.items()):
        f.m.contexts[ref]=replace(context, axes=tuple(dict(x,step=2) if x['axis_id']==r.axis['axis_id'] else x for x in context.axes))
    a=make('W','write',f.t.Cast('uint8',k))
    geometry=f.regions.project(a,r.events[a.event_ref])
    assert 'coordinate_overflow_unproven' in geometry.dimensions[0].reasons


@pytest.mark.parametrize('strides,expected', [((1,1),'unknown'),((2,1),'empty'),((4,1),'empty')])
def test_view_identity_requires_injective_layout(strides,expected):
    f,r,_,_,make,_=fixture()
    a=make('W','write');b=make('R','read')
    c=lambda x:f.t.IntImm('int32',x)
    f.m.views[a.view_ref]=dict(f.m.views[a.view_ref],shape=(c(2),c(2)),strides=tuple(c(x) for x in strides))
    a=replace(a,offsets=(c(0),c(1)),extents=(c(1),c(1)))
    b=replace(b,offsets=(c(1),c(0)),extents=(c(1),c(1)))
    assert f.regions.intersect(a,b,r.events).status==expected


def test_publication_cannot_escape_barrier_participants():
    f,r,_,m,make,_=fixture(scope='shared')
    w=make('W','write',actor=0);read=make('R','read',actor=1);make('barrier','read',actor=0)
    for name,points in [('W',((0,),(1,))),('barrier',((0,),(1,))),('R',((1,),(2,)))]:
        event=r.events[name]
        event.participants=Fact.known(dict(event.participants.value,exact_points=points))
    m.consumes(w);m.published['W']='barrier';m.consumes(read)
    assert m.incoming and m.incoming[0].event_ref=='R'


@pytest.mark.parametrize('coefficient,dense', [(1,True),(2,False)])
def test_logical_footprint_distinguishes_dense_image_from_bound(coefficient,dense):
    f,r,_,m,make,k=fixture(count=8)
    for ref, context in list(f.m.contexts.items()):
        f.m.contexts[ref]=replace(context,axes=tuple(dict(x,kind='logical_element') if x['axis_id']==r.axis['axis_id'] else x for x in context.axes))
    w=make('W','write',coefficient*k);read=make('R','read',0,8 if dense else 15)
    m.consumes(w);m.consumes(read)
    assert bool(m.incoming)==(not dense)


def test_finite_domain_does_not_emit_impossible_distance():
    f,r,edges,m,make,k=fixture(count=8)
    m.consumes(make('W','write',k));m.consumes(make('R','read',k-8))
    close_memory(f,r,m,edges,8)
    assert not any(e.distance for e in edges.snapshot())
    assert m.incoming


def test_fragment_budget_keeps_unprocessed_residual():
    f,r,_,m,make,k=fixture()
    m.consumes(make('W','write',k));m.consumes(make('R','read',k-8,8))
    close_memory(f,r,m,Edges(),256,piece_budget=2)
    assert any(x['code']=='recurrence_piece_budget' for x in r.requirements)
    assert any(x['status']=='unresolved' and x['reason']=='recurrence_piece_budget'
               for x in r.boundary['cross_round']['remaining'])


@pytest.mark.parametrize('slots', [2,3])
def test_unknown_retained_dimension_preserves_slot_distance(slots):
    f,r,edges,m,make,k=fixture(count=12,scope='shared')
    i=f.t.Var('i','int32')
    w=make('W','write',k%slots)
    f.m.views[w.view_ref]=dict(f.m.views[w.view_ref],shape=(f.t.IntImm('int32',slots),f.t.IntImm('int32',16)),strides=())
    w=replace(w,offsets=(k%slots,i),extents=(f.t.IntImm('int32',1),)*2,exact=False)
    m.writes=[w];m.first_writes=[w]
    candidate=f.regions.candidates(w,w,r.events,r.axis,12)
    assert candidate.status=='unresolved' and candidate.family.first==slots
    close_memory(f,r,m,edges,12)
    assert {e.distance for e in edges.snapshot()}=={slots}
    assert all('minimum_possible_distance' in e.assumptions for e in edges.snapshot())
    assert not r.requirements and m.writes==[w]


@pytest.mark.parametrize('scaled_modulo,extent', [(False,8),(True,4)])
def test_scaled_modular_local_coordinates_prove_no_cross_round_alias(scaled_modulo,extent):
    f,r,edges,m,make,k=fixture(count=extent)
    outer=f.t.Var('outer','int32')
    f.m.symbol_objects['outer']=outer
    extra=dict(axis_id='outer',kind='temporal_loop',lower=Fact.known(f.t.IntImm('int32',0)),
               extent=Fact.known(f.t.IntImm('int32',16)),step=1)
    for ref,context in list(f.m.contexts.items()):
        f.m.contexts[ref]=replace(context,axes=(extra,*context.axes))
    address=(outer+k)%4*8 if scaled_modulo else outer%4*8+k
    w=make('W','write',address);read=make('R','read',address)
    for event in r.events.values():
        event.participants=Fact.known(dict(event.participants.value,frame=('unknown-thread',),
            exact_membership_when_active=False,full_cta_when_active=False))
    # Deliberately uncertain actors must not matter once address disjointness
    # across distinct iterations has been established.
    assert f.regions.candidates(w,read,r.events,r.axis,extent).status=='empty'
    m.incoming=[read];m.first_writes=[w];m.writes=[w];m.reads=[read]
    close_memory(f,r,m,edges,extent)
    assert not r.requirements and not edges.snapshot()


def test_native_negative_proof_does_not_hide_modular_reuse():
    f,r,_,_,make,k=fixture(count=8)
    w=make('W','write',k%4*8);read=make('R','read',k%4*8)
    assert not f.regions.native_disjoint(w,read,r.events,r.axis,8)


@pytest.mark.parametrize('count,narrow', [(5,False),(257,True)])
def test_native_negative_proof_cannot_bypass_finite_width_safety(count,narrow):
    f,r,_,_,make,k=fixture(count=count)
    address=f.t.Cast('uint8',k) if narrow else k*1073741824
    w=make('W','write',address);read=make('R','read',address)
    assert 'coordinate_overflow_unproven' in f.regions.project(w,r.events['W']).dimensions[0].reasons
    assert not f.regions.native_disjoint(w,read,r.events,r.axis,count)
    assert f.regions.candidates(w,read,r.events,r.axis,count).status!='empty'


@pytest.mark.parametrize('inner_axis', [False,True])
def test_native_negative_proof_cannot_cancel_unproved_invariant(inner_axis):
    f,r,_,_,make,k=fixture(count=8)
    state=f.t.Var('state','int32')
    if inner_axis:
        f.m.symbol_objects['state']=state
        inner=dict(axis_id='state',kind='temporal_loop',lower=Fact.known(f.t.IntImm('int32',0)),
                   extent=Fact.known(f.t.IntImm('int32',8)),step=1)
        for ref,context in list(f.m.contexts.items()):
            f.m.contexts[ref]=replace(context,axes=(*context.axes,inner))
    # Different state values can make adjacent rounds alias. The old stride-8
    # fixture was disjoint even for independent states (different residues).
    address=state%4+k
    w=make('W','write',address);read=make('R','read',address)
    assert not f.regions.native_disjoint(w,read,r.events,r.axis,8)


@pytest.mark.parametrize('left,right,expected', [(0,4,True),(0,1,False),(1,0,False)])
def test_vector_address_proof_checks_all_lane_pairs(left,right,expected):
    f,r,_,_,make,_=fixture()
    w=make('W','write',f.t.Ramp(left,1,2))
    read=make('R','read',f.t.Ramp(right,1,2))
    assert f.regions.dimension_disjoint(w,read,r.events,()) is expected


def test_vector_broadcast_and_negative_stride_proof():
    f,r,_,_,make,_=fixture()
    w=make('W','write',f.t.Ramp(5,-1,2))
    read=make('R','read',f.t.Broadcast(f.t.IntImm('int32',0),2))
    assert f.regions.dimension_disjoint(w,read,r.events,())
    read=replace(read,offsets=(f.t.Broadcast(f.t.IntImm('int32',4),2),))
    assert not f.regions.dimension_disjoint(w,read,r.events,())


def test_unknown_vector_address_preserves_possible_overlap():
    f,r,edges,m,make,_=fixture()
    w=make('W','write',f.t.Var('address','int32x2'))
    read=make('R','read',0)
    m.consumes(w);m.consumes(read)
    assert any('RAW' in e.reasons for e in edges.snapshot())


def test_vector_ramp_wrapping_cannot_prove_disjointness():
    f,r,_,_,make,_=fixture()
    w=make('W','write',f.t.Ramp(f.t.IntImm('uint8',255),f.t.IntImm('uint8',1),2))
    read=make('R','read',0)
    assert not f.regions.dimension_disjoint(w,read,r.events,())


def test_vector_hull_cannot_wrap_its_widened_endpoint_arithmetic():
    f,r,_,_,make,_=fixture()
    w=make('W','write',f.t.Ramp(f.t.IntImm('int64',(1<<63)-1),f.t.IntImm('int64',1),2))
    read=make('R','read',f.t.IntImm('int64',-(1<<63)))
    assert not f.regions.dimension_disjoint(w,read,r.events,())
