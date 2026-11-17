"""Inner projection preserves source facts, work totals and main recurrence."""
from collections import defaultdict
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind
from tilesight_for_tilelang.frontend.contracts import payload
from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
from tilesight_for_tilelang.frontend.dependency.inner_loops import work_quantities, allocation

pytestmark = needs_tilelang


def fixture(count, *, outer=3, nested=False):
    _, t = api()
    k, j, h = [t.Var(x, 'int32') for x in ('k', 'j', 'h')]
    a = t.decl_buffer((max(count + 2, 2),), 'int32', scope='local', name='a')
    b = t.decl_buffer((1,), 'int32', scope='local', name='b')
    body = t.SeqStmt([t.BufferStore(a, j, [j]), t.BufferStore(b, a[j], [0])])
    if nested:
        body = t.For(h, 0, 2, t.ForKind.SERIAL, body)
    body = t.For(j, 2, count, t.ForKind.SERIAL, body)
    return bind(t.For(k, 0, outer, t.ForKind.SERIAL, body,
                     annotations={'tl_pipelined_num_stages': 2}))


@pytest.mark.parametrize('mode,count,reps', [('full',17,17),('cap16',17,16),
                                           ('cap16',64,16),('cap16',16,16),('cap16',0,0)])
def test_modes_conserve_work_and_do_not_bind_representatives_as_addresses(mode,count,reps):
    m = fixture(count);before = payload(m)
    result = analyze_dependencies(m, inner_loop_mode=mode)
    assert payload(m) == before
    region = next(r for r in result.dependency_plan.regions.values() if r.kind == 'pipeline')
    assert not region.requirements
    stores = [e for e in region.events.values() if m.operations[e.operation_ref].semantics['opcode']=='buffer_store']
    assert len(stores) == 2 * reps
    totals = defaultdict(float)
    for event in region.events.values():
        item = event.inner_iterations[0]
        assert item['extent'] == count and item['representative_count'] == reps
        if count > reps:
            assert item['actual_value'] is None and item['axis_id'] not in event.bindings
            assert allocation(event.inner_iterations)['aggregate_share'] == (1,16)
        else:
            assert event.bindings[item['axis_id']] == 2 + item['representative_index']
        for ref, value in work_quantities(m,event).items():
            assert value.state == 'known'
            totals[ref] += float(value.value)
    for ref, value in totals.items():
        assert value == pytest.approx(float(m.work_profiles[ref]['total'].value))
    assert int(region.axis['extent'].value) == 3
    if count:
        assert any(e.distance == 1 for e in region.constraints)
        assert any('RAW' in e.reasons for e in region.constraints)


def test_nested_scales_do_not_apply_to_outer_only_operations():
    m=fixture(64,nested=True)
    r=next(iter(analyze_dependencies(m).dependency_plan.regions.values()))
    assert not r.requirements
    events=list(r.events.values())
    assert events and all(len(e.inner_iterations)==2 for e in events)
    assert all(all(k not in e.bindings for k in allocation(e.inner_iterations)['aggregate_axis_ids']) for e in events)
    totals=defaultdict(float)
    for e in events:
        for ref,value in work_quantities(m,e).items():totals[ref]+=float(value.value)
    for ref,total in totals.items():assert total==pytest.approx(float(m.work_profiles[ref]['total'].value))


def test_outer_only_work_is_not_multiplied_by_inner_repetitions():
    _,t=api();k,j=t.Var('k','int32'),t.Var('j','int32')
    a=t.decl_buffer((1,),'int32',scope='local',name='a')
    b=t.decl_buffer((1,),'int32',scope='local',name='b')
    body=t.SeqStmt([t.BufferStore(a,1,[0]),t.For(j,0,64,t.ForKind.SERIAL,t.BufferStore(b,2,[0]))])
    m=bind(t.For(k,0,3,t.ForKind.SERIAL,body,annotations={'tl_pipelined_num_stages':2}))
    r=next(iter(analyze_dependencies(m).dependency_plan.regions.values()))
    outer=[e for e in r.events.values() if not e.inner_iterations and e.work_profile_refs]
    assert len(outer)==1
    costs=work_quantities(m,outer[0])
    assert costs and all(float(v.value)==float(m.work_profiles[ref]['total'].value) for ref,v in costs.items())


def test_correlated_nested_extent_uses_profile_sum_not_rectangular_maximum_cost():
    _,t=api();k,j,h=[t.Var(n,'int32') for n in ('k','j','h')]
    a=t.decl_buffer((1,),'int32',scope='local')
    body=t.For(j,0,32,t.ForKind.SERIAL,t.For(h,0,j%2+1,t.ForKind.SERIAL,t.BufferStore(a,1,[0])))
    m=bind(t.For(k,0,2,t.ForKind.SERIAL,body,annotations={'tl_pipelined_num_stages':2}))
    r=next(iter(analyze_dependencies(m).dependency_plan.regions.values()))
    assert not r.requirements
    stores=[e for e in r.events.values() if m.operations[e.operation_ref].semantics['opcode']=='buffer_store']
    assert len(stores)==32
    total=sum(float(next(iter(work_quantities(m,e).values())).value) for e in stores)
    assert total==2 * 48 * 4


@pytest.mark.parametrize('mode,reps',[('cap16',16),('full',64)])
def test_ws_inner_serial_uses_same_contract_and_keeps_barrier_counts(mode,reps):
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.dependency.inner_loops import attach
    tvm,t=api();tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    bar=t.decl_buffer((4,),'uint64',name='bar',scope='shared.barrier')
    buf=t.decl_buffer((2,),'int32',name='data',scope='shared')
    out=t.decl_buffer((1,),'int32',name='out',scope='local')
    k,j,h=[t.Var(n,'int32') for n in ('k','j','h')]
    arrive=lambda x:t.Evaluate(intrin(t,'handle','tirx.ptx_arrive_barrier',bar[x]))
    wait=lambda x,p:t.Evaluate(intrin(t,'handle','tl.mbarrier_wait_parity',bar[x],p))
    producer=t.For(k,0,8,t.ForKind.SERIAL,t.SeqStmt([
        wait(k%2+2,(k//2%2)^1),t.BufferStore(buf,k,[k%2]),arrive(k%2)]))
    consumer=t.For(j,0,8,t.ForKind.SERIAL,t.SeqStmt([wait(j%2,j//2%2),
        t.For(h,0,64,t.ForKind.SERIAL,t.BufferStore(out,buf[j%2],[0])),arrive(j%2+2)]))
    scope=t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,t.IfThenElse(tx<128,producer,consumer))
    m=bind(t.AttrStmt(iv,'thread_extent',256,scope))
    storage=next(v for v in m.storages.values() if v['name']=='bar')
    m.nodes[m.root_ref].attributes['barrier_initialization']=((storage['symbol_ref'],(128,)*4),)
    before=payload(m)
    p=next(iter(analyze_dependencies(m,inner_loop_mode=mode).dependency_plan.preparations.values()))
    assert payload(m)==before
    assert not p.protocol_analysis['requirements'] and not p.graph_analysis['requirements']
    assert {r['distance'] for r in p.protocol_analysis['relations']}=={0,2}
    grouped=defaultdict(list)
    for v in p.graph_analysis['domains'].values():
        if v.get('inner_iterations'):grouped[v['source_event_ref']].append(v)
    assert grouped and all(len(v)==reps for v in grouped.values())
    for source,views in grouped.items():
        total=defaultdict(float)
        for view in views:
            e=attach(p.events[source],view['inner_iterations'])
            for ref,v in work_quantities(m,e).items():total[ref]+=float(v.value)
        for ref,v in total.items():assert v==pytest.approx(float(m.work_profiles[ref]['total'].value))


def test_full_budget_is_reported_without_silent_cap16_switch():
    m=fixture(64)
    r=next(iter(analyze_dependencies(m,inner_loop_mode='full',inner_instance_budget=8).dependency_plan.regions.values()))
    assert any(x['code']=='inner_loop_instance_budget' for x in r.requirements)
    assert all(x['mode']=='full' for e in r.events.values() for x in e.inner_iterations)


def test_large_cap16_is_bounded_by_representatives_not_source_trip_count():
    m=fixture(100000,outer=2)
    r=next(iter(analyze_dependencies(m).dependency_plan.regions.values()))
    assert not r.requirements
    assert len(r.events)<100
    assert {x['representative_count'] for e in r.events.values() for x in e.inner_iterations}=={16}


def test_compressed_coordinates_are_independent_for_overlap_proofs():
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    _,t=api();k,j=t.Var('k','int32'),t.Var('j','int32')
    a=t.decl_buffer((65,),'int32',scope='local');b=t.decl_buffer((1,),'int32',scope='local')
    body=t.For(j,0,64,t.ForKind.SERIAL,t.SeqStmt([
        t.BufferStore(a,1,[j]),t.BufferStore(b,a[j+1],[0])]))
    m=bind(t.For(k,0,2,t.ForKind.SERIAL,body,annotations={'tl_pipelined_num_stages':2}))
    r=next(iter(analyze_dependencies(m).dependency_plan.regions.values()))
    writes=[x for e in r.events.values() for x in e.accesses if x.mode=='write' and str(x.offsets[0])=='j']
    reads=[x for e in r.events.values() for x in e.accesses if x.mode=='read' and x.storage_ref==writes[0].storage_ref]
    assert writes and reads
    assert Facts(m).compare(writes[-1],reads[0],r.events)[0]!='disjoint'


def test_outer_serial_loop_stays_a_structure_node():
    _,t=api();i,j=t.Var('i','int32'),t.Var('j','int32')
    a=t.decl_buffer((1,),'int32',scope='local')
    m=bind(t.For(i,0,64,t.ForKind.SERIAL,t.For(j,0,4,t.ForKind.SERIAL,t.BufferStore(a,1,[0]))))
    p=analyze_dependencies(m).dependency_plan
    assert p.structure['kind']=='serial_loop'
    assert all(not e.inner_iterations for r in p.regions.values() for e in r.events.values())
