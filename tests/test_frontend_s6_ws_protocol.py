"""WS protocol generations: credits, transactions and ordinal boundaries."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind
from test_frontend_call_effects import intrin
from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
from tilesight_for_tilelang.frontend.contracts import payload

pytestmark=needs_tilelang


def test_task_dependent_inner_extent_preserves_exact_protocol_membership():
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.ws.prepare import prepare
    from tilesight_for_tilelang.frontend.dependency.ws.normalize import normalize
    from tilesight_for_tilelang.frontend.dependency.ws.ledger import analyze
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    bar = t.decl_buffer((1,), 'uint64', name='bar', scope='shared.barrier')
    def role(name):
        w, k = t.Var(name+'_task', 'int32'), t.Var(name+'_inner', 'int32')
        return t.For(w, 0, 8, t.ForKind.SERIAL,
            t.For(k, 0, w+1, t.ForKind.SERIAL,
                t.IfThenElse(k == 0, t.SeqStmt([
                    t.Evaluate(intrin(t, 'handle', 'tirx.ptx_arrive_barrier', bar[0])),
                    t.Evaluate(intrin(t, 'handle', 'tl.mbarrier_wait_parity', bar[0], w%2))]), None)))
    scope = t.AttrStmt(tvm.runtime.convert([128,128]), 'kWarpSpecializationScope', 0,
                      t.IfThenElse(tx < 128, role('a'), role('b')))
    iv = t.IterVar(tvm.ir.Range(0,256), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = bind(t.AttrStmt(iv, 'thread_extent', 256, scope))
    storage = next(v for v in m.storages.values() if v['name'] == 'bar')
    m.nodes[m.root_ref].attributes['barrier_initialization'] = ((storage['symbol_ref'], (256,)),)
    facts = Facts(m)
    root = next(n for n in m.nodes.values() if n.ws_scope)
    prepared = prepare(facts, root, select_loops=False)
    normalized = normalize(facts, prepared)
    assert not normalized['requirements']
    assert all(r['inner_bindings'][0][1] == 0 for r in normalized['streams'])
    result = analyze(facts, prepared, normalized)
    assert not result['requirements']
    assert result['channels'][0]['exit_state']['next_generation'] == 8


@pytest.mark.parametrize('count',[8,8192])
def test_two_protocol_generations_per_round_preserve_source_order_and_phase(count):
    tvm,t=api();tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    bar=t.decl_buffer((1,),'uint64',name='bar',scope='shared.barrier')
    out=t.decl_buffer((16,),'int32',name='out',scope='local')
    def role(name):
        k=t.Var(name,'int32')
        return t.For(k,0,count,t.ForKind.SERIAL,t.SeqStmt([
            t.BufferStore(out,k,[k%16]),
            t.Evaluate(intrin(t,'handle','tirx.ptx_arrive_barrier',bar[0])),
            t.Evaluate(intrin(t,'handle','tl.mbarrier_wait_parity',bar[0],0)),
            t.Evaluate(intrin(t,'handle','tirx.ptx_arrive_barrier',bar[0])),
            t.Evaluate(intrin(t,'handle','tl.mbarrier_wait_parity',bar[0],1))]))
    scope=t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,
        t.IfThenElse(tx<128,role('a'),role('b')))
    m=bind(t.AttrStmt(iv,'thread_extent',256,scope))
    storage=next(v for v in m.storages.values() if v['name']=='bar')
    m.nodes[m.root_ref].attributes['barrier_initialization']=((storage['symbol_ref'],(256,)),)
    p=next(iter(analyze_dependencies(m).dependency_plan.preparations.values()))
    r=p.protocol_analysis
    assert not r['requirements']
    assert r['channels'][0]['exit_state']['next_generation']==2*count
    assert len(r['relations'])<=64
    assert len({(row['source'],row['target']) for row in r['relations']})==8
    assert sum(row['generations']['count'] for row in r['relations'])==8*count
    for row in r['relations']:
        assert row['distance']==0
        assert row['source_coordinates']['first']==row['target_coordinates']['first']
        if row['generations']['count']>1:
            assert row['source_coordinates']==row['target_coordinates']
            assert row['generations']['step']==2*row['source_coordinates']['step']


def ring(count=128,threshold=128,wait_lower=0,wrong_phase=False,inner_slots=False,tma=False,cp_async=False):
    tvm,t=api();tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    bar=t.decl_buffer((4,),'uint64',name='bar',scope='shared.barrier')
    k=t.Var('k','int32');j=t.Var('j','int32');s=t.Var('s','int32')
    arrive=lambda x:t.Evaluate(intrin(t,'handle','tirx.ptx_arrive_barrier',bar[x]))
    wait=lambda x,p:t.Evaluate(intrin(t,'handle','tl.mbarrier_wait_parity',bar[x],p))
    slot=s if inner_slots else k%2
    producer=[wait(slot+2,(k//2%2)^1)]
    params=()
    if tma:
        src=t.decl_buffer((16,),'float16',name='src')
        dst=t.decl_buffer((2,16),'float16',name='dst',scope='shared')
        addr=lambda x:intrin(t,'handle','tirx.address_of',x)
        producer.append(t.Evaluate(t.Call('handle',tvm.ir.Op.get('tl.tileop.tma_copy'),
            [addr(src[0]),addr(dst[slot,0])],annotations={'barrier':bar[slot],'emit_arrive':t.IntImm('int32',1)})))
        params=(src,)
    elif cp_async:
        src=t.decl_buffer((128,),'float32',name='src')
        dst=t.decl_buffer((128,),'float32',name='dst',scope='shared')
        ptr=lambda b,mask:intrin(t,'handle','tl.access_ptr',b[tx],1,mask)
        producer.extend([
            t.Evaluate(intrin(t,'void','tl.ptx_cp_async',ptr(dst,2),ptr(src,1),4)),
            t.Evaluate(intrin(t,'int32','tirx.ptx_commit_group')),
            t.Evaluate(intrin(t,'handle','tl.ptx_cp_async_barrier_noinc',bar[slot]))])
        params=(src,)
    else:producer.append(arrive(slot))
    body=t.SeqStmt(producer)
    if inner_slots:
        body=t.For(s,0,2,t.ForKind.SERIAL,t.IfThenElse(s==k%2,body,None))
    p=t.For(k,0,count,t.ForKind.SERIAL,body)
    c=t.For(j,wait_lower,count-wait_lower,t.ForKind.SERIAL,t.SeqStmt([
        wait(j%2,0 if wrong_phase else j//2%2),arrive(j%2+2)]))
    scope=t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,t.IfThenElse(tx<128,p,c))
    m=bind(t.AttrStmt(iv,'thread_extent',256,scope),params)
    ref,storage=next((r,v) for r,v in m.storages.items() if v['name']=='bar')
    m.nodes[m.root_ref].attributes['barrier_initialization']=((storage['symbol_ref'],(1 if tma else threshold,1 if tma else threshold,128,128)),)
    before=payload(m)
    result=analyze_dependencies(m)
    assert payload(m)==before
    prepared=next(iter(result.dependency_plan.preparations.values()))
    return prepared,prepared.protocol_analysis


@pytest.mark.parametrize('count',[128,8192])
def test_ring_closes_generations_and_reuses_slots_two_rounds_later(count):
    p,r=ring(count=count)
    assert not r['requirements']
    assert len(r['channels'])==4 and all(c['status']=='closed' for c in r['channels'])
    assert {x['distance'] for x in r['relations']}=={0,2}
    assert len(r['initial_waits'])==2
    assert len(r['streams'])<64
    assert not r['main_loop_expansion']
    assert len(r['coupled_loop_groups'])==1 and len(r['coupled_loop_groups'][0]['loop_refs'])==2
    assert len({e.operation_ref for e in p.events.values()})==len(p.events)


def test_inner_slot_dispatch_is_a_scalar_domain_proof_not_a_main_loop():
    p,r=ring(inner_slots=True)
    assert not r['requirements']
    assert {x['distance'] for x in r['relations']}=={0,2}
    inner={ref for ref,l in p.loops.items() if l['parent_loop_ref']}
    assert inner and not any(s['loop_ref'] in inner for s in r['streams'])


def test_tma_completion_and_arrival_are_both_retained():
    _,r=ring(tma=True)
    assert not r['requirements']
    assert any(x['reason']=='tma_transaction_complete' for x in r['relations'])
    assert any(x['reason']=='barrier_arrival' for x in r['relations'])
    assert {c['threshold'] for c in r['channels']}=={1,128}


def test_bad_credit_or_phase_cannot_release_wait():
    for args,code in [({'threshold':256},'ws_barrier_credit_mismatch'),
                      ({'wrong_phase':True},'ws_wait_phase_generation_mismatch')]:
        _,r=ring(**args)
        assert any(q['code']==code for q in r['requirements'])
        assert not any(x['slot']<2 for x in r['relations'])


def test_skip_initial_generations_demands_entry_evidence():
    _,r=ring(wait_lower=4)
    assert any(q['code']=='ws_wait_entry_epoch_unresolved' for q in r['requirements'])
    assert not any(x['slot']<2 for x in r['relations'])


def test_progression_intersection_and_union_match_finite_reference():
    import random
    from tilesight_for_tilelang.frontend.dependency.ws.series import intersection,lattice
    rng=random.Random(321)
    values=lambda r:set(range(r['first'],r['first']+r['step']*r['count'],r['step']))
    for _ in range(300):
        a,b=[dict(first=rng.randrange(-4,12),step=rng.randrange(1,9),count=rng.randrange(1,15)) for _ in range(2)]
        hit=intersection(a,b)
        assert (values(hit) if hit else set())==values(a)&values(b)
        merged=lattice([a,b])
        if merged:
            assert not values(a)&values(b)
            assert values(merged)==values(a)|values(b)


def test_generation_relations_match_every_ring_occurrence():
    _,r=ring(count=129)
    seen=set()
    for rel in r['relations']:
        a,b,g=rel['source_coordinates'],rel['target_coordinates'],rel['generations']
        for i in range(g['count']):
            k=a['first']+a['step']*i;j=b['first']+b['step']*i
            assert (k%2)==rel['slot']%2 and j%2==k%2
            assert 0<=k<129 and 0<=j<129
            assert j-k==(0 if rel['slot']<2 else 2)
            seen.add((rel['slot'],k,j))
    expected={(slot,k,k+(0 if slot<2 else 2)) for slot in range(4)
              for k in range(129) if k%2==slot%2 and k+(0 if slot<2 else 2)<129}
    assert seen==expected


def test_disjoint_contributors_close_each_generation_together():
    tvm,t=api();tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,384),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    bar=t.decl_buffer((1,),'uint64',name='bar',scope='shared.barrier')
    def loop(name,wait=False):
        k=t.Var(name,'int32')
        call=intrin(t,'handle','tl.mbarrier_wait_parity',bar[0],k%2) if wait else intrin(t,'handle','tirx.ptx_arrive_barrier',bar[0])
        return t.For(k,0,8,t.ForKind.SERIAL,t.Evaluate(call))
    roles=t.IfThenElse(tx<128,loop('a'),t.IfThenElse(tx<256,loop('b'),loop('c',True)))
    scope=t.AttrStmt(tvm.runtime.convert([128,128,128]),'kWarpSpecializationScope',0,roles)
    m=bind(t.AttrStmt(iv,'thread_extent',384,scope))
    storage=next(v for v in m.storages.values() if v['name']=='bar')
    m.nodes[m.root_ref].attributes['barrier_initialization']=((storage['symbol_ref'],(256,)),)
    p=next(iter(analyze_dependencies(m).dependency_plan.preparations.values()))
    r=p.protocol_analysis
    assert not r['requirements']
    assert len(r['channels'][0]['arrival_strands'])==2
    assert sum(x['generations']['count'] for x in r['relations'])==16
    assert len(r['coupled_loop_groups'][0]['loop_refs'])==3


def test_period_proof_rejects_source_integer_overflow():
    from tilesight_for_tilelang.frontend.dependency.ws.normalize import check_arithmetic,Pending
    from types import SimpleNamespace
    tvm,t=api();k=t.Var('k','int32');a=tvm.arith.Analyzer()
    a.bind(k,tvm.ir.Range(2**30,16))
    with pytest.raises(Pending,match='integer_overflow'):
        check_arithmetic(SimpleNamespace(t=t),a,(k*4)%3)


def test_bitwise_parity_proofs_keep_source_axis_symbolic():
    from types import SimpleNamespace
    from tilesight_for_tilelang.frontend.dependency.ws.normalize import simplify,period,integer
    tvm,t=api();q=t.Var('q','int64');k=t.Cast('int32',q)
    f=SimpleNamespace(t=t);a=tvm.arith.Analyzer();a.bind(q,tvm.ir.Range(0,8192))
    assert integer(simplify(f,a,(k*2)&1))==0
    assert integer(simplify(f,a,((k*4+8)&1)^1))==1
    assert period(f,k&1,q)==2
    assert period(f,(k&1)^1,q)==2
    assert integer(simplify(f,a,k&1)) is None
    for mask in (1,3,7):
        for value in range(-9,10):
            assert integer(simplify(f,a,t.IntImm('int32',value)&mask))==value&mask
    # Non-contiguous masks must not be rewritten as modulo mask+1.
    assert integer(simplify(f,a,k&5)) is None


def test_finite_activation_cuts_are_proved_without_unrolling():
    from types import SimpleNamespace
    from tilesight_for_tilelang.frontend.dependency.ws.normalize import activation_pieces,Pending
    tvm,t=api();k=t.Var('k','int32');unknown=t.Var('runtime','int32')
    facts=SimpleNamespace(t=t,q=SimpleNamespace(tvm=tvm))
    count=8192;span=dict(first=0,step=1,count=count)
    for guard,want in [(k==0,{0}),(k==count-1,{count-1}),
                       (t.And(k>=2,k<5),{2,3,4}), (t.Or(k==0,k==count-1),{0,count-1})]:
        work=[0];pieces=activation_pieces(facts,[guard],k,span,work,128)
        got={p['first']+i*p['step'] for p in pieces for i in range(p['count'])}
        assert got==want and work[0]<100
    # A numerical runtime condition must not be guessed from sample rounds.
    with pytest.raises(Pending,match='ws_protocol_activation_unresolved'):
        activation_pieces(facts,[unknown>0],k,span,[0],128)
    assert activation_pieces(facts,[t.const(False,'bool'),unknown>0],k,span,[0],128)==[]


def test_external_slot_zero_does_not_block_independent_slot_one():
    from test_frontend_s6_ws_inputs import fixture
    m,_=fixture()
    p=next(iter(analyze_dependencies(m).dependency_plan.preparations.values()))
    r=p.protocol_analysis
    assert r['external_boundary_inputs'][0]['physical_slot']==0
    assert next(c for c in r['channels'] if c['slot']==1)['status']=='closed',r['requirements']
    assert next(c for c in r['channels'] if c['slot']==0)['status']=='unresolved'


def ledger_fixture():
    from test_frontend_s6_ws_memory import ring as memory_ring
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.ws.normalize import normalize
    m,p,_=memory_ring();f=Facts(m)
    return f,p,normalize(f,p)


@pytest.mark.parametrize('phase,count,closed',[(1,1,True),(0,1,False),(1,2,False)])
def test_initialized_slot_wait_does_not_require_a_fictitious_arrival(phase,count,closed):
    from tilesight_for_tilelang.frontend.dependency.ws.ledger import analyze
    f,p,n=ledger_fixture()
    row=next(r for r in n['streams'] if r['action']=='wait' and r['slot']==0)
    n['streams']=(dict(row,phase=phase,count=count),)
    n['pending_effects']=()
    result=analyze(f,p,n)
    assert (result['channels'][0]['status']=='closed') is closed
    assert not result['relations']
    if closed:
        assert result['channels'][0]['exit_state']['next_generation']==0
        assert len(result['initial_waits'])==1 and result['initial_waits'][0]['generation']==-1
    else:
        assert result['requirements']


def test_report_records_do_not_control_generation_admission():
    from tilesight_for_tilelang.frontend.dependency.ws.ledger import analyze
    f,p,n=ledger_fixture();before=analyze(f,p,n)
    n['requirements'].append(dict(code='unrelated_report_record',owner=p.source_node_ref))
    after=analyze(f,p,n)
    assert before['relations']==after['relations']
    assert all(c['status']=='closed' for c in after['channels'])


def test_pending_arrival_is_local_to_its_resource_not_report_status():
    from tilesight_for_tilelang.frontend.dependency.ws.ledger import analyze
    f,p,n=ledger_fixture()
    effect=next(r for r in n['streams'] if r['action']=='arrive' and r['slot']==0)
    n['pending_effects']=(dict(event_ref=effect['event_ref'],storage_ref=effect['storage_ref'],slot=0,
        action='arrive',needed='activation',reason='unknown_activation'),)
    result=analyze(f,p,n)
    assert next(c for c in result['channels'] if c['slot']==0)['status']=='unresolved'
    assert next(c for c in result['channels'] if c['slot']==1)['status']=='closed'
    assert not any(r['slot']==0 for r in result['relations'])
    assert any(r['slot']==1 for r in result['relations'])


def test_failed_wait_does_not_erase_independent_waiter_relations():
    from tilesight_for_tilelang.frontend.dependency.ws.ledger import analyze
    f,p,n=ledger_fixture()
    # Two disjoint wait strands on the same channel. Only one strand has a bad
    # phase; the other's generation mapping depends on arrivals, not this wait.
    independent=[dict(r,slot=0,phase=(r['first']//2)%2) for r in n['streams'] if r['action']=='wait' and r['slot']==2]
    n['streams']=tuple(dict(r,phase=2) if r['action']=='wait' and r['slot']==0 else r for r in n['streams'])+tuple(independent)
    result=analyze(f,p,n)
    good={r['event_ref'] for r in independent}
    assert any(r['slot']==0 and r['target'] in good for r in result['relations'])
    assert all(r['target'] in good for r in result['relations'] if r['slot']==0)
    assert next(c for c in result['channels'] if c['slot']==0)['status']=='unresolved'
