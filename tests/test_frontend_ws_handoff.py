"""Sparse waits need reciprocal progress, not their own ordinal or parity alone."""
from types import SimpleNamespace
import pytest
from tilesight_for_tilelang.frontend.dependency.ws.ledger import analyze


@pytest.fixture(autouse=True)
def fake_source_order(monkeypatch):
    monkeypatch.setattr('tilesight_for_tilelang.frontend.dependency.ws.memory.order_key',
        lambda f,p,e,b:(p.event_placements[e.event_id]['source_ordinal'],))


def handshake(tasks=7, reverse_gate=True, release_gate=True, sparse_phase=1, bridge=True):
    rows, events, inputs, placements, loops = [], {}, [], {}, {}
    def row(actor, name, order, storage, action, phase=None):
        eid = actor+':'+name
        loop = actor+':task'
        events[eid] = SimpleNamespace(event_id=eid, operation_ref=eid, actor=actor,
            participants=SimpleNamespace(value={'count':SimpleNamespace(value=1,state='known')}))
        inputs.append(dict(event_ref=eid, action=action))
        placements[eid] = dict(source_ordinal=order)
        loops.setdefault(loop,dict(event_refs=[]))['event_refs'].append(eid)
        stream=dict(event_ref=eid,storage_ref=storage,slot=0,action=action,phase=phase,
            loop_ref=loop,axis_id=loop,first=0,step=1,count=tasks,source_ordinal=order)
        if storage is not None:
            rows.append(stream)
        return stream
    named=[]
    for k in range(4):
        if reverse_gate:
            row('producer','wait'+str(k),2*k,'free','wait',(k-1)%2)
        row('producer','publish'+str(k),2*k+1,'ready','arrive')
        if release_gate:
            row('consumer1','wait'+str(k),20+4*k,'ready','wait',k%2)
        a=row('consumer1','signal'+str(k),21+4*k,None,'arrive')
        b=row('consumer2','sync'+str(k),41+6*k,None,'wait')
        if bridge:
            named.append(dict(source=a['event_ref'],target=b['event_ref'],source_loop_ref=a['loop_ref'],
                target_loop_ref=b['loop_ref'],source_coordinates=dict(first=0,step=1,count=tasks),
                target_coordinates=dict(first=0,step=1,count=tasks),reason='named_barrier_release'))
        row('consumer1','release'+str(k),23+4*k,'free','arrive')
        if k==3:
            row('consumer2','sparse',40+6*k,'ready','wait',sparse_phase)
        row('consumer2','release'+str(k),43+6*k,'free','arrive')
    p=SimpleNamespace(protocol_inputs=inputs,events=events,external_protocol_refs=(),
        barrier_initializations=[dict(storage_ref='ready',threshold_by_slot=(1,)),
                                 dict(storage_ref='free',threshold_by_slot=(2,))],
        loops=loops,event_placements=placements,source_node_ref='ws',named_analysis=dict(relations=named))
    f=SimpleNamespace(actor_key=lambda e:e.actor,actor_overlap=lambda a,b:a.actor==b.actor,
        actor_covers=lambda a,b:a.actor==b.actor)
    n=dict(streams=rows,requirements=[],pending_effects=())
    return f,p,n


@pytest.mark.parametrize('tasks',[1,7,8192])
def test_sparse_wait_uses_release_progress_with_both_gates(tasks):
    r=analyze(*handshake(tasks))
    assert not r['requirements']
    assert all(c['status']=='closed' for c in r['channels'])
    links=[x for x in r['relations'] if x['target']=='consumer2:sparse']
    assert len(links)==1
    assert links[0]['source']=='producer:publish3'
    assert links[0]['generations']==dict(first=3,step=4 if tasks>1 else 1,count=tasks)
    assert links[0]['source_coordinates']['first']==links[0]['target_coordinates']['first']==0
    assert r['generation_mapping_proofs'][0]['release_channels']==(('free',0),)
    ready=next(c for c in r['channels'] if c['storage_ref']=='ready')
    assert ready['exit_state']['wait_frontiers'][-1]['last_generation']==4*tasks-1


@pytest.mark.parametrize('missing',['reverse_gate','release_gate','bridge'])
def test_matching_cursor_and_phase_without_reciprocal_gate_is_not_evidence(missing):
    r=analyze(*handshake(**{missing:False}))
    assert r['requirements']
    assert not any(x['target']=='consumer2:sparse' for x in r['relations'])
    assert not r.get('generation_mapping_proofs')


def test_sparse_wait_phase_can_select_completed_previous_generation():
    r=analyze(*handshake(sparse_phase=0))
    assert not r['requirements']
    links=[x for x in r['relations'] if x['target']=='consumer2:sparse']
    assert links[0]['source']=='producer:publish2'
    assert links[0]['generations']==dict(first=2,step=4,count=7)


def test_unclosed_release_threshold_cannot_prove_sparse_wait():
    f,p,n=handshake()
    p.barrier_initializations[1]['threshold_by_slot']=(3,)
    r=analyze(f,p,n)
    assert any(q['code']=='ws_barrier_credit_mismatch' for q in r['requirements'])
    assert not any(x['target']=='consumer2:sparse' for x in r['relations'])


@pytest.mark.parametrize('covered',[True,False])
def test_full_warp_wait_can_gate_elected_publication_only_with_actor_coverage(covered):
    f,p,n=handshake()
    for event in p.events.values():
        if event.event_id.startswith('producer:publish'):
            event.actor='symbolic_leader'
    f.actor_covers=lambda a,b: a.actor==b.actor or (
        covered and a.actor=='producer' and b.actor=='symbolic_leader')
    r=analyze(f,p,n)
    links=[x for x in r['relations'] if x['target']=='consumer2:sparse']
    assert bool(links)==covered
    assert bool(r['requirements']) != covered


def test_equal_parity_older_epoch_cannot_cross_a_proved_later_completion():
    f,p,n=handshake(sparse_phase=0)
    # Complete ready3 through named sync before the sparse phase0 wait.
    # ready2 has matching parity but is no longer the current completed epoch.
    p.event_placements['consumer2:sparse']['source_ordinal']=60
    next(r for r in n['streams'] if r['event_ref']=='consumer2:sparse')['source_ordinal']=60
    r=analyze(f,p,n)
    assert r['requirements']
    assert not any(x['target']=='consumer2:sparse' for x in r['relations'])
