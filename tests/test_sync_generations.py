"""Memory generation associations are separate from async completion/liveness."""
import pytest
from types import SimpleNamespace
from dataclasses import replace
pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.dependencies.sync_streams import rank_sync_streams
from tilesight_for_tilelang.semantics.dependencies.sync_cohorts import build_cohort_candidates
from tilesight_for_tilelang.semantics.dependencies.sync_generations import (
    resolve_memory_generations,_Frame,_Index,_internal_progress,_consolidate,_Unknown)
from tilesight_for_tilelang.semantics.contracts import SyncGenerationAssignment
from test_sync_facts import barrier,block,call,collect,frozen_inventory
from test_sync_streams import arrive,evaluate
from test_sync_cursors import wait
from test_recursive_kernel_context import binding
from test_recursive_scalar_state import loop

t=tvm.tirx


def result(stmt):
    inv,part=collect(stmt)
    return resolve_memory_generations(build_cohort_candidates(rank_sync_streams(inv,part)))


def protocol(rounds=8,slots=2,repeated=False,wrong_earlier=False,start=0,names=('ready','free'),thread_variable=None):
    a,b=(barrier(name,slots) for name in names)
    tx=t.Var('tx','int32') if thread_variable is None else thread_variable
    k=t.Var('k','int32');j=t.Var('j','int32')
    phase=((k-start)//slots)%2
    waits=[wait(b,(k-start)%slots,1-phase)]
    if repeated:waits.insert(0,wait(b,(k-start)%slots,phase if wrong_earlier else 1-phase))
    producer=loop(k,rounds,t.SeqStmt(waits+[arrive(a,(k-start)%slots)]),start=start)
    consumer=loop(j,rounds,t.SeqStmt([wait(a,(j-start)%slots,((j-start)//slots)%2),
                                   arrive(b,(j-start)%slots)]),start=start)
    body=t.IfThenElse(tx<32,producer,consumer)
    return block([a,b],binding(tx,'threadIdx.x',64,body) if thread_variable is None else body)


@pytest.mark.parametrize('slots',[1,2,3])
def test_ready_free_generation_uses_slot_visits_not_global_round(slots):
    output=result(protocol(slots=slots))
    assert not output.unassociated,[g.reason for g in output.gaps]
    assert len(output.certificates)==slots
    for a in output.assignments:
        name=str(next(d.buffer.name for d in output.candidates.streams.inventory.declarations
                      if d.identity is a.cohort.identity))
        for k in range(a.family.slot,8,slots):
            assert evaluate(a.generation,k=k,j=k)==k//slots-(1 if name=='free' else 0)


def test_repeated_waits_before_one_publication_share_generation():
    output=result(protocol(repeated=True))
    assert not output.unassociated and len(output.assignments)==6


def test_earlier_wrong_parity_wait_is_not_hidden_by_correct_last_wait():
    output=result(protocol(repeated=True,wrong_earlier=True))
    assert output.unassociated and not output.certificates


def test_initial_token_does_not_erase_prior_blocking_order():
    a,b=barrier('a',1),barrier('b',1);tx=t.Var('tx','int32');k=t.Var('k','int32')
    stmt=loop(k,3,t.SeqStmt([wait(a,0,k%2),arrive(b),wait(b,0,1-k%2),arrive(a)]))
    output=result(block([a,b],binding(tx,'threadIdx.x',32,stmt)))
    assert not output.certificates and output.unassociated


def test_legitimate_single_participant_feedback_has_initial_seed():
    a,b=barrier('a',1),barrier('b',1);tx=t.Var('tx','int32');k=t.Var('k','int32')
    stmt=loop(k,3,t.SeqStmt([wait(b,0,1-k%2),arrive(a),wait(a,0,k%2),arrive(b)]))
    output=result(block([a,b],binding(tx,'threadIdx.x',32,stmt)))
    assert not output.unassociated and len(output.certificates)==1


def test_single_round_initial_free_wait_does_not_bypass_count_alignment():
    a,b=barrier('a',1),barrier('b',1);tx=t.Var('tx','int32')
    producer=t.SeqStmt([wait(b,phase=1),arrive(a)])
    consumer=t.SeqStmt([wait(a),arrive(b)])
    output=result(block([a,b],binding(tx,'threadIdx.x',64,
        t.IfThenElse(tx<32,producer,consumer)),{a.data:[32],b.data:[64]}))
    assert output.unassociated
    assert not any(c.kind=='reciprocal' for c in output.certificates)
    assert not any(a.cohort.identity is output.unassociated[0].effect.identity
                   for a in output.assignments)


@pytest.mark.parametrize('private',[False,True])
@pytest.mark.parametrize('unsafe_part',['index','predicate'])
def test_generation_expression_checks_original_load_before_value_expansion(private,unsafe_part):
    from test_conditional_domains import domain_for
    k=t.Var('small','int8');domain=domain_for(k,start=120,extent=8)
    flag=t.decl_buffer((1,),'int32',name='flag',scope='local.var' if private else 'global')
    if private:
        domain.expression_context.assign_scalar(flag,t.IntImm('int32',1))
    else:
        domain.expression_context.contents[flag.data]=((1,),[1])
    frame=SimpleNamespace(family=SimpleNamespace(domain=domain),
                          context=domain.expression_context,coordinates={})
    assert evaluate(_Frame.expr(frame,flag[0],parity=True))==1
    ten=t.IntImm('int8',10)
    if unsafe_part=='index':
        load=t.BufferLoad(flag,[t.Cast('int32',(k+ten)-k-ten)])
    else:
        load=t.BufferLoad(flag,[0],predicate=((k+ten)-ten)>=t.IntImm('int8',120))
    with pytest.raises(_Unknown,match='load_index_or_predicate_not_interpreted'):
        _Frame.expr(frame,load,parity=True)


def test_one_shot_self_wait_is_association_not_reachability():
    a=barrier(slots=1);tx=t.Var('tx','int32')
    output=result(block([a],binding(tx,'threadIdx.x',32,t.SeqStmt([wait(a),arrive(a)]))))
    assert not output.unassociated and len(output.certificates)==1
    assert output.certificates[0].kind=='one_shot'
    assert output.assignments[0].basis=='one_shot' and evaluate(output.assignments[0].generation)==0


def test_one_shot_opposite_parity_is_not_assigned_to_first_arrival():
    a=barrier(slots=1);tx=t.Var('tx','int32')
    output=result(block([a],binding(tx,'threadIdx.x',32,t.SeqStmt([wait(a,phase=1),arrive(a)]))))
    assert output.unassociated and not output.assignments


def test_nonexistent_tail_publication_is_not_invented():
    a,b=barrier('a',1),barrier('b',1);tx=t.Var('tx','int32');k=t.Var('k','int32');j=t.Var('j','int32')
    producer=t.SeqStmt([loop(k,4,t.SeqStmt([wait(b,0,1-k%2),arrive(a)])),wait(b,0,1)])
    consumer=loop(j,4,t.SeqStmt([wait(a,0,j%2),arrive(b)]))
    output=result(block([a,b],binding(tx,'threadIdx.x',64,t.IfThenElse(tx<32,producer,consumer))))
    assert len(output.unassociated)==1 and len(output.certificates)==1
    assert len(output.assignments)==2
    assert all(a.family is not output.unassociated[0] for a in output.assignments)


def test_unassociated_tail_cannot_be_ignored_before_an_actual_arrival():
    a,b=barrier('a',1),barrier('b',1);tx=t.Var('tx','int32');k=t.Var('k','int32')
    ring=loop(k,3,t.SeqStmt([wait(b,phase=1-k%2),arrive(a),
                            wait(a,phase=k%2),arrive(b)]))
    body=t.SeqStmt([ring,wait(b,phase=0),wait(a,phase=1),arrive(a)])
    output=result(block([a,b],binding(tx,'threadIdx.x',32,body)))
    assert output.unassociated and not output.certificates


def test_equivalent_counterpart_certificates_preserve_one_wait_assignment():
    free,a,b=(barrier(name,1) for name in ('free','a','b'))
    tx=t.Var('tx','int32');k=t.Var('k','int32');j=t.Var('j','int32')
    producer=loop(k,4,t.SeqStmt([wait(free,phase=1-k%2),arrive(a),arrive(b)]))
    consumer=loop(j,4,t.SeqStmt([wait(a,phase=j%2),wait(b,phase=j%2),arrive(free)]))
    output=result(block([free,a,b],binding(tx,'threadIdx.x',64,t.IfThenElse(tx<32,producer,consumer))))
    assert not output.unassociated and len(output.certificates)==2
    assert len(output.assignments)==3
    free_identity=next(d.identity for d in output.candidates.streams.inventory.declarations
                       if d.buffer.name=='free')
    assert sum(a.cohort.identity is free_identity for a in output.assignments)==1


@pytest.mark.parametrize('conflicting',[False,True])
@pytest.mark.parametrize('reverse',[False,True])
def test_candidate_consolidation_is_order_independent_and_local(conflicting,reverse):
    # Exercise the consolidation boundary independently of candidate discovery:
    # only one existing association is replaced by a competing symbolic claim.
    output=result(protocol(slots=2))
    assert not output.unassociated and len(output.certificates)==2
    original,unrelated=output.certificates
    first=original.assignments[0]
    changed=replace(first,generation=first.generation+(2 if conflicting else 0))
    competitor=replace(original,assignments=(changed,)+original.assignments[1:])
    candidates=[original,unrelated,competitor]
    if reverse:candidates.reverse()
    certificates,assignments,conflicts=_consolidate(_Index(output.candidates),candidates)
    if conflicting:
        assert conflicts=={id(first.family)}
        assert len(certificates)==1 and certificates[0] is unrelated
        assert set(assignments)=={id(a.family) for a in unrelated.assignments}
    else:
        assert not conflicts and len(certificates)==3
        assert set(assignments)=={id(a.family) for a in output.assignments}


def test_extra_ungated_contributor_cannot_be_omitted():
    a,b=barrier('a',1),barrier('b',1);tx=t.Var('tx','int32');k=t.Var('k','int32');j=t.Var('j','int32');h=t.Var('h','int32')
    producer=loop(k,4,t.SeqStmt([wait(b,0,1-k%2),arrive(a)]))
    consumer=loop(j,4,t.SeqStmt([wait(a,0,j%2),arrive(b)]))
    body=t.IfThenElse(tx<32,producer,t.IfThenElse(tx<64,consumer,loop(h,4,arrive(b))))
    output=result(block([a,b],binding(tx,'threadIdx.x',96,body),{a.data:[32],b.data:[64]}))
    assert output.unassociated and not output.certificates


def test_billion_round_protocol_keeps_symbolic_result_size():
    output=result(protocol(rounds=10**9,slots=2))
    assert not output.unassociated and len(output.assignments)==4 and len(output.certificates)==2


def execute_reference_protocol(rounds,slots,repeated,consumers=1):
    """Test-only explicit execution, not the matcher's cursor/ordinal equations.

    The producer completes ready's count; free requires every consumer's
    contribution before its parity flips. Wait advances only after a parity
    change. The observed generation is read from the executed barrier state.
    """
    streams=[[] for _ in range(consumers+1)]
    for iteration in range(rounds):
        slot=iteration%slots;phase=(iteration//slots)%2
        streams[0].extend([('wait','free',slot,1-phase,iteration)]*(2 if repeated else 1))
        streams[0].append(('arrive','ready',slot,None,iteration))
        for role in range(1,consumers+1):
            streams[role].extend([('wait','ready',slot,phase,iteration),
                                 ('arrive','free',slot,None,iteration)])
    state={(name,slot):[0,-1,0] for name in ('ready','free') for slot in range(slots)}
    positions=[0]*len(streams);observations={}
    for tick in range(3*sum(len(s) for s in streams)+1):
        if all(positions[r]==len(streams[r]) for r in range(len(streams))):
            return observations
        # Consumer-first scheduling exercises initially blocked waits. Delay
        # the final consumer to retain partial free counts across scheduler ticks.
        for role in reversed(range(len(streams))):
            if consumers>1 and role==consumers and tick%3!=2:continue
            if positions[role]==len(streams[role]):continue
            kind,name,slot,parity,iteration=streams[role][positions[role]]
            cell=state[name,slot]
            if kind=='wait':
                if cell[0]==parity:continue
                key=(name,iteration)
                if key in observations:assert observations[key]==cell[1]
                observations[key]=cell[1]
            else:
                cell[2]+=1
                if cell[2]==(consumers if name=='free' else 1):
                    cell[0]^=1;cell[1]+=1;cell[2]=0
            positions[role]+=1
    raise AssertionError('reference protocol cannot advance')


@pytest.mark.parametrize('rounds,slots,start,repeated',[
    (7,1,0,False),(8,3,-5,True),(9,2,7,True)])
def test_symbolic_assignments_match_independent_executed_barrier_states(rounds,slots,start,repeated):
    expected=execute_reference_protocol(rounds,slots,repeated)
    output=result(protocol(rounds=rounds,slots=slots,start=start,repeated=repeated))
    assert not output.unassociated
    declarations={id(d.identity):d for d in output.candidates.streams.inventory.declarations}
    for assignment in output.assignments:
        name=str(declarations[id(assignment.cohort.identity)].buffer.name)
        for iteration in range(assignment.family.slot,rounds,slots):
            assert evaluate(assignment.generation,k=start+iteration,j=start+iteration)==expected[name,iteration]


def test_two_consumer_contributions_match_partial_count_execution():
    a,b=barrier('ready',2),barrier('free',2);tx=t.Var('tx','int32')
    k=t.Var('k','int32');j=t.Var('j','int32');h=t.Var('h','int32')
    producer=loop(k,7,t.SeqStmt([wait(b,k%2,1-(k//2)%2),arrive(a,k%2)]))
    def consumer(var):
        return loop(var,7,t.SeqStmt([wait(a,var%2,(var//2)%2),arrive(b,var%2)]))
    body=t.IfThenElse(tx<32,producer,t.IfThenElse(tx<64,consumer(j),consumer(h)))
    output=result(block([a,b],binding(tx,'threadIdx.x',96,body),
                        {a.data:[32,32],b.data:[64,64]}))
    assert not output.unassociated and len(output.certificates)==2
    assert len(output.assignments)==6
    expected=execute_reference_protocol(7,2,False,consumers=2)
    declarations={id(d.identity):d for d in output.candidates.streams.inventory.declarations}
    for assignment in output.assignments:
        name=str(declarations[id(assignment.cohort.identity)].buffer.name)
        for iteration in range(assignment.family.slot,7,2):
            assert evaluate(assignment.generation,k=iteration,j=iteration,h=iteration)==expected[name,iteration]


@pytest.mark.parametrize('start',[-5,7])
def test_nonzero_source_origins_have_epoch_relative_generations(start):
    output=result(protocol(rounds=7,slots=3,start=start))
    assert not output.unassociated
    declarations={id(d.identity):d for d in output.candidates.streams.inventory.declarations}
    for assignment in output.assignments:
        shift=-1 if declarations[id(assignment.cohort.identity)].buffer.name=='free' else 0
        for visit in range(assignment.family.slot,7,3):
            assert evaluate(assignment.generation,k=start+visit,j=start+visit)==visit//3+shift


@pytest.mark.parametrize('split_role',['producer','consumer'])
def test_prologue_body_epilogue_family_images_cover_peer_loop(split_role):
    a,b=barrier('ready',1),barrier('free',1);tx=t.Var('tx','int32')
    k=t.Var('k','int32');j=t.Var('j','int32')
    def step(role,iteration):
        return (t.SeqStmt([wait(b,phase=1-iteration%2),arrive(a)]) if role=='producer'
                else t.SeqStmt([wait(a,phase=iteration%2),arrive(b)]))
    def stream(role,var):
        if role!=split_role:return loop(var,5,step(role,var))
        return t.SeqStmt([step(role,0),loop(var,3,step(role,var),start=1),step(role,4)])
    output=result(block([a,b],binding(tx,'threadIdx.x',64,
        t.IfThenElse(tx<32,stream('producer',k),stream('consumer',j)))))
    assert not output.unassociated and len(output.certificates)==1
    assert len(output.assignments)==4
    assert all(a.cohort.slot==0 for a in output.assignments)


def test_coherent_branch_publications_are_matched_in_their_domains():
    a,b=barrier('ready',1),barrier('free',1)
    tx=t.Var('tx','int32');bid=t.Var('bid','int32');k=t.Var('k','int32');j=t.Var('j','int32')
    def producer_step():return t.SeqStmt([wait(b,phase=1-k%2),arrive(a)])
    producer=loop(k,5,t.IfThenElse(bid==0,producer_step(),producer_step()))
    consumer=loop(j,5,t.SeqStmt([wait(a,phase=j%2),arrive(b)]))
    output=result(block([a,b],binding(bid,'blockIdx.x',2,binding(tx,'threadIdx.x',64,
        t.IfThenElse(tx<32,producer,consumer)))))
    assert not output.unassociated and output.certificates
    declarations={id(d.identity):d for d in output.candidates.streams.inventory.declarations}
    for assignment in output.assignments:
        shift=-1 if declarations[id(assignment.cohort.identity)].buffer.name=='free' else 0
        bounds=assignment.family.domain.expression_context.ranges[bid]
        for iteration in range(5):
            for coordinate in range(int(bounds.min),int(bounds.min)+int(bounds.extent)):
                assert evaluate(assignment.generation,k=iteration,j=iteration,bid=coordinate)==iteration+shift


def test_initialization_inside_outer_loop_resets_generation():
    epoch=t.Var('epoch','int32')
    output=result(loop(epoch,3,protocol(rounds=7)))
    assert not output.unassociated and len(output.certificates)==2
    assert all(c.cohorts[0].epoch_axes for c in output.certificates)
    for assignment in output.assignments:
        for k in range(assignment.family.slot,7,2):
            values=[evaluate(assignment.generation,k=k,j=k,epoch=e) for e in range(3)]
            assert values[0]==values[1]==values[2]


def test_same_printed_barrier_names_do_not_merge_independent_scopes():
    tx=t.Var('tx','int32')
    output=result(binding(tx,'threadIdx.x',64,t.SeqStmt([
        protocol(names=('bar','bar'),thread_variable=tx),
        protocol(names=('bar','bar'),thread_variable=tx)])))
    assert not output.unassociated and len(output.certificates)==4
    assert len({id(a.cohort.identity) for a in output.assignments})==4
    assert all(len({id(cohort.identity) for cohort in cert.cohorts})==2
               for cert in output.certificates)


def test_parity_changed_after_full_wrap_is_not_masked_by_initial_rounds():
    a,b=barrier('a',1),barrier('b',1);tx=t.Var('tx','int32')
    k=t.Var('k','int32');j=t.Var('j','int32')
    phase=t.Select(k<2,1-k%2,k%2)
    producer=loop(k,4,t.SeqStmt([wait(b,phase=phase),arrive(a)]))
    consumer=loop(j,4,t.SeqStmt([wait(a,phase=j%2),arrive(b)]))
    output=result(block([a,b],binding(tx,'threadIdx.x',64,t.IfThenElse(tx<32,producer,consumer))))
    assert output.unassociated and not output.certificates


def graph_check(stmt):
    inv,part=collect(stmt)
    candidates=build_cohort_candidates(rank_sync_streams(inv,part));index=_Index(candidates)
    by_key={(id(c.identity),c.slot):c for c in candidates.cohorts}
    assignments=[SyncGenerationAssignment(f,by_key[id(f.effect.identity),f.slot],f.rank)
                 for s in index.streams.summaries for f in s.families if f.effect.kind=='wait']
    return _internal_progress(index,tuple(candidates.cohorts),assignments)


def test_cycle_between_disjoint_thread_cells_is_not_erased():
    a,b=barrier('a',1),barrier('b',1);tx=t.Var('tx','int32');k=t.Var('k','int32');j=t.Var('j','int32')
    left=loop(k,3,t.SeqStmt([wait(a,0,k%2),arrive(b)]))
    right=loop(j,3,t.SeqStmt([wait(b,0,j%2),arrive(a)]))
    stmt=block([a,b],binding(tx,'threadIdx.x',64,t.IfThenElse(tx<32,left,right)))
    with pytest.raises(_Unknown,match='cyclic_gate'):
        graph_check(stmt)


def test_genuinely_disjoint_coherent_edge_domains_are_not_a_cycle():
    a,b=barrier('a',1),barrier('b',1);tx=t.Var('tx','int32');bid=t.Var('bid','int32')
    k=t.Var('k','int32');j=t.Var('j','int32')
    left=loop(k,3,t.SeqStmt([t.IfThenElse(bid==0,wait(a,0,k%2),None),arrive(b),
                            t.IfThenElse(bid==1,wait(a,0,k%2),None)]))
    right=loop(j,3,t.SeqStmt([t.IfThenElse(bid==1,wait(b,0,j%2),None),arrive(a),
                             t.IfThenElse(bid==0,wait(b,0,j%2),None)]))
    stmt=block([a,b],binding(bid,'blockIdx.x',2,binding(tx,'threadIdx.x',64,
        t.IfThenElse(tx<32,left,right))))
    graph_check(stmt)


@pytest.mark.parametrize('name',['gemm','gqa','gelu','sum'])
def test_frozen_memory_generations(name):
    inv,part=frozen_inventory(name)
    output=resolve_memory_generations(build_cohort_candidates(rank_sync_streams(inv,part)))
    assert not output.unassociated,[(str(f.effect.identity),f.slot,str(f.rank)) for f in output.unassociated]
    if name=='gemm':
        assert len(output.certificates)==3 and len(output.assignments)==6
    elif name=='gqa':
        assert len(output.assignments)==18
        assert any(c.kind=='one_shot' for c in output.certificates)
        assert any(c.external_waits for c in output.certificates if c.kind=='reciprocal')
    else:
        assert not output.certificates and not output.assignments
