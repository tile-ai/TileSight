"""Source-ordered generation bounds, not asynchronous completion."""
from dataclasses import replace

import pytest
pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.dependencies.transactions import interpret_transactions
from tilesight_for_tilelang.semantics.dependencies.transaction_generations import associate_transaction_generations
from tilesight_for_tilelang.semantics.dependencies.sync_streams import rank_sync_streams
from tilesight_for_tilelang.semantics.dependencies.sync_cohorts import build_cohort_candidates
from tilesight_for_tilelang.semantics.dependencies.sync_generations import resolve_memory_generations
from test_sync_facts import barrier,block,call,collect,frozen_inventory
from test_transactions import tile
from test_sync_streams import arrive
from test_sync_cursors import wait
from test_recursive_kernel_context import binding
from test_recursive_scalar_state import loop

t=tvm.tirx


def build(stmt=None, *, inventory=None, participants=None):
    if inventory is None:
        inventory,participants=collect(stmt)
    facts=interpret_transactions(inventory,participants)
    memory=resolve_memory_generations(build_cohort_candidates(rank_sync_streams(inventory,participants)))
    return associate_transaction_generations(facts,memory)


def eval_at(expr, **values):
    variables=[]
    t.stmt_functor.post_order_visit(expr,lambda n:variables.append(n) if isinstance(n,t.Var) else None)
    mapping={v:t.IntImm(v.dtype,values[str(v.name)]) for v in variables if str(v.name) in values}
    return int(tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(expr,mapping)))


def generations(ref, **values):
    values = {**{str(a.variable.name):int(ref.family.domain.expression_context.ranges[a.variable].min)
                 for a in ref.family.domain.axes if a.execution=='coherent_parameter'},
              **values}
    return {eval_at(c.generation,**values) for c in ref.cases if eval_at(c.condition,**values)}


def expect(b,slot=0):
    return t.Evaluate(call('tl.mbarrier_expect_tx',b[slot],32))


def protocol(rounds=8,slots=2,start=0,after=False,repeated=False,reverse=False):
    a,b=barrier('free' if reverse else 'ready',slots),barrier('ready' if reverse else 'free',slots)
    tx=t.Var('tx','int32');k=t.Var('k','int32');j=t.Var('j','int32')
    slot=(k-start)%slots;phase=((k-start)//slots)%2
    body=[wait(b,slot,1-phase)]
    if repeated:body.append(wait(b,slot,1-phase))
    body.extend([arrive(a,slot),expect(a,slot)] if after else [expect(a,slot),arrive(a,slot)])
    prod=loop(k,rounds,t.SeqStmt(body),start=start)
    cons=loop(j,rounds,t.SeqStmt([wait(a,(j-start)%slots,((j-start)//slots)%2),
                                arrive(b,(j-start)%slots)]),start=start)
    return block([a,b],binding(tx,'threadIdx.x',64,t.IfThenElse(tx<32,prod,cons)))


@pytest.mark.parametrize('slots',[1,2,3])
@pytest.mark.parametrize('start',[0,5])
def test_reciprocal_generation_matches_small_round_oracle(slots,start):
    result=build(protocol(slots=slots,start=start))
    assert not result.gaps,[g.reason for g in result.gaps]
    assert len(result.references)==slots
    for ref in result.references:
        for k in range(start,start+8):
            expected={(k-start)//slots} if (k-start)%slots==ref.family.slot else set()
            assert generations(ref,k=k)==expected
            assert eval_at(ref.residual,k=k)==0


def test_same_parity_repeated_waits_do_not_increment_generation():
    result=build(protocol(repeated=True,reverse=True))
    assert not result.gaps
    for ref in result.references:
        for k in range(8):
            assert generations(ref,k=k)==({k//2} if k%2==ref.family.slot else set())


def test_other_reciprocal_orientation_uses_actual_wait_generation_shift():
    a,b=barrier('a',1),barrier('b',1)
    tx=t.Var('tx','int32');k=t.Var('k','int32');j=t.Var('j','int32')
    prod=loop(k,5,t.SeqStmt([wait(b,0,1-k%2),arrive(a)]))
    cons=loop(j,5,t.SeqStmt([wait(a,0,j%2),expect(b),arrive(b)]))
    result=build(block([a,b],binding(tx,'threadIdx.x',64,t.IfThenElse(tx<32,prod,cons))))
    assert not result.gaps,[g.reason for g in result.gaps]
    ref,=result.references
    for j in range(5):
        assert generations(ref,j=j)=={j}


def test_an_unrelated_same_named_barrier_wait_is_not_a_completion_bound():
    a,b=barrier('same',1),barrier('same',1);tx=t.Var('tx','int32');k=t.Var('k','int32')
    stmt=t.SeqStmt([wait(b,phase=1),expect(a),arrive(a)])
    result=build(block([a,b],binding(tx,'threadIdx.x',32,loop(k,3,stmt))))
    assert result.references and all(not r.cases for r in result.references)


def test_after_arrival_is_not_assigned_to_next_generation():
    result=build(protocol(after=True))
    assert result.references
    assert all(not r.cases for r in result.references)
    assert all(r.gaps for r in result.references)


def test_after_arrival_and_returned_wait_can_bind_next_generation_with_tail_residual():
    a,b=barrier('a',1),barrier('b',1);tx=t.Var('tx','int32');k=t.Var('k','int32')
    body=t.SeqStmt([wait(b,0,1-k%2),arrive(a),wait(a,0,k%2),expect(a),arrive(b)])
    result=build(block([a,b],binding(tx,'threadIdx.x',32,loop(k,4,body))))
    ref,=result.references
    for k in range(3):
        assert generations(ref,k=k)=={k+1}
        assert eval_at(ref.residual,k=k)==0
    assert generations(ref,k=3)==set()
    assert eval_at(ref.residual,k=3)==1


def test_multiple_references_do_not_duplicate_original_transaction_owner():
    a=barrier(slots=1);tx=t.Var('tx','int32')
    prod=t.SeqStmt([t.Evaluate(tile(a,leader=32)),
        t.IfThenElse(tx<16,t.Evaluate(1),t.Evaluate(2)),arrive(a)])
    result=build(block([a],binding(tx,'threadIdx.x',64,t.IfThenElse(tx<32,prod,wait(a)))))
    assert not result.gaps,[g.reason for g in result.gaps]
    assert len(result.references)==2 and len(result.facts.copies)==1
    assert result.references[0].transaction is result.references[1].transaction
    assert all(generations(r)=={0} for r in result.references)


def test_fresh_initialization_in_outer_loop_keeps_epoch_axis():
    outer=t.Var('outer','int32');tx=t.Var('tx','int32');a=barrier(slots=1)
    body=block([a],t.IfThenElse(tx<32,t.SeqStmt([expect(a),arrive(a)]),wait(a)))
    result=build(binding(tx,'threadIdx.x',64,loop(outer,3,body,start=4)))
    assert not result.gaps,[g.reason for g in result.gaps]
    ref,=result.references
    assert len(ref.family.epoch_axes)==1
    for n in range(4,7):
        assert generations(ref,outer=n)=={0}


def test_same_name_axes_are_retained_by_identity():
    outer=t.Var('i','int32');inner=t.Var('i','int32');tx=t.Var('tx','int32')
    a=barrier(slots=1)
    body=block([a],t.IfThenElse(tx<32,t.SeqStmt([expect(a),arrive(a)]),wait(a)))
    result=build(binding(tx,'threadIdx.x',64,loop(outer,2,loop(inner,3,body))))
    assert not result.gaps,[g.reason for g in result.gaps]
    ref,=result.references
    assert len(ref.family.epoch_axes)==2
    assert ref.family.epoch_axes[0].variable.same_as(outer)
    assert ref.family.epoch_axes[1].variable.same_as(inner)
    for i in range(2):
        for j in range(3):
            cond=ref.cases[0].condition
            value=t.stmt_functor.substitute(cond,{outer:t.IntImm('int32',i),inner:t.IntImm('int32',j)})
            assert int(tvm.arith.Analyzer().simplify(value))==1


def test_one_shot_two_copies_keep_distinct_owners_with_same_cursor():
    a=barrier(slots=1);tx=t.Var('tx','int32')
    producer=t.SeqStmt([t.Evaluate(tile(a,leader=32)),t.Evaluate(tile(a,leader=32)),arrive(a)])
    result=build(block([a],binding(tx,'threadIdx.x',64,t.IfThenElse(tx<32,producer,wait(a)))))
    assert not result.gaps,[g.reason for g in result.gaps]
    assert len(result.references)==2
    assert result.references[0].transaction.owner is not result.references[1].transaction.owner
    assert all(generations(r)=={0} for r in result.references)
    assert all(r.transaction.expectation is r.family.effect for r in result.references)


def test_input_inventory_identity_is_not_replaceable_by_lookalike():
    result=build(protocol())
    wrong=replace(result.facts,inventory=replace(result.facts.inventory))
    output=associate_transaction_generations(wrong,result.memory)
    assert all(not r.cases for r in output.references)
    assert any(g.reason=='transaction_generation_input_mismatch' for g in output.gaps)


def test_missing_peer_assignments_do_not_erase_initial_known_region():
    result=build(protocol(slots=1))
    memory=replace(result.memory,certificates=tuple(replace(c,assignments=()) for c in result.memory.certificates))
    output=associate_transaction_generations(result.facts,memory)
    ref,=output.references
    assert generations(ref,k=0)=={0}
    assert generations(ref,k=1)==set()
    assert eval_at(ref.residual,k=1)==1


def test_external_gaps_survive_known_conditional_association():
    result=build(protocol(slots=1))
    from tilesight_for_tilelang.semantics.dependencies.sequence import _gap
    gap=_gap(result.facts.inventory.root.source,'external_prerequisite_not_closed')
    output=associate_transaction_generations(result.facts,replace(result.memory,gaps=(gap,)))
    assert gap in output.gaps
    assert generations(output.references[0],k=3)=={3}


def test_billion_rounds_are_not_expanded():
    result=build(protocol(rounds=10**9,slots=2,start=3))
    assert not result.gaps,[g.reason for g in result.gaps]
    assert len(result.references)==2
    assert sum(len(r.cases) for r in result.references)<20
    for ref in result.references:
        k=999999999
        assert generations(ref,k=k)==({(k-3)//2} if (k-3)%2==ref.family.slot else set())


@pytest.mark.parametrize('name',['gemm','gqa','gelu','sum'])
def test_frozen_transaction_generation_relations(name):
    inv,p=frozen_inventory(name)
    result=build(inventory=inv,participants=p)
    assert not result.gaps,[g.reason for g in result.gaps]
    assert result.facts.participants is p
    if name in ('gelu','sum'):
        assert not result.references
        return
    assert all(eval_at(r.residual)==0 for r in result.references)
    for ref in result.references:
        label=next(str(d.buffer.name) for d in inv.declarations if d.identity is ref.cohort.identity)
        if name=='gemm':
            assert label=='ab_full'
            for k in (0,1,2,3,63,127):
                assert generations(ref,ki=k)==({k//3} if k%3==ref.family.slot else set())
        elif label=='q_bar':
            assert generations(ref)=={0}
        else:
            assert label in ('kready','vready')
            for k in (0,1,2,3,63):
                assert generations(ref,k=k)==({k//2} if k%2==ref.family.slot else set())
