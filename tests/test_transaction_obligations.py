"""Whole-source association is not physical transaction completion."""
from dataclasses import replace
import random

import pytest
pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.contracts import ParticipantBox
from tilesight_for_tilelang.semantics.dependencies.sync_arithmetic import (
    issuer_support, issuer_lane_cardinality)
from tilesight_for_tilelang.semantics.dependencies.transaction_obligations import collect_transaction_obligations
from test_sync_facts import barrier, block, collect, frozen_inventory
from test_transactions import tile, number
from test_transaction_generations import build, protocol, expect, eval_at
from test_sync_streams import arrive
from test_sync_cursors import wait
from test_recursive_kernel_context import binding
from test_recursive_scalar_state import loop

t = tvm.tirx


def seed(threads=32, leader=32, copies=1, explicit=False):
    a = barrier(slots=1); tx = t.Var('tx', 'int32')
    body = [t.Evaluate(tile(a, leader=leader)) for _ in range(copies)]
    body += [t.IfThenElse(tx < cut, t.Evaluate(1), t.Evaluate(2))
             for cut in (16, 32, 64) if cut < threads]
    if explicit:
        body.append(expect(a))
    body.append(arrive(a))
    stmt = block([a], binding(tx, 'threadIdx.x', threads+32,
        t.IfThenElse(tx < threads, t.SeqStmt(body), wait(a))),
        counts={a.data:[threads]})
    result = build(stmt)
    assert not result.gaps, [g.reason for g in result.gaps]
    return result


def association_values(association, **values):
    values = {**{str(a.variable.name):int(association.transaction.effect.domain.expression_context
                .ranges[a.variable].min) for a in association.transaction.effect.domain.axes
                if a.execution == 'coherent_parameter'}, **values}
    return {(c.cohort.slot, eval_at(c.generation, **values))
            for c in association.cases if eval_at(c.condition, **values)}


def partitioned(result, cells):
    p = replace(result.facts.participants, cells=cells)
    streams = replace(result.memory.candidates.streams, participants=p)
    memory = replace(result.memory, candidates=replace(result.memory.candidates, streams=streams))
    return replace(result, facts=replace(result.facts, participants=p), memory=memory)


def test_split_one_elected_warp_is_one_original_aggregate():
    original = seed()
    output = collect_transaction_obligations(original)
    assert not output.gaps, [g.reason for g in output.gaps]
    a, = output.associations
    assert len(a.cells) == 2 and a.support.count == 1
    assert association_values(a) == {(0,0)}
    assert len(output.obligations) == 2
    assert all(o.amount is original.facts.copies[0].amount for o in output.obligations)
    assert [number(o.amount.aggregate_bytes) for o in output.obligations] == [32,32]
    assert original.facts.participants is output.generations.facts.participants
    assert output.obligations[0].kind == 'expected_byte_addition'
    assert output.obligations[1].kind == 'completion_payload_obligation'


def test_missing_required_reference_retains_unassociated_source():
    original = seed()
    output = collect_transaction_obligations(replace(original, references=original.references[:1]))
    a, = output.associations
    assert not a.cases and eval_at(a.residual) == 1
    assert len(output.obligations) == 2


def test_nonissuer_only_cell_does_not_require_a_reference():
    original = seed(128,128)
    refs = tuple(r for r in original.references if r.family.participants.intervals[0][0] < 32)
    output = collect_transaction_obligations(replace(original, references=refs))
    assert not output.gaps, [g.reason for g in output.gaps]
    a, = output.associations
    assert len(a.cells) == 2 and association_values(a) == {(0,0)}
    assert number(output.obligations[0].amount.aggregate_bytes) == 32


@pytest.mark.parametrize('kind', ['missing','overlap'])
def test_partition_integrity_is_independent_of_successful_references(kind):
    original = seed()
    cells = original.facts.participants.cells
    changed = cells[1:] if kind == 'missing' else cells + cells[:1]
    output = collect_transaction_obligations(partitioned(original, changed))
    a, = output.associations
    assert not a.cases
    assert 'transaction_issuer_partition_' + ('incomplete' if kind=='missing' else 'overlaps') in a.gaps


def test_support_cardinality_matches_independent_lane_oracle_without_re_election():
    rng = random.Random(45)
    for _ in range(35):
        lo = rng.randrange(0,256); hi = lo + rng.randrange(1,96)
        scope = rng.choice([32,64,96,128])
        a = barrier(slots=1); tx = t.Var('tx','int32')
        inv, _ = collect(block([a],binding(tx,'threadIdx.x',384,
            t.IfThenElse(t.And(tx>=lo,tx<hi),t.Evaluate(tile(a,leader=scope)),None))))
        effect = next(e for e in inv.effects if e.kind=='expect_transaction')
        support = issuer_support(effect,inv)
        assert not support.gaps
        axis = next(a for a in effect.domain.axes if a.execution=='thread')
        cuts = sorted({lo, hi, (lo+hi)//2})
        cells = [ParticipantBox((axis,),((x,y),)) for x,y in zip(cuts,cuts[1:])]
        lanes = [i for i in range(lo,hi) if (i//32)%(scope//32)==0]
        assert sum(issuer_lane_cardinality(support,c) for c in cells)==len(lanes)
        assert support.count == len({i//32 for i in lanes})


def test_singleton_yz_axes_preserve_support_identity():
    a=barrier();tx=t.Var('tx','int32');ty=t.Var('ty','int32');tz=t.Var('tz','int32')
    inv,_=collect(block([a],binding(tx,'threadIdx.x',128,binding(ty,'threadIdx.y',1,
        binding(tz,'threadIdx.z',1,t.Evaluate(tile(a)))))))
    effect=next(e for e in inv.effects if e.kind=='expect_transaction')
    support=issuer_support(effect,inv)
    axes=tuple(a for a in effect.domain.axes if a.execution=='thread')
    box=ParticipantBox(axes,tuple((a.start,a.start+a.extent) for a in axes))
    assert support.count==1 and issuer_lane_cardinality(support,box)==32


def test_different_issuer_generations_do_not_split_or_duplicate_aggregate():
    original=seed(64,32)
    refs=tuple(replace(r,cases=tuple(replace(c,generation=c.generation+t.IntImm('int64',1))
               for c in r.cases)) if r.family.participants.intervals[0][0]>=32 else r
               for r in original.references)
    output=collect_transaction_obligations(replace(original,references=refs))
    a,=output.associations
    assert not a.cases and eval_at(a.residual)==1
    assert len(output.obligations)==2
    assert number(output.obligations[0].amount.aggregate_bytes)==64


def test_missing_knowledge_reference_does_not_veto_known_alternative():
    original=seed()
    absent=replace(original.references[0],cases=(),residual=None,gaps=('local_uninterpreted',))
    output=collect_transaction_obligations(replace(original,references=original.references+(absent,)))
    a,=output.associations
    assert association_values(a)=={(0,0)} and eval_at(a.residual)==0
    assert 'local_uninterpreted' in a.gaps


def test_duplicate_witnesses_do_not_duplicate_ledger_rows():
    original=seed()
    output=collect_transaction_obligations(replace(original,references=original.references*3))
    assert len(output.obligations)==2 and len(output.associations)==1
    assert association_values(output.associations[0])=={(0,0)}


def test_conditional_conflict_only_removes_overlap():
    original=build(protocol(rounds=6,slots=1))
    ref,=original.references
    k=next(a.variable for a in ref.family.domain.axes if a.execution=='temporal')
    bad=replace(ref,cases=tuple(replace(c,generation=c.generation+t.IntImm('int64',1),
        condition=t.And(c.condition,k>=3)) for c in ref.cases))
    output=collect_transaction_obligations(replace(original,references=(ref,bad)))
    a,=output.associations
    for i in range(6):
        assert association_values(a,k=i)==({(0,i)} if i<3 else set())
        assert eval_at(a.residual,k=i)==(0 if i<3 else 1)


def test_known_prefix_retained_when_next_arrival_is_missing():
    a,b=barrier('a',1),barrier('b',1);tx=t.Var('tx','int32');k=t.Var('k','int32')
    body=t.SeqStmt([wait(b,0,1-k%2),arrive(a),wait(a,0,k%2),expect(a),arrive(b)])
    original=build(block([a,b],binding(tx,'threadIdx.x',32,loop(k,4,body))))
    output=collect_transaction_obligations(original)
    source,=output.associations
    for i in range(4):
        assert association_values(source,k=i)==({(0,i+1)} if i<3 else set())
        assert eval_at(source.residual,k=i)==(i==3)


def test_unknown_amount_does_not_erase_known_association():
    original=seed()
    record=original.facts.copies[0]
    changed=replace(record,amount=replace(record.amount,aggregate_bytes=None,gaps=('unknown_amount',)))
    result=replace(original,facts=replace(original.facts,copies=(changed,)),
        references=tuple(replace(r,transaction=changed) for r in original.references))
    output=collect_transaction_obligations(result)
    assert association_values(output.associations[0])=={(0,0)}
    assert output.obligations[0].amount.aggregate_bytes is None
    assert output.obligations[0].amount.gaps==('unknown_amount',)


def test_explicit_expect_is_additional_and_distinct_copies_stay_distinct():
    original=seed(copies=2,explicit=True)
    output=collect_transaction_obligations(original)
    assert not output.gaps,[g.reason for g in output.gaps]
    assert len(output.associations)==3 and len(output.obligations)==5
    assert len({id(a.transaction) for a in output.associations})==3
    adds=[o for o in output.obligations if o.kind=='expected_byte_addition']
    assert [number(o.amount.aggregate_bytes) for o in adds]==[32,32,1024]


@pytest.mark.parametrize('physical',[False,True])
def test_unowned_or_physical_case_coordinates_are_not_captured(physical):
    original=seed();ref=original.references[0]
    variable=(next(a.variable for a in ref.family.domain.axes if a.execution=='thread')
              if physical else t.Var('tx','int32'))
    bad=replace(ref,cases=tuple(replace(c,generation=t.Cast('int64',variable)) for c in ref.cases))
    output=collect_transaction_obligations(replace(original,references=(bad,)+original.references[1:]))
    a,=output.associations
    assert not a.cases and 'transaction_reference_free_or_physical_coordinate' in a.gaps


def test_nested_epoch_axes_with_same_name_are_preserved():
    outer=t.Var('i','int32');inner=t.Var('i','int32');tx=t.Var('tx','int32');a=barrier(slots=1)
    body=block([a],t.IfThenElse(tx<32,t.SeqStmt([expect(a),arrive(a)]),wait(a)))
    original=build(binding(tx,'threadIdx.x',64,loop(outer,2,loop(inner,3,body))))
    output=collect_transaction_obligations(original)
    assert not output.gaps,[g.reason for g in output.gaps]
    source,=output.associations
    assert len(source.cases[0].cohort.epoch_axes)==2
    condition=source.cases[0].condition
    for i in (-1,0,1,2):
        for j in (-1,0,1,2,3):
            value=t.stmt_functor.substitute(condition,{outer:t.IntImm('int32',i),inner:t.IntImm('int32',j)})
            assert int(tvm.arith.Analyzer().simplify(value))==int(0<=i<2 and 0<=j<3)


def test_billion_rounds_are_relational_not_a_sum_of_static_families():
    output=collect_transaction_obligations(build(protocol(rounds=10**9,slots=2,start=3)))
    assert not output.gaps,[g.reason for g in output.gaps]
    assert len(output.obligations)==1 and len(output.associations[0].cases)<30
    source=output.associations[0]
    assert association_values(source,k=999999999)=={(0,499999998)}
    assert number(output.obligations[0].amount.aggregate_bytes)==1024


def test_zero_issuer_does_not_create_generation_by_empty_conjunction():
    a=barrier(slots=1);tx=t.Var('tx','int32')
    original=build(block([a],binding(tx,'threadIdx.x',128,t.IfThenElse(
        t.And(tx>=33,tx<64),t.Evaluate(tile(a,leader=128)),None))))
    output=collect_transaction_obligations(original)
    source,=output.associations
    assert source.support.count==0 and not source.cases
    assert eval_at(source.residual)==0
    assert all(number(o.amount.aggregate_bytes)==0 for o in output.obligations)


def test_unknown_slot_does_not_erase_other_slot_of_same_source():
    original=build(protocol(rounds=8,slots=2))
    refs=tuple(replace(r,cases=(),residual=None) if r.family.slot==0 else r
               for r in original.references)
    output=collect_transaction_obligations(replace(original,references=refs))
    a,=output.associations
    for i in range(8):
        assert association_values(a,k=i)==({(1,i//2)} if i%2 else set())
        assert eval_at(a.residual,k=i)==int(i%2==0)
    assert len(output.obligations)==1


def test_repeated_copy_source_instances_map_to_one_generation_without_summing():
    a=barrier(slots=1);tx=t.Var('tx','int32');k=t.Var('k','int32')
    producer=t.SeqStmt([loop(k,7,t.Evaluate(tile(a,leader=32))),arrive(a)])
    original=build(block([a],binding(tx,'threadIdx.x',64,t.IfThenElse(tx<32,producer,wait(a)))))
    output=collect_transaction_obligations(original)
    assert not output.gaps,[g.reason for g in output.gaps]
    source,=output.associations
    assert len(output.obligations)==2
    for i in range(7):
        assert association_values(source,k=i)=={(0,0)}
    assert all(number(o.amount.aggregate_bytes)==32 for o in output.obligations)


def test_same_printed_barriers_remain_separate_ledger_sources():
    a,b=barrier('bar',1),barrier('bar',1);tx=t.Var('tx','int32')
    producer=t.SeqStmt([expect(a),expect(b),arrive(a),arrive(b)])
    consumer=t.SeqStmt([wait(a),wait(b)])
    original=build(block([a,b],binding(tx,'threadIdx.x',64,t.IfThenElse(tx<32,producer,consumer))))
    output=collect_transaction_obligations(original)
    assert not output.gaps,[g.reason for g in output.gaps]
    assert len(output.associations)==2 and len(output.obligations)==2
    assert output.associations[0].cases[0].cohort.identity is not output.associations[1].cases[0].cohort.identity


def test_unsafe_intermediate_is_checked_inside_boolean_relation():
    original=seed();ref=original.references[0]
    wrapped=t.Add(t.IntImm('int8',120),t.IntImm('int8',120))
    condition=t.Or(t.const(True,'bool'),t.EQ(wrapped,t.IntImm('int8',0)))
    bad=replace(ref,cases=tuple(replace(c,condition=condition) for c in ref.cases))
    output=collect_transaction_obligations(replace(original,references=(bad,)+original.references[1:]))
    assert not output.associations[0].cases
    assert 'transaction_reference_expression_not_interpreted' in output.associations[0].gaps


@pytest.mark.parametrize('name',['gemm','gqa','gelu','sum'])
def test_frozen_sources_keep_amounts_and_generation_relations(name):
    inv,p=frozen_inventory(name)
    original=build(inventory=inv,participants=p)
    output=collect_transaction_obligations(original)
    assert not output.gaps,[g.reason for g in output.gaps]
    assert output.generations.facts.participants is p
    if name in ('gelu','sum'):
        assert not output.associations and not output.obligations
        return
    assert len(output.obligations)==2*len(original.facts.copies)
    expected=[16384,16384] if name=='gemm' else [8192,8192,16384,16384]
    assert sorted(number(a.transaction.amount.aggregate_bytes) for a in output.associations)==sorted(expected)
    for a in output.associations:
        assert eval_at(a.residual)==0
        label=next(str(d.buffer.name) for d in inv.declarations if d.identity is a.cases[0].cohort.identity)
        if name=='gemm':
            for k in (0,1,2,3,63,127):
                assert association_values(a,ki=k)=={(k%3,k//3)}
        elif label=='q_bar':
            assert association_values(a)=={(0,0)}
        else:
            for k in (0,1,2,3,63):
                assert association_values(a,k=k)=={(k%2,k//2)}
