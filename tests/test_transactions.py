"""Transaction bytes retain source identity, not a completed barrier protocol."""
from dataclasses import replace

import pytest
pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.dependencies.transactions import interpret_transactions, payload_bytes
from tilesight_for_tilelang.semantics.dependencies.recursive import root_domain
from test_sync_facts import barrier, block, call, collect, frozen_inventory
from test_recursive_kernel_context import binding
from test_recursive_scalar_state import loop

t = tvm.tirx


def tile(b, *, extent=16, offset=0, dtype='float16', leader=128, annotation=None):
    src = t.decl_buffer((1024,), dtype, name='G', scope='global')
    dst = t.decl_buffer((2048,), dtype, name='S', scope='shared')
    def region(buf, mode):
        return call('tl.tileop.region', buf[offset], mode, extent)
    ann = {'barrier': b[0], 'leader_scope_threads': t.IntImm('int32', leader)}
    ann.update(annotation or {})
    return call('tl.tileop.tma_copy', region(src, 1), region(dst, 2), annotations=ann)


def run(body, *, threads=128, tx=None, b=None):
    tx = tx if tx is not None else t.Var('tx', 'int32')
    b = b if b is not None else barrier()
    inventory, participants = collect(block([b], binding(tx, 'threadIdx.x', threads, body(b, tx))))
    return interpret_transactions(inventory, participants)


def number(expr, bindings=None):
    assert expr is not None
    if bindings:
        expr = t.stmt_functor.substitute(expr, {v: t.IntImm(v.dtype, n) for v,n in bindings.items()})
    return int(tvm.arith.Analyzer().simplify(expr))


@pytest.mark.parametrize('dtype,bits', [('float16',16), ('float32',32)])
def test_payload_uses_logical_region_not_allocation_or_offset(dtype, bits):
    result = run(lambda b,tx: t.Evaluate(tile(b,extent=17,offset=128,dtype=dtype)))
    assert not result.gaps, [g.reason for g in result.gaps]
    record, = result.copies
    assert record.expectation.kind == 'expect_transaction'
    assert record.completion.kind == 'transaction_complete'
    assert record.expectation.effect_index != record.completion.effect_index
    assert record.owner is result.participants.owners[0]
    assert record.amount.issuer_count == 1
    assert number(record.amount.aggregate_bytes) == (17*bits+7)//8


@pytest.mark.parametrize('elements',[16,17])
def test_unpacked_fp4_payload_conversion_without_requiring_runtime_dtype(elements):
    # Pinned source defines this rule; installed TVM FFI cannot construct this
    # newer dtype. This tests the conversion, not an FP4 kernel capture.
    value=payload_bytes(t.IntImm('int64',elements),'float4_e2m1_unpacked',root_domain())
    assert number(value)==(elements*4+7)//8


def test_reference_cells_do_not_repeat_copy_but_distinct_copies_stay_distinct():
    b=barrier();tx=t.Var('tx','int32')
    stmt=block([b],binding(tx,'threadIdx.x',128,t.SeqStmt([
        t.Evaluate(tile(b)),t.IfThenElse(tx<64,t.Evaluate(1),t.Evaluate(2)),
        t.Evaluate(tile(b))])))
    inv, participants=collect(stmt)
    result=interpret_transactions(inv,participants)
    assert not result.gaps
    assert len(result.copies)==2
    assert result.copies[0].owner is not result.copies[1].owner
    assert [number(c.amount.aggregate_bytes) for c in result.copies]==[32,32]
    repeated=interpret_transactions(replace(inv,effects=inv.effects+inv.effects),participants)
    assert len(repeated.copies)==2


@pytest.mark.parametrize('leader,issuers',[(32,4),(64,2),(128,1)])
def test_implicit_issuer_count_is_not_full_thread_count(leader,issuers):
    result=run(lambda b,tx:t.Evaluate(tile(b,leader=leader)))
    assert not result.gaps
    amount=result.copies[0].amount
    assert amount.issuer_count==issuers
    assert number(amount.aggregate_bytes)==32*issuers


@pytest.mark.parametrize('single', [False,True])
def test_explicit_expect_has_its_own_domain_and_no_implicit_election(single):
    def body(b,tx):
        stmt=t.Evaluate(call('tl.mbarrier_expect_tx',b[0],32))
        return t.IfThenElse(tx==0,stmt,None) if single else stmt
    result=run(body)
    assert not result.gaps
    assert not result.copies
    amount=result.expectations[0].amount
    assert amount.issuer_count==(1 if single else 128)
    assert number(amount.aggregate_bytes)==32*(1 if single else 128)


def test_arrive_expect_keeps_count_and_bytes_separate():
    result=run(lambda b,tx:t.Evaluate(call('tirx.ptx_arrive_barrier_expect_tx',b[0],32)))
    assert not result.gaps
    assert len(result.expectations)==1
    assert [e.kind for e in result.inventory.effects]==['expect_transaction','arrive']
    assert number(result.expectations[0].amount.aggregate_bytes)==4096


@pytest.mark.parametrize('implicit',[False,True])
def test_nonuniform_amount_is_preserved_without_a_guessed_sum(implicit):
    def body(b,tx):
        return t.Evaluate(tile(b,extent=tx+1) if implicit else
                          call('tl.mbarrier_expect_tx',b[0],tx+1))
    result=run(body)
    amount=(result.copies if implicit else result.expectations)[0].amount
    assert amount.expression is not None and amount.aggregate_bytes is None
    assert 'transaction_amount_not_uniform' in amount.gaps


def test_loop_expression_preserves_coordinates_without_trip_multiplication():
    k=t.Var('k','int32')
    result=run(lambda b,tx:loop(k,10**9,t.Evaluate(tile(b,extent=k+1)),start=3))
    assert not result.gaps, [g.reason for g in result.gaps]
    assert len(result.copies)==1
    amount=result.copies[0].amount
    assert number(amount.aggregate_bytes,{k:3})==8
    assert number(amount.aggregate_bytes,{k:999999999})==2000000000


@pytest.mark.parametrize('mode',['missing','different'])
def test_missing_or_inconsistent_endpoint_is_not_silently_paired(mode):
    result=run(lambda b,tx:t.Evaluate(tile(b)))
    inv=result.inventory
    effects=inv.effects[:-1] if mode=='missing' else (
        inv.effects[0],replace(inv.effects[1],slot=t.IntImm('int32',1)))
    new=interpret_transactions(replace(inv,effects=effects),result.participants)
    assert len(new.copies)==1 and new.copies[0].gaps
    assert new.copies[0].amount.aggregate_bytes is None


@pytest.mark.parametrize('where',['extent','index','expect'])
def test_unsafe_original_narrowing_is_not_hidden_by_cancellation(where):
    def body(b,tx):
        narrow=t.Cast('int8',tx+120)
        hidden=t.Sub(narrow,narrow)+16
        stmt=(tile(b,extent=hidden) if where=='extent' else tile(b,offset=hidden)
              if where=='index' else call('tl.mbarrier_expect_tx',b[0],hidden))
        return t.Evaluate(stmt)
    result=run(body)
    amount=(result.expectations if where=='expect' else result.copies)[0].amount
    assert amount.aggregate_bytes is None and amount.gaps


def test_cluster_annotation_is_not_given_single_cta_bytes():
    result=run(lambda b,tx:t.Evaluate(tile(b,annotation={'cluster_size':t.IntImm('int32',2)})))
    assert result.copies[0].amount.aggregate_bytes is None
    assert 'transaction_cluster_payload_not_interpreted' in result.copies[0].amount.gaps


def test_known_load_still_checks_original_index():
    result=run(lambda b,tx:t.Evaluate(tile(b)))
    inv=result.inventory
    domain=inv.effects[0].domain
    tx=next(a.variable for a in domain.axes if a.execution=='thread')
    flags=t.decl_buffer((1,),'int32',name='flags')
    domain.expression_context.contents[flags.data]=((1,),[16])
    narrow=t.Cast('int8',tx+120)
    unsafe=t.Cast('int32',t.Sub(narrow,narrow))
    load=t.BufferLoad(flags,[unsafe])
    old=inv.effects[0].operands
    changed=tuple(call('tl.tileop.region',r.args[0],r.args[1],load) for r in old)
    altered=replace(inv,effects=tuple(replace(e,operands=changed) for e in inv.effects))
    new=interpret_transactions(altered,result.participants)
    assert new.copies[0].amount.aggregate_bytes is None
    assert 'load_index_or_predicate_not_interpreted' in new.copies[0].amount.gaps


def test_explicit_symbolic_amount_and_effective_single_thread():
    k=t.Var('k','int32')
    result=run(lambda b,tx:loop(k,5,t.IfThenElse(tx==7,
        t.Evaluate(call('tl.mbarrier_expect_tx',b[0],k+tx+1)),None),start=3))
    assert not result.gaps, [g.reason for g in result.gaps]
    amount=result.expectations[0].amount
    assert amount.issuer_count==1
    assert number(amount.aggregate_bytes,{k:3})==11


def test_uint32_instruction_operand_is_not_silently_truncated():
    result=run(lambda b,tx:t.Evaluate(call('tl.mbarrier_expect_tx',b[0],t.IntImm('int64',2**32))))
    amount=result.expectations[0].amount
    assert amount.aggregate_bytes is None
    assert 'transaction_byte_operand_uint32_conversion_not_interpreted' in amount.gaps


def test_restricted_producer_uses_absolute_issuer_coordinates():
    result=run(lambda b,tx:t.IfThenElse(tx>=128,t.Evaluate(tile(b,leader=128)),None),threads=256)
    assert not result.gaps
    assert result.copies[0].amount.issuer_count==1
    assert number(result.copies[0].amount.aggregate_bytes)==32


def test_slot_and_original_owner_do_not_merge_distinct_allocations():
    a,b=barrier('same'),barrier('same')
    tx=t.Var('tx','int32')
    inv,participants=collect(block([a,b],binding(tx,'threadIdx.x',128,
        t.SeqStmt([t.Evaluate(tile(a)),t.Evaluate(tile(b))]))))
    result=interpret_transactions(inv,participants)
    assert not result.gaps and len(result.copies)==2
    assert result.copies[0].effect.identity!=result.copies[1].effect.identity
    assert result.copies[0].owner is not result.copies[1].owner


@pytest.mark.parametrize('name',['gemm','gqa','gelu','sum'])
def test_frozen_original_transactions_and_payloads(name):
    inv,participants=frozen_inventory(name)
    result=interpret_transactions(inv,participants)
    assert not result.gaps, [g.reason for g in result.gaps]
    assert result.participants is participants
    payloads=[number(c.amount.per_issuer_bytes) for c in result.copies]
    if name=='gemm':
        assert payloads==[16384,16384]
    elif name=='gqa':
        assert payloads.count(8192)==2
        assert all(n in (8192,16384) for n in payloads)
    else:
        assert not payloads and not result.expectations
