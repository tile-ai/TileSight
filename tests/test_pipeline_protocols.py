"""Nonadjacent group ownership and named-domain protocol boundaries."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_protocols import (
    ProtocolEvent, analyze_protocols)
from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_participants import ParticipantDomain
from tilesight_for_tilelang.semantics.dependency_pass.geometry import Box


def domain(lo=0, hi=128):
    return ParticipantDomain(('threadIdx.x',), Box(((lo,hi),)), True, lo==0 and hi==128)


def event(name, kind='ordinary', *, d=None, args=(), implicit=False, memory=False, supported=True):
    return ProtocolEvent(name, name, d or domain(), args, kind, implicit, memory,
                         ordinary_supported=supported and kind == 'ordinary')


def edge_set(result):
    return {(e.source,e.target,e.distance) for e in result.relations}


def test_nonadjacent_multicopy_commit_and_wait_suffix():
    es=(event('A','submit'),event('B','submit'),event('commit','commit'),
        event('compute'),event('C','submit',implicit=True),event('wait1','wait',args=(1,)),
        event('wait0','wait',args=(0,)))
    r=analyze_protocols(es);pairs=edge_set(r)
    assert ('A','wait1',0) in pairs and ('B','wait1',0) in pairs
    assert ('C','wait1',0) not in pairs and ('C','wait0',0) in pairs
    assert r.entry_requirements and all(x['initial_queue']=='unspecified' for x in r.entry_requirements)


def test_empty_commit_advances_ordinal_and_wait_does_not_cover_open_group():
    es=(event('A','submit',implicit=True),event('empty','commit'),
        event('B','submit'),event('wait','wait',args=(1,)))
    r=analyze_protocols(es)
    assert ('A','wait',0) in edge_set(r) and ('B','wait',0) not in edge_set(r)
    assert any(x.get('uncommitted')==('B',) for x in r.exit_requirements)
    closed=analyze_protocols(es,cross_round=True,invariant_endpoints=[e.endpoint for e in es],trip_count=8)
    assert ('B','async_uncommitted_across_iteration') in closed.diagnostics


def test_wait_one_requires_next_round_and_respects_finite_domain():
    es=(event('A','submit',implicit=True),event('wait','wait',args=(1,)))
    assert ('A','wait',0) not in edge_set(analyze_protocols(es))
    r=analyze_protocols(es,cross_round=True,invariant_endpoints=('A','wait'),trip_count=8)
    assert ('A','wait',1) in edge_set(r)
    assert not analyze_protocols(es,cross_round=True,invariant_endpoints=('A','wait'),trip_count=1).relations


def test_wait_more_than_groups_can_span_multiple_rounds():
    es=(event('A','submit',implicit=True),event('wait','wait',args=(3,)))
    r=analyze_protocols(es,cross_round=True,invariant_endpoints=('A','wait'),trip_count=8)
    assert ('A','wait',3) in edge_set(r)
    r=analyze_protocols(es,cross_round=True,invariant_endpoints=('A','wait'),trip_count=3)
    assert not r.relations


def test_no_groups_means_external_requirement_not_fabricated_completion():
    r=analyze_protocols((event('wait','wait',args=(0,)),))
    assert not r.relations and r.entry_requirements
    assert r.exit_requirements[0]['status']=='external_prefix_only'


def test_domain_mismatch_never_completes_other_issuer_copy():
    es=(event('A','submit',d=domain(0,128),implicit=True),
        event('wait','wait',d=domain(0,64),args=(0,)))
    r=analyze_protocols(es)
    assert not r.relations and r.diagnostics


def named(name, barrier=3, count=64, d=None):
    return event(name,'named_barrier',args=(SimpleNamespace(value='shared'),barrier,count),d=d or domain(0,64))


def test_named_barrier_releases_own_domain_and_keeps_physical_id():
    es=(event('own_write',d=domain(0,64),memory=True),
        event('other_write',d=domain(64,128),memory=True),named('b'),
        event('own_read',d=domain(0,64),memory=True),event('other_read',d=domain(64,128),memory=True))
    r=analyze_protocols(es);pairs=edge_set(r)
    assert ('own_write','b',0) in pairs and ('b','own_read',0) in pairs
    assert not any('other' in a or 'other' in b for a,b,_ in pairs)
    assert r.records[0]['barrier_id']==3
    closed=analyze_protocols(es,cross_round=True,invariant_endpoints=('b',),trip_count=8)
    assert ('b','b',1) in edge_set(closed)
    assert ('own_read','b',1) in edge_set(closed)


def test_named_same_id_different_domain_is_not_hidden_as_independent_barrier():
    es=(named('a'),named('b',d=domain(64,128)))
    r=analyze_protocols(es)
    assert not r.relations and len(r.diagnostics)==2
    es=(named('a'),named('b',barrier=4,d=domain(64,128)))
    assert not analyze_protocols(es).diagnostics


def test_named_count_and_conditional_protocol_remain_local_findings():
    assert analyze_protocols((named('a',count=128),)).diagnostics
    e=replace(named('a'),pending='protocol_conditional_or_operand_order_unresolved')
    assert analyze_protocols((e,)).diagnostics


def test_named_zero_mixed_with_full_cta_sync_retains_local_limitation():
    ordinary=replace(event('cta'),name='tirx.tvm_storage_sync',args=(SimpleNamespace(value='shared'),))
    result=analyze_protocols((ordinary,named('named',barrier=0)))
    assert {('cta','named_barrier_zero_mixed_with_cta_sync'),
            ('named','named_barrier_zero_mixed_with_cta_sync')} <= set(result.diagnostics)
    assert not result.relations
    assert not analyze_protocols((ordinary,named('named',barrier=3))).diagnostics


def test_named_barrier_projects_overlapping_larger_operation_domain():
    es=(event('write', memory=True), named('b'), event('read', memory=True))
    result=analyze_protocols(es)
    assert {('write','b',0),('b','read',0)} <= edge_set(result)
    assert not result.diagnostics
    assert any(r.get('assumption')=='whole_endpoint_for_overlapping_participant_subset'
               for r in result.records)
    assert all(e.decisions for e in result.relations)
    closed=analyze_protocols(es,cross_round=True,invariant_endpoints=('b',),trip_count=8)
    assert {('read','b',1),('b','write',1)} <= edge_set(closed)
    assert all(e.decisions for e in closed.relations if e.source != e.target)


def test_named_barrier_conservatively_orders_contained_possible_memory():
    possible=replace(domain(0,64),definite=False,full_cta=False,
                     reasons=('symbolic_participation',))
    es=(event('write',d=possible,memory=True),named('b'),event('read',d=possible,memory=True))
    result=analyze_protocols(es)
    assert {('write','b',0),('b','read',0)} <= edge_set(result)
    assert not result.diagnostics and all(e.decisions for e in result.relations)
    assert all(not e.domain.definite for e in (es[0],es[2]))
    closed=analyze_protocols(es,cross_round=True,invariant_endpoints=('b',),trip_count=8)
    assert {('read','b',1),('b','write',1)} <= edge_set(closed)
    assert all(e.decisions for e in closed.relations if e.source!=e.target)
    assert any(r.get('reason')=='possible_participant_envelope_contained_in_exact_named_barrier' for r in result.records)


@pytest.mark.parametrize('name,memory', [('Add', False), ('load', True), ('store', True)])
def test_supported_release_semantics_are_independent_of_membership_precision(name, memory):
    exact=domain(0,64)
    possible=replace(exact,definite=False,full_cta=False,reasons=('symbolic_condition',))
    precise=analyze_protocols((named('b'),event(name,d=exact,memory=memory)))
    assumed=analyze_protocols((named('b'),event(name,d=possible,memory=memory)))
    assert edge_set(precise)==edge_set(assumed)=={('b',name,0)}
    assert not precise.diagnostics and not assumed.diagnostics
    assert not precise.relations[0].decisions and assumed.relations[0].decisions
    assert possible.definite is False and possible.reasons==('symbolic_condition',)
    assert all(not d.establishes_coverage for e in assumed.relations for d in e.decisions)


@pytest.mark.parametrize('d', [replace(domain(64,128),definite=False),
    replace(domain(0,0),definite=False,empty=True)])
def test_known_disjoint_or_inactive_membership_needs_no_approximation(d):
    result=analyze_protocols((named('b'),event('unknown',d=d,supported=False)))
    assert not result.relations and not result.diagnostics


def test_ordinary_default_does_not_establish_known_operation_semantics():
    possible=replace(domain(0,64),definite=False)
    result=analyze_protocols((named('b'),event('unknown_call',d=possible,supported=False)))
    assert not result.relations
    assert ('unknown_call','protocol_access_participants_unresolved') in result.diagnostics


def test_projection_provenance_is_scoped_to_direction_and_round():
    possible=replace(domain(0,64),definite=False)
    es=(event('Add',d=possible),named('b'),event('store',d=possible,memory=True))
    same=analyze_protocols(es)
    closed=analyze_protocols(es,cross_round=True,invariant_endpoints=('b',),trip_count=8)
    assert ('Add','b',0) not in edge_set(same)  # Arithmetic is not pre-barrier memory.
    assert ('b','Add',1) in edge_set(closed)
    for result in (same,closed):
        records=[r for r in result.records if r['mechanism']=='participant_projection']
        assert {(r['source'],r['target'],r['distance']) for r in records} == {
            (e.source,e.target,e.distance) for e in result.relations if e.decisions}
        assert all(not e.decisions for e in result.relations if e.source==e.target)
    assert not analyze_protocols(es,cross_round=True,invariant_endpoints=('b',),trip_count=1).records


@pytest.mark.parametrize('d', [replace(domain(0,128),definite=False),
    replace(domain(0,64),definite=False,reliable=False),
    ParticipantDomain(('threadIdx.x',),None,False,False)])
def test_unknown_or_partially_overlapping_possible_access_stays_unresolved(d):
    result=analyze_protocols((event('write',d=d,memory=True),named('b')))
    assert ('write','b',0) not in edge_set(result)
    assert ('write','protocol_access_participants_unresolved') in result.diagnostics


def test_possible_participants_do_not_relax_async_or_collective_requirements():
    possible=replace(domain(),definite=False,full_cta=False)
    es=(event('copy','submit',implicit=True),event('wait','wait',args=(0,)),
        event('read',d=possible,memory=True))
    result=analyze_protocols(es)
    assert ('wait','read',0) not in edge_set(result)
    assert ('read','protocol_access_participants_unresolved') in result.diagnostics
    result=analyze_protocols((named('b'),event('shuffle','collective',d=possible)))
    assert ('b','shuffle',0) not in edge_set(result)


def test_different_domain_frames_are_pending_not_proven_disjoint():
    other=ParticipantDomain(('threadIdx.y',), Box(((0,64),)), True, False)
    result=analyze_protocols((event('write',d=other,memory=True),named('barrier')))
    assert ('write','protocol_domain_comparison_unresolved') in result.diagnostics
    result=analyze_protocols((event('copy','submit',implicit=True),event('wait','wait',d=other,args=(0,))))
    assert result.diagnostics and not result.relations


def test_first_commit_preserves_external_uncommitted_group_requirement():
    for first in (event('commit','commit'), event('copy','submit',implicit=True)):
        result=analyze_protocols((first,event('wait','wait',args=(0,))))
        requirement=next(r for r in result.entry_requirements
                         if r['requirement']=='entry_uncommitted_group')
        assert requirement['endpoint']==first.endpoint
        assert requirement['captured_by_group']==1


@needs_tilelang
def test_native_async_copy_implicit_commit_and_nonadjacent_wait():
    from test_pipeline_native import native, run, ids
    from test_operation_work import region
    tvm,t=native();thread=t.IterVar(tvm.ir.Range(0,128),t.Var('tx','int32'),t.IterVar.ThreadIndex,'threadIdx.x')
    a=t.decl_buffer((128,),'float32');s=t.decl_buffer((128,),'float32',scope='shared')
    copy=t.Evaluate(t.call_intrin('handle',tvm.ir.Op.get('tl.tileop.async_copy'),region(a),region(s)))
    wait=t.Evaluate(t.call_intrin('handle','tirx.ptx_wait_group',0))
    _,same,_=run(t.SeqStmt([copy,t.Evaluate(t.IntImm('int32',1)),wait,t.Evaluate(s[0])]),thread=thread)
    source=ids(same,'tl.tileop.async_copy')[0];target=ids(same,'tirx.ptx_wait_group')[0]
    assert (source,target,0) in edge_set(same.protocols)
    assert not same.protocols.diagnostics


@needs_tilelang
def test_native_named_barrier_has_exact_thread_subset():
    from test_pipeline_native import native, run
    tvm,t=native();tx=t.Var('tx','int32')
    thread=t.IterVar(tvm.ir.Range(0,128),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    s=t.decl_buffer((128,),'float32',scope='shared')
    barrier=t.Evaluate(t.call_intrin('int32','tirx.tvm_storage_sync','shared',3,64))
    stmt=t.IfThenElse(tx<64,t.SeqStmt([t.BufferStore(s,t.FloatImm('float32',1),[tx]),barrier,t.Evaluate(s[tx])]),None)
    _,same,_=run(stmt,thread=thread)
    assert not same.protocols.diagnostics
    assert any(r.get('barrier_id')==3 for r in same.protocols.records)


@needs_tilelang
def test_native_pipeline_managed_async_annotation_is_retained():
    from test_pipeline_native import native, run, ids
    from test_operation_work import region
    tvm,t=native();thread=t.IterVar(tvm.ir.Range(0,128),t.Var('tx','int32'),t.IterVar.ThreadIndex,'threadIdx.x')
    a=t.decl_buffer((128,),'float32');s=t.decl_buffer((128,),'float32',scope='shared')
    call=t.Call('handle',tvm.ir.Op.get('tl.tileop.async_copy'),[region(a),region(s)],
                annotations={'no_implicit_async_commit_wait':t.IntImm('int32',1)})
    wait=t.Evaluate(t.call_intrin('handle','tirx.ptx_wait_group',0))
    _,same,_=run(t.SeqStmt([t.Evaluate(call),wait]),thread=thread)
    source=ids(same,'tl.tileop.async_copy')[0]
    captured=next(e for e in same.protocol_events if e.endpoint==source)
    assert not captured.implicit_commit
    assert (source,'async_copy_mechanism_unresolved') in same.protocols.diagnostics
    assert not same.protocols.relations
