"""Finite protocol evidence, real planned-IR variants, and public target edges."""

from dataclasses import replace
from collections import Counter
from functools import lru_cache

import pytest

from conftest import example_profile, example_request, needs_tilesight
from tilesight_for_tilelang.errors import Refusal
from protocol_observation import emit_diagnostic
from tilesight_for_tilelang.semantics.protocols import (
    ProtocolIndex, copy_channels, domain, fields, integer, modular_values,
    protocol_payload, temporal_loop)


@needs_tilesight
@pytest.mark.parametrize('name,count,relations', [('gemm',8,6),('gemm_pipelined',3,0),('gqa',43,24),('gelu',0,0),('sum',0,0)])
def test_real_finite_protocol_accounts_occurrences(name,count,relations):
    profile=example_profile(name)
    assert profile.status=='complete', profile.refusal
    result=profile.emitted.protocol
    assert len(result.coverage)==count and len(result.relations)==relations
    assert {(c.event_id,c.effect_index) for c in result.coverage} == {
        (e.event_id,i) for e in profile.program.source_events for i in range(len(e.effects))}
    assert all(c.treatment in {'represented_by_official_inference','represented_by_explicit_relation',
        'absorbed_by_verified_transformation','outside_timing_model'} for c in result.coverage)
    if name == 'gemm':
        relation, = [r for r in result.relations if r.rule == 'recursive_wgmma_loop_completion']
        assert relation.rule == 'recursive_wgmma_loop_completion'
        assert relation.distance == 1 and relation.source.event == 'done'
        assert all(p.status == 'recursive_consumed' for p in result.queue_projections)
        assert result.barrier_projection.status == 'recursive_consumed'
        assert len(result.barrier_projection.relations) == 5
    if name == 'gemm_pipelined':
        assert result.barrier_projection.status == 'not_selected'
    if name=='gqa':
        assert Counter(r.rule for r in result.relations)=={
            'barrier_generation_handoff':18,'recursive_wgmma_wait_completion':4,'named_finite_boundary_closure':2}
        assert result.barrier_projection.status == 'recursive_consumed'
        assert len(result.barrier_projection.flips) == 2
        payload=protocol_payload(result)
        assert len(payload['boundary_approximations'])==2
        assert all(any(w['source'] is None for w in p['work_changes']) for p in payload['boundary_approximations'])


def source_statement(profile,event):
    from tilesight_for_tilelang.semantics.structure import extract_structure
    found=[]
    def visit(node):
        if node.source==event.source:
            found.append(node.statement)
        for _,child in node.children: visit(child)
    visit(extract_structure(profile.capture.planned.body))
    assert len(found)==1
    return found[0]


def variant_source(profile,event,replacement):
    from tilelang import tvm
    from tilesight_for_tilelang.translate import translate
    original=source_statement(profile,event)
    body=tvm.tirx.stmt_functor.ir_transform(profile.capture.planned.body,None,
        lambda node: replacement(node) if node.same_as(original) else None)
    capture=replace(profile.capture,planned=profile.capture.planned.with_body(body))
    neutral=translate(capture,dict(profile.request['bindings']))
    return neutral, capture


def run_variant(profile,event,replacement):
    from tilesight_for_tilelang.emit import emit_program
    neutral, capture = variant_source(profile,event,replacement)
    return emit_program(neutral,profile.tilesight.sight,residency=1,mechanisms=capture.device.mechanisms)


@needs_tilesight
@pytest.mark.parametrize('variant',['wrong_wait','wrong_named_count','wrong_free_slot','wrong_free_phase',
                                   'missing_initial_arrival','new_effect_between_wait_and_arrival'])
def test_real_gqa_protocol_variants_do_not_silently_pass(variant, monkeypatch):
    from tilelang import tvm
    t=tvm.tirx
    p=example_profile('gqa')
    events=p.program.source_events
    if variant in ('wrong_wait','new_effect_between_wait_and_arrival'):
        event=next(e for e in events if any(f.call=='tl.wait_wgmma' and integer(f.operands[0])==1 for f in e.effects))
    elif variant=='wrong_named_count':
        event=next(e for e in events if any(f.call=='tl.named_barrier_arrive' for f in e.effects))
    elif variant=='missing_initial_arrival':
        event=next(e for e in events if domain(e)==(128,256) and temporal_loop(e) is None
                   and any(f.call=='tl.named_barrier_arrive' for f in e.effects))
    else:
        index=ProtocolIndex(p.program,p.emitted,p.tilesight.sight)
        event=next(c.producer_wait[0] for c in copy_channels(index) if c.producer_wait is not None)
    def change(stmt):
        if variant=='missing_initial_arrival': return t.Evaluate(0)
        if variant=='new_effect_between_wait_and_arrival':
            unknown=t.call_intrin('handle',tvm.ir.Op.get('tl.fence_proxy_async'))
            return t.SeqStmt([stmt,t.Evaluate(unknown)])
        call=stmt.value
        args=list(call.args)
        if variant=='wrong_wait': args[0]=t.IntImm('int32',0)
        elif variant=='wrong_named_count': args[1]=t.IntImm('int32',128)
        elif variant=='wrong_free_slot':
            pointer=args[0]
            args[0]=t.BufferLoad(pointer.buffer,[pointer.indices[0]+1])
        elif variant=='wrong_free_phase': args[1]=t.IntImm('int32',0)
        return t.Evaluate(t.Call(call.dtype,call.op,args,annotations=call.annotations))
    if variant in ('wrong_wait', 'wrong_free_slot', 'wrong_free_phase'):
        emitted = emit_diagnostic(variant_source(p,event,change), monkeypatch)
        projection = emitted.protocol.barrier_projection
        assert projection.status == 'unresolved', projection
        assert projection.gaps and not projection.relations and not projection.removed_slots and not projection.flips
        assert any(c.treatment == 'uninterpreted' for c in emitted.protocol.coverage)
    else:
        with pytest.raises(Refusal): run_variant(p,event,change)


@needs_tilesight
def test_real_gqa_missing_private_initializer_is_not_a_cost_approximation():
    from tilelang import tvm
    p=example_profile('gqa')
    # Select the initializer by the template-only operation's physical output,
    # not its generated name or a source-text match.
    projection=p.emitted.protocol.transformations[0]
    target=next(target for boundary,key,source,target in projection.work_changes
                if source is None and fields(target)['kind']=='elementwise')
    access=next(fields(a) for a in fields(target)['accesses'] if fields(a)['mode']=='write')
    storage=fields(access['storage'])['storage_id']
    event=next(e for e in p.program.source_events if e.call and e.call.name=='tl.tileop.fill'
               and any(fields(fields(a)['storage'])['storage_id']==storage for prod in e.products for a in fields(prod)['accesses']))
    with pytest.raises(Refusal): run_variant(p,event,lambda _:tvm.tirx.Evaluate(0))


@needs_tilesight
def test_real_tma_declared_arrival_count_is_checked():
    from tilelang import tvm
    from tilesight_for_tilelang.translate import translate
    from tilesight_for_tilelang.emit import emit_program
    t=tvm.tirx
    p=example_profile('gemm_pipelined')
    def rewrite(node):
        if isinstance(node,t.SBlock) and 'barrier_init' in node.annotations:
            annotations=dict(node.annotations)
            declarations=dict(annotations['barrier_init'])
            data=next(iter(declarations))
            counts=list(declarations[data]); counts[0]=t.IntImm('int32',2)
            declarations[data]=counts; annotations['barrier_init']=declarations
            return t.SBlock(node.iter_vars,node.reads,node.writes,node.name_hint,node.body,node.init,
                            node.alloc_buffers,node.match_buffers,annotations)
    body=t.stmt_functor.ir_transform(p.capture.planned.body,None,rewrite)
    capture=replace(p.capture,planned=p.capture.planned.with_body(body))
    with pytest.raises(Refusal,match='participant count'):
        emit_program(translate(capture,dict(p.request['bindings'])),p.tilesight.sight,
                     residency=1,mechanisms=capture.device.mechanisms)


@needs_tilesight
def test_modular_proof_rejects_an_unproved_period_even_when_samples_match():
    from tilelang import tvm
    t=tvm.tirx; k=t.Var('k','int32')
    with pytest.raises(Refusal): modular_values(k%2 + k//100,k,2)
    assert modular_values((k+3)%4//2,k,2)==(1,0,0,1)


@needs_tilesight
def test_gqa_barrier_flips_and_two_named_boundary_closures_keep_steady_prediction():
    from tilesight_for_tilelang import backend
    p=example_profile('gqa')
    official=p.emitted.program
    launch=official.launches[0]; loop=launch.body
    assert isinstance(loop,p.tilesight.sight.Loop)
    def without(rules):
        excluded={r.name for r in p.emitted.protocol.relations if r.rule in rules}
        body=replace(loop.body,dependencies=tuple(d for d in loop.body.dependencies if d.name not in excluded))
        return replace(official,launches=(replace(launch,body=replace(loop,body=body)),))
    without_named=without({'named_finite_boundary_closure'})
    arch=backend.arch(p.tilesight)
    timings=[backend.analyze(p.tilesight,q,arch).launch('main').kernel_body_s for q in (without_named,official)]
    assert timings[0]==pytest.approx(0.0004483431869327951,rel=1e-8)
    assert timings[1]==pytest.approx(timings[0],rel=1e-12)


@needs_tilesight
def test_real_tma_data_slot_retiming_keeps_projection_gap_local(monkeypatch):
    from tilelang import tvm
    from tilesight_for_tilelang.translate import translate
    from tilesight_for_tilelang.emit import emit_program
    t=tvm.tirx; p=example_profile('gemm')
    event=next(e for e in p.program.source_events if e.call and e.call.name=='tl.tileop.tma_copy')
    def change(stmt):
        args=list(stmt.value.args); region=args[1]; rargs=list(region.args)
        load=rargs[0]; indices=list(load.indices)
        indices[0]=(temporal_loop(event).variable+1)%3
        rargs[0]=t.BufferLoad(load.buffer,indices)
        args[1]=t.Call(region.dtype,region.op,rargs,annotations=region.annotations)
        return t.Evaluate(t.Call(stmt.value.dtype,stmt.value.op,args,annotations=stmt.value.annotations))
    original=[source_statement(p,e) for e in p.program.source_events
              if e.call and e.call.name=='tl.tileop.tma_copy']
    body=t.stmt_functor.ir_transform(p.capture.planned.body,None,
        lambda node:change(node) if any(node.same_as(stmt) for stmt in original) else None)
    capture=replace(p.capture,planned=p.capture.planned.with_body(body))
    emitted = emit_diagnostic((translate(capture,dict(p.request['bindings'])), capture), monkeypatch)
    # The slot shift changes the canonical operation window, not the source
    # barrier. Keep the unresolved occurrence mapping explicit; do not install
    # an unshifted handoff or partially retire its storage lifetime.
    projection = emitted.protocol.barrier_projection
    assert projection.status == 'unresolved'
    assert projection.gaps == ('barrier_occurrence_mapping_pending',)
    assert not projection.relations and not projection.removed_slots and not projection.flips
    assert any(c.rule == 'recursive_barrier_unresolved' for c in emitted.protocol.coverage)


@needs_tilesight
def test_real_implicit_wait_cannot_erase_previous_async_groups(monkeypatch):
    from tilelang import tvm
    t=tvm.tirx; p=example_profile('gqa')
    event=next(e for e in p.program.source_events if e.call and e.call.name=='tl.tileop.wgmma_gemm'
               and temporal_loop(e) is not None and fields(e.products[0])['accumulate'])
    def change(stmt):
        args=list(stmt.value.args); args[15]=t.IntImm('int32',0)
        return t.Evaluate(t.Call(stmt.value.dtype,stmt.value.op,args,annotations=stmt.value.annotations))
    emitted = emit_diagnostic(variant_source(p,event,change), monkeypatch)
    projection = emitted.protocol.barrier_projection
    assert projection.status == 'unresolved', projection
    assert projection.gaps and not projection.relations and not projection.removed_slots and not projection.flips
    assert any(c.treatment == 'uninterpreted' for c in emitted.protocol.coverage)


@needs_tilesight
def test_real_partial_warpgroup_is_not_validated_by_matching_barrier_count():
    from tilelang import tvm
    from tilesight_for_tilelang.translate import translate
    from tilesight_for_tilelang.emit import emit_program
    t=tvm.tirx; p=example_profile('gemm')
    index=ProtocolIndex(p.program,p.emitted,p.tilesight.sight)
    data=next(c.free_data for c in copy_channels(index) if c.producer_wait is not None)
    thread=next(e.participation.physical_binding for e in p.program.source_events
                if e.call and e.call.name=='tl.tileop.wgmma_gemm')
    def rewrite(node):
        if isinstance(node,t.IfThenElse) and node.else_case is not None:
            return t.IfThenElse(node.condition,node.then_case,t.IfThenElse(thread<192,node.else_case,None))
        if isinstance(node,t.SBlock) and 'barrier_init' in node.annotations:
            annotations=dict(node.annotations); declarations=dict(annotations['barrier_init'])
            for key in list(declarations):
                if key.same_as(data): declarations[key]=[t.IntImm('int32',64) for _ in declarations[key]]
            annotations['barrier_init']=declarations
            return t.SBlock(node.iter_vars,node.reads,node.writes,node.name_hint,node.body,node.init,
                            node.alloc_buffers,node.match_buffers,annotations)
    body=t.stmt_functor.ir_transform(p.capture.planned.body,None,rewrite)
    capture=replace(p.capture,planned=p.capture.planned.with_body(body))
    with pytest.raises(Refusal,match='128-thread warpgroup') as error:
        emit_program(translate(capture,dict(p.request['bindings'])),p.tilesight.sight,
                     residency=1,mechanisms=capture.device.mechanisms)
    assert error.value.code=='SYNC_PROTOCOL_UNPROVEN'


@needs_tilesight
def test_real_boundary_reverse_raw_order_is_not_a_cost_approximation():
    from tilelang import tvm
    from tilesight_for_tilelang.translate import translate
    from tilesight_for_tilelang.emit import emit_program
    t=tvm.tirx; p=example_profile('gqa')
    events=p.program.source_events
    event=next(e for e in events if e.call and e.call.name=='tl.tileop.reduce'
               and temporal_loop(e) is None and domain(e)==(0,128))
    reduce_stmt=source_statement(p,event)
    following=next(e for e in events if e.event_id>event.event_id and isinstance(source_statement(p,e),t.BufferStore))
    store=source_statement(p,following)
    parents=[]
    def find(node):
        if isinstance(node,t.For):
            found=[]
            t.stmt_functor.post_order_visit(node,lambda child:found.append(child) if child.same_as(store) else None)
            if found: parents.append(node)
    t.stmt_functor.post_order_visit(p.capture.planned.body,find)
    element=parents[-1]
    body=t.stmt_functor.ir_transform(p.capture.planned.body,None,
        lambda node:element if node.same_as(reduce_stmt) else reduce_stmt if node.same_as(element) else None)
    capture=replace(p.capture,planned=p.capture.planned.with_body(body))
    with pytest.raises(Refusal,match='boundary source') as error:
        emit_program(translate(capture,dict(p.request['bindings'])),p.tilesight.sight,
                     residency=1,mechanisms=capture.device.mechanisms)
    assert error.value.code=='SYNC_PROTOCOL_UNPROVEN'


@needs_tilesight
def test_protocol_reports_preserve_source_occurrences_and_schedule(tmp_path):
    import copy
    from tilesight_for_tilelang.report import render_html,write_tables
    from tilesight_for_tilelang.semantics.emission import annotate_trace
    p=example_profile('gqa'); payload=p.payload()
    protocol=payload['emission']['protocol']
    assert all(e['source_node'] and e['call'] for e in protocol['effects'])
    for boundary in protocol['boundary_approximations']:
        assert boundary['source_initializations'] and boundary['source_first'] and boundary['source_last']
        assert any(a['source_operation']['accesses'] for a in boundary['source_first'])
    rendered=render_html(payload)
    assert 'Synchronization evidence' in rendered and 'Boundary model assumptions' in rendered
    assert 'Template-prefix completion approximation at iteration 0' in rendered
    assert 'tl.wait_wgmma' in rendered
    paths=write_tables(payload,tmp_path)
    assert {'effects.csv','boundary_assumptions.csv'} <= {path.name for path in paths}
    trace=p.tilesight.sight.perfetto.perfetto_trace(p.result)
    old=copy.deepcopy(trace)
    annotate_trace(trace,p.result,p.emitted)
    assert len(trace['traceEvents'])==len(old['traceEvents'])
    for before,after in zip(old['traceEvents'],trace['traceEvents']):
        assert {k:v for k,v in before.items() if k!='args'} == {k:v for k,v in after.items() if k!='args'}
    assert any(e.get('args',{}).get('adapter_boundary_assumptions') for e in trace['traceEvents'])
    assert any('Template-prefix completion approximation' in a['limitation']
               for e in trace['traceEvents']
               for a in e.get('args',{}).get('adapter_boundary_assumptions',()))


@needs_tilesight
def test_participant_guard_is_proved_from_identity_not_variable_name():
    from tilelang import tvm
    p=example_profile('gemm')
    event=next(e for e in p.program.source_events if e.call and e.call.name=='tl.tileop.wgmma_gemm')
    t=tvm.tirx; other=t.Var(str(event.participation.physical_binding),'int32')
    wrong=replace(event,participation=replace(event.participation,predicate_expressions=(other<256,)))
    with pytest.raises(Refusal,match='participation predicate') as error: domain(wrong)
    assert error.value.code=='SYNC_PROTOCOL_UNPROVEN'


@needs_tilesight
def test_real_effect_between_ready_wait_and_read_is_not_skipped():
    from tilelang import tvm
    t=tvm.tirx; p=example_profile('gqa')
    event=next(e for e in p.program.source_events if temporal_loop(e) is not None
               and domain(e)==(0,128) and any(f.call=='tl.mbarrier_wait_parity' for f in e.effects))
    def change(stmt):
        fence=t.Evaluate(t.call_intrin('handle',tvm.ir.Op.get('tl.fence_proxy_async')))
        return t.SeqStmt([stmt,fence])
    with pytest.raises(Refusal,match='tl.fence_proxy_async.*lacks a checked protocol') as error: run_variant(p,event,change)
    assert error.value.code=='SYNC_PROTOCOL_UNPROVEN'


@needs_tilesight
def test_missing_aggregate_effect_list_does_not_skip_call_fact_validation():
    from tilesight_for_tilelang.semantics.protocols import verify_effects
    p=example_profile('gemm')
    result=verify_effects(replace(p.program,effects=()),p.emitted,p.tilesight.sight)
    assert len(result.coverage)==8


@needs_tilesight
def test_real_loop_tail_wait_is_not_replaced_by_accumulator_recurrence():
    from tilelang import tvm
    t=tvm.tirx; p=example_profile('gemm')
    event=next(e for e in p.program.source_events if e.call and e.call.name=='tl.tileop.wgmma_gemm')
    def change(stmt):
        args=list(stmt.value.args); args[9]=t.const(True,'bool')
        return t.Evaluate(t.Call(stmt.value.dtype,stmt.value.op,args,annotations=stmt.value.annotations))
    emitted=run_variant(p,event,change)
    relations=[r for r in emitted.protocol.relations if r.rule=='recursive_wgmma_loop_completion']
    assert len(relations)==1
    relation=relations[0]
    assert relation.source.operation==relation.target.operation and relation.distance==1
    assert relation.source.event=='done' and relation.target.event=='start'
    assert relation.scope and relation.launch=='main'


@needs_tilesight
def test_real_loop_tail_wait_with_live_groups_is_diagnostic_not_completion(monkeypatch):
    from tilelang import tvm
    t=tvm.tirx; p=example_profile('gemm')
    event=next(e for e in p.program.source_events if any(f.call=='tl.wait_wgmma' for f in e.effects))
    def change(stmt):
        return t.Evaluate(t.Call(stmt.value.dtype,stmt.value.op,[t.IntImm('int32',1)],annotations=stmt.value.annotations))
    emitted = emit_diagnostic(variant_source(p,event,change), monkeypatch)
    result = emitted.protocol
    assert result.barrier_projection.status == 'unresolved'
    assert result.barrier_projection.gaps
    assert result.queue_projections and all(q.status == 'unresolved' and q.reason
                                            for q in result.queue_projections)
    assert any(c.call == 'tl.wait_wgmma' and c.treatment == 'uninterpreted' for c in result.coverage)
    assert not any(r.rule == 'recursive_wgmma_loop_completion' for r in result.relations)


@lru_cache(None)
def catalog_profile(case_id):
    from tools.tileops_cases.core import load_suite,build_source,profile_case
    suite,_=load_suite()
    case=next(case for case in suite['cases'] if case['id']==case_id)
    jit,prim=build_source(case)
    return profile_case(case,jit,prim,None)


@needs_tilesight
@pytest.mark.parametrize('case_id,estimate_us',[
    ('gdn-prefill-output-o-bthd-tl-s8192',49.49723428571428),
    ('gla-fwd-output-s8192',414.3023483612964)])
def test_real_multiple_product_statement_keeps_complete_result(case_id,estimate_us):
    from tilesight_for_tilelang.semantics.protocols import group_frontier
    p=catalog_profile(case_id)
    assert p.status=='complete',p.refusal
    assert p.estimate.kernel_body_s*1e6==pytest.approx(estimate_us,rel=1e-12)
    index=ProtocolIndex(p.program,p.emitted,p.tilesight.sight)
    events=[e for e in p.program.source_events if len(index.by_event.get(e.event_id,()))>1]
    assert events
    for event in events:
        frontier=group_frontier(index,event)
        assert not hasattr(frontier,'last')  # no false aggregate completion endpoint
        assert frontier.first.op.op_id!=frontier.last_issue.op.op_id


@needs_tilesight
@pytest.mark.parametrize('mutation',['order','window','missing_path'])
def test_multiple_product_frontier_requires_actual_internal_issue_path(mutation):
    from tilesight_for_tilelang.semantics.protocols import group_frontier
    p=catalog_profile('gdn-prefill-output-o-bthd-tl-s8192')
    index=ProtocolIndex(p.program,p.emitted,p.tilesight.sight)
    event=next(e for e in p.program.source_events if len(index.by_event.get(e.event_id,()))>1)
    products=index.by_event[event.event_id]
    if mutation=='order':
        index.by_event[event.event_id]=[replace(p,product_index=len(products)-1-i) for i,p in enumerate(products)]
    elif mutation=='window':
        index.by_event[event.event_id]=[replace(products[0],operation=replace(products[0].operation,window=7))]+products[1:]
    else:
        index.actor_issue_covers=lambda *_:False
        index.serial_covers=lambda *_:False
    with pytest.raises(Refusal) as error: group_frontier(index,event)
    assert error.value.code=='SYNC_PROTOCOL_UNPROVEN'


@needs_tilesight
@pytest.mark.parametrize('case_id,distance',[
    ('bmm-f16-b2-8192',3),('unmapped-gemm-basic-f16-8192',2)])
def test_real_compiler_pipeline_wait_uses_physical_epoch(case_id,distance):
    p=catalog_profile(case_id)
    assert p.status=='complete',p.refusal
    plans=p.emitted.protocol.compiler_schedules
    assert len(plans)==1 and plans[0].statements
    edges=[r for r in p.emitted.protocol.relations if r.rule=='compiler_pipeline_wait_completion']
    assert edges and {r.distance for r in edges}=={distance}
    assert all(r.source.event=='done' and r.target.event=='start' for r in edges)
    assert all(r.source.operation!=r.target.operation for r in edges)  # exact existing carry covers self d1
    assert any(proof[2]==1 and proof[5]=='represented_by_official_inference' for proof in plans[0].relations)
    assert all(proof[4]==(0,plans[0].iterations-proof[2]) for proof in plans[0].relations)
    payload=protocol_payload(p.emitted.protocol)['compiler_pipeline_schedules'][0]
    assert 'not the complete physical issue schedule' in payload['limitation']


def compiler_plan_variant(profile, transform):
    from tilelang import tvm
    from tilesight_for_tilelang.translate import translate
    from tilesight_for_tilelang.emit import emit_program
    t=tvm.tirx
    def rewrite(node):
        if isinstance(node,t.For) and 'software_pipeline_stage' in node.annotations:
            annotations,body=transform(dict(node.annotations),node.body)
            return t.For(node.loop_var,node.min,node.extent,node.kind,body,
                         thread_binding=node.thread_binding,annotations=annotations)
    body=t.stmt_functor.ir_transform(profile.capture.planned.body,None,rewrite)
    capture=replace(profile.capture,planned=profile.capture.planned.with_body(body))
    neutral=translate(capture,dict(profile.request['bindings']))
    return emit_program(neutral,profile.tilesight.sight,residency=1,mechanisms=capture.device.mechanisms)


@needs_tilesight
@pytest.mark.parametrize('mutation',['missing_stage','length','order','stage','producer','group','async_stage','conditional'])
def test_real_compiler_plan_incomplete_or_ambiguous_is_not_source_order(mutation):
    from tilelang import tvm
    t=tvm.tirx; p=catalog_profile('bmm-f16-b2-8192')
    def change(annotations,body):
        if mutation=='missing_stage': annotations.pop('software_pipeline_stage')
        elif mutation=='length': annotations['software_pipeline_stage']=[0,2]
        elif mutation=='order': annotations['software_pipeline_order']=[0,0,2]
        elif mutation=='stage': annotations['software_pipeline_stage']=[0,0,3]
        elif mutation=='producer': annotations['software_pipeline_async_producers']=[1,1,1]
        elif mutation=='group': annotations['software_pipeline_async_producer_groups']=[-1,0,-1]
        elif mutation=='async_stage': annotations['software_pipeline_async_stages']=[2]
        else: body=t.SeqStmt([t.IfThenElse(t.const(True,'bool'),body.seq[0],None),*body.seq[1:]])
        return annotations,body
    with pytest.raises(Refusal) as error: compiler_plan_variant(p,change)
    assert error.value.code=='SYNC_PROTOCOL_UNPROVEN'


@needs_tilesight
@pytest.mark.parametrize('stage',[0,3])
def test_real_compiler_plan_changes_distance_from_actual_stage(stage):
    p=catalog_profile('bmm-f16-b2-8192')
    def change(annotations,body):
        annotations['software_pipeline_stage']=[0,0,stage]
        annotations['tl_pipelined_num_stages']=stage+1
        return annotations,body
    emitted=compiler_plan_variant(p,change)
    edges=[r for r in emitted.protocol.relations if r.rule=='compiler_pipeline_wait_completion']
    assert edges and {r.distance for r in edges}=={stage+1}


@needs_tilesight
def test_real_compiler_plan_clear_true_retains_drain_self_completion():
    from tilelang import tvm
    t=tvm.tirx; p=catalog_profile('bmm-f16-b2-8192')
    event=next(e for e in p.program.source_events if e.call and e.call.name=='tl.tileop.gemm')
    def change(stmt):
        args=list(stmt.value.args); args[9]=t.const(True,'bool')
        return t.Evaluate(t.Call(stmt.value.dtype,stmt.value.op,args,annotations=stmt.value.annotations))
    emitted=run_variant(p,event,change)
    edges=[r for r in emitted.protocol.relations if r.rule=='compiler_pipeline_wait_completion']
    self_edges=[r for r in edges if r.source.operation==r.target.operation]
    assert len(self_edges)==1 and self_edges[0].distance==1
    assert {r.distance for r in edges if r.source.operation!=r.target.operation}=={3}


@needs_tilesight
def test_real_compiler_plan_within_physical_epoch_uses_actual_order():
    p=catalog_profile('bmm-f16-b2-8192')
    def change(annotations,body):
        annotations['software_pipeline_order']=[1,2,0]
        return annotations,body
    emitted=compiler_plan_variant(p,change)
    edges=[r for r in emitted.protocol.relations if r.rule=='compiler_pipeline_wait_completion']
    assert edges and {r.distance for r in edges}=={2}


@needs_tilesight
def test_real_compiler_plan_rejects_late_copy_before_boundary_projection():
    p=catalog_profile('bmm-f16-b2-8192')
    def change(annotations,body):
        annotations['software_pipeline_stage']=[2,2,0]
        annotations['software_pipeline_async_stages']=[2]
        return annotations,body
    with pytest.raises(Refusal,match='copies must be in stage zero') as error:
        compiler_plan_variant(p,change)
    assert error.value.code=='SYNC_PROTOCOL_UNPROVEN'


@needs_tilesight
def test_real_compiler_plan_rejects_distinct_gemm_stages_with_valid_copy_inputs():
    from tilelang import tvm
    from tilesight_for_tilelang.translate import translate
    from tilesight_for_tilelang.emit import emit_program
    t=tvm.tirx; p=catalog_profile('bmm-f16-b2-8192')
    independent=t.decl_buffer((128,128),'float32',scope='local.fragment',name='independent_result')
    def rewrite(node):
        if isinstance(node,t.For) and 'software_pipeline_stage' in node.annotations:
            annotations=dict(node.annotations)
            annotations.update(software_pipeline_stage=[0,0,1,2],software_pipeline_order=[0,1,2,3],
                software_pipeline_async_producers=[1,1,0,0],software_pipeline_async_producer_groups=[0,0,-1,-1])
            call=node.body.seq[2].value
            args=list(call.args); region=args[2]
            args[2]=t.Call(region.dtype,region.op,[t.BufferLoad(independent,[0,0]),*region.args[1:]])
            args[9]=t.const(True,'bool')
            second=t.Evaluate(t.Call(call.dtype,call.op,args,annotations=call.annotations))
            return t.For(node.loop_var,node.min,1,node.kind,t.SeqStmt([*node.body.seq,second]),annotations=annotations)
        if isinstance(node,t.SBlock) and node.name_hint=='tilelang_root':
            return t.SBlock(node.iter_vars,node.reads,node.writes,node.name_hint,node.body,node.init,
                            [*node.alloc_buffers,independent],node.match_buffers,node.annotations)
    body=t.stmt_functor.ir_transform(p.capture.planned.body,None,rewrite)
    capture=replace(p.capture,planned=p.capture.planned.with_body(body))
    neutral=translate(capture,dict(p.request['bindings']))
    with pytest.raises(Refusal,match='GEMMs must share the maximum stage') as error:
        emit_program(neutral,p.tilesight.sight,residency=1,mechanisms=capture.device.mechanisms)
    assert error.value.code=='SYNC_PROTOCOL_UNPROVEN'


@needs_tilesight
def test_real_compiler_plan_short_iteration_domain_does_not_invent_drain_work():
    from tilelang import tvm
    from tilesight_for_tilelang.translate import translate
    from tilesight_for_tilelang.emit import emit_program
    t=tvm.tirx; p=catalog_profile('bmm-f16-b2-8192')
    def rewrite(node):
        if isinstance(node,t.For) and 'software_pipeline_stage' in node.annotations:
            return t.For(node.loop_var,node.min,1,node.kind,node.body,annotations=dict(node.annotations))
    body=t.stmt_functor.ir_transform(p.capture.planned.body,None,rewrite)
    capture=replace(p.capture,planned=p.capture.planned.with_body(body))
    emitted=emit_program(translate(capture,dict(p.request['bindings'])),p.tilesight.sight,
                         residency=1,mechanisms=capture.device.mechanisms)
    witness=emitted.protocol.compiler_schedules[0]
    assert witness.iterations==1
    assert all(row[4]==(0,0) and row[5]=='outside_finite_source_domain' for row in witness.relations)
    assert not any(r.rule=='compiler_pipeline_wait_completion' for r in emitted.protocol.relations)
