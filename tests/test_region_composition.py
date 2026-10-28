"""P3 semantic contracts, independently testable without native TileLang."""
from dataclasses import replace
from types import SimpleNamespace as NS

from tilesight_for_tilelang.semantics.dependency_pass.geometry import Box
from tilesight_for_tilelang.semantics.dependency_pass.relative import Affine, IntervalMap, SymbolicRegion
from tilesight_for_tilelang.semantics.participant_domains import ParticipantDomain
from tilesight_for_tilelang.semantics.scheduling_plan.composition.contracts import (
    Effect, OperationInput, SegmentFacts, SegmentInput)
from tilesight_for_tilelang.semantics.scheduling_plan.composition.segment_state import SegmentState
from tilesight_for_tilelang.semantics.scheduling_plan.composition.segment_analysis import analyze_segment
from tilesight_for_tilelang.semantics.scheduling_plan.composition.compose import assemble_regions
from tilesight_for_tilelang.semantics.scheduling_plan.composition.segments import analyze_segments
from tilesight_for_tilelang.semantics.scheduling_plan.composition.reporting import region_composition_report
from tilesight_for_tilelang.semantics.scheduling_plan.composition import partition_regions
from test_region_layout import node, analysis


def effect(identity, mode, lo=0, size=8, storage='S', definite=True):
    region = SymbolicRegion(storage, storage, (IntervalMap(Affine(constant=lo), size),), frame_basis='compact')
    return Effect(identity, region, mode, definite)


def domain(lo=0, hi=32):
    return ParticipantDomain(('threadIdx.x',), Box(((lo, hi),)), True, lo == 0 and hi == 32)


def item(identity, *, reads=(), writes=(), path=('value',), name='add', kind='binary', participants=None, args=()):
    site = NS(expression_path=path, name=name, kind=kind, expression=NS(args=args, annotations={}))
    return OperationInput(NS(instance_id=identity), NS(site=site), participants or domain(), reads, writes)


def test_partial_write_preserves_uncovered_writer_and_nonadjacent_hazards():
    state = SegmentState()
    state.memory((), (effect('initial', 'write'),))
    state.memory((), (effect('update', 'write', size=4),))
    state.memory((effect('load', 'read'),), ())
    assert {(e.source, e.target) for e in state.relations if e.kind == 'RAW'} == {
        ('initial', 'load'), ('update', 'load')}
    assert [(e.endpoint, e.region.dimensions[0].start.constant, e.region.dimensions[0].extent)
            for e in state.writes] == [('initial', 4, 4), ('update', 0, 4)]


def test_unordered_operands_report_conflict_without_imposing_sibling_order():
    facts = SegmentFacts((item('parent'), item('a', writes=(effect('a', 'write'),), path=('value', 'a')),
                          item('b', reads=(effect('b', 'read'),), path=('value', 'b'))))
    source = node('expr', ops=('parent', 'a', 'b'))
    result = analyze_segment(SegmentInput('s', None, (('body', source),), ('parent', 'a', 'b')), facts)
    assert any(d[-1] == 'unordered_operand_effect_conflict' for d in result.diagnostics)
    assert { (e.source, e.target) for e in result.dependencies } == {('a', 'parent'), ('b', 'parent')}


def test_independent_operand_storage_has_no_conflict():
    facts = SegmentFacts((item('a', writes=(effect('a', 'write', storage='A'),), path=('lhs',)),
                          item('b', reads=(effect('b', 'read', storage='B'),), path=('rhs',))))
    source = node('expr', ops=('a', 'b'))
    result = analyze_segment(SegmentInput('s', None, (('body', source),), ('a', 'b')), facts)
    assert not result.diagnostics and not result.dependencies


def test_overlapping_issuer_domains_order_only_shared_threads():
    state = SegmentState()
    state.issue(('a',), ('a',), domain(0, 4))
    state.issue(('b',), ('b',), domain(2, 6))
    state.issue(('c',), ('c',), domain(6, 8))
    assert [(e.source, e.target, e.source_event) for e in state.relations] == [('a', 'b', 'start')]
    assert ('a',) in [ids for ids, _ in state.last]




def test_participant_arms_are_not_serialized_and_exit_union_is_visible():
    root = node('group', 'participant_group', (('then', node('a', ops=('a',))),
                                              ('else', node('b', ops=('b',)))))
    layout = partition_regions(analysis(root))
    facts = SegmentFacts((item('a', writes=(effect('a', 'write'),), participants=domain(0, 16)),
                          item('b', reads=(effect('b', 'read'),), participants=domain(16, 32))))
    b = analyze_segments(layout, facts=facts)
    result = assemble_regions(layout, b)
    assert not any(u.dependencies for u in b.segments.values())
    assert b.consumed_instances == ('a', 'b')
    assert not hasattr(result.root, "boundary")
    report = region_composition_report(result)
    assert report['summary']['latency'] == 'not_run'


def test_group_local_condition_is_consumed_without_new_segment():
    left = node('loop', 'serial_loop', (('body', node('body', ops=('w',))),))
    root = node('group', 'participant_group', (('then', left), ('else', node('empty'))), ('condition',))
    layout = partition_regions(analysis(root, (left,)))
    b = analyze_segments(layout, facts=SegmentFacts((item('condition'),)))
    result = assemble_regions(layout, b)
    assert b.consumed_instances == ('condition',)
    assert not b.segments
    assert result.root.evaluation_ref in b.evaluations
    assert result.root.children[0][1].kind == 'analyzed_loop'


def test_explicit_wait_does_not_claim_unseen_submit_is_completed():
    source = node('wait', ops=('wait',))
    facts = SegmentFacts((item('wait', name='tirx.ptx_wait_group', kind='call', args=(0,)),))
    result = analyze_segment(SegmentInput('s', None, (('body', source),), ('wait',)), facts)
    assert result.provenance
    assert any(d[-1] == 'async_submission_or_entry_state_required' for d in result.diagnostics)


def test_registered_external_call_retains_unknown_effects():
    source = node('external', ops=('external',))
    facts = SegmentFacts((item('external', name='tirx.call_extern', kind='call'),))
    result = analyze_segment(SegmentInput('s', None, (('body', source),), ('external',)), facts)
    assert result.unknown_operations == ('external',)
    assert result.diagnostics


def test_shared_barrier_does_not_complete_generic_tile_copy():
    root = node('root', 'sequence', (('copy', node('copy', ops=('copy',))),
                                    ('sync', node('sync', ops=('sync',)))))
    facts = SegmentFacts((item('copy', name='tl.tileop.copy', kind='call', writes=(effect('copy', 'write'),)),
                          item('sync', name='tirx.tvm_storage_sync', kind='call', args=('shared',))))
    result = analyze_segment(SegmentInput('s', None, (('body', root),), ('copy','sync')), facts)
    assert not any(e.source == 'copy' and e.target == 'sync' and e.source_event == 'done'
                   for e in result.dependencies)




def test_condition_completion_controls_group_without_ordering_arms():
    root = node('group', 'guarded_group', (('then', node('a', ops=('a',))),
                                          ('else', node('b', ops=('b',)))), ops=('condition',))
    facts = SegmentFacts(tuple(item(i) for i in ('condition','a','b')))
    result = analyze_segment(SegmentInput('s',None,(('body',root),),('condition','a','b')),facts)
    assert {(e.source,e.target,e.source_event) for e in result.dependencies if e.kind=='control_value'} == {
        ('condition','a','done'),('condition','b','done')}
    assert not any({e.source,e.target}=={'a','b'} for e in result.dependencies)


def test_loop_header_completion_is_separate_from_issue_order():
    inner = node('loop','serial_loop',(('body',node('body',ops=('body',))),),('header',))
    layout = partition_regions(analysis(inner,(inner,)))
    b = analyze_segments(layout,facts=SegmentFacts((item('header'),)))
    result = assemble_regions(layout,b)
    assert result.root.evaluation_ref == 'region:loop'
    assert result.root.evaluation_position == 'before_body_once_per_invocation'
    assert b.evaluations['region:loop'].instance_ids == ('header',)








def test_c_only_substitutes_references_and_never_infers_cross_item_edges(monkeypatch):
    from tilesight_for_tilelang.semantics.scheduling_plan.composition import segments, segment_analysis
    inner=node('loop','serial_loop',(('body',node('body',ops=('body',))),))
    root=node('root','sequence',(('before',node('before',ops=('before',))),('loop',inner),
                               ('after',node('after',ops=('after',)))))
    layout=partition_regions(analysis(root,(inner,)))
    facts=SegmentFacts((item('before',writes=(effect('before','write'),)),
                        item('after',reads=(effect('after','read'),))))
    b=analyze_segments(layout,facts=facts)
    def forbidden(*a,**kw):raise AssertionError('C reopened inference')
    monkeypatch.setattr(segments,'collect_facts',forbidden)
    monkeypatch.setattr(segment_analysis.SegmentAnalyzer,'analyze',forbidden)
    monkeypatch.setattr(SegmentState,'memory',forbidden)
    result=assemble_regions(layout,b)
    assert result.root.ordering=='complete_before_next'
    assert [n.kind for _,n in result.root.children]==['segment','analyzed_loop','segment']
    assert not hasattr(result.root,'relations') and not hasattr(result.root,'boundary')
    assert all(not u.dependencies for u in b.segments.values())


def test_b_endpoint_contract_preserves_work_and_identity_and_is_immutable():
    import pytest
    root=node('one',ops=('one',))
    instance=NS(instance_id='one',source_operation_id='source',bindings=('binding',),
                cost_weight=(3,2),aggregation_ref='aggregate')
    op=replace(item('one'),instance=instance)
    b=analyze_segments(partition_regions(analysis(root)),facts=SegmentFacts((op,)))
    unit=next(iter(b.segments.values()));endpoint=unit.operations[0]
    assert (endpoint.workload_ref,endpoint.source_operation_id)==('source','source')
    assert endpoint.bindings==('binding',) and endpoint.cost_weight==(3,2)
    assert endpoint.aggregation_ref=='aggregate' and endpoint.participants==domain()
    assert not hasattr(unit,'boundary')
    with pytest.raises(TypeError):b.segments['new']=unit


def test_shared_rendezvous_keeps_local_edges_without_composition_gap():
    root=node('root','sequence',(('write',node('write',ops=('write',))),
        ('sync',node('sync',ops=('sync',))),('read',node('read',ops=('read',)))))
    facts=SegmentFacts((item('write',kind='store',writes=(effect('write','write'),)),
        item('sync',name='tirx.tvm_storage_sync',kind='call',args=('shared',)),
        item('read',kind='load',reads=(effect('read','read'),))))
    b=analyze_segments(partition_regions(analysis(root)),facts=facts)
    unit=next(iter(b.segments.values()))
    assert {('write','sync'),('sync','read')} <= {(e.source,e.target) for e in unit.dependencies}
    assert not unit.diagnostics and unit.provenance
    assert not region_composition_report(assemble_regions(b.layout,b))['diagnostics']


def test_b_report_and_scan_retain_deferred_ws_without_claiming_c_execution():
    from tilesight_for_tilelang.semantics.scheduling_plan.composition import region_segments_report
    from tools.tileops_cases import segments_stage
    layout=partition_regions(analysis(node('ws','deferred_region',ops=('wsop',))))
    b=analyze_segments(layout,facts=SegmentFacts(()))
    report=region_segments_report(b)
    assert report['summary']['deferred_region_count']==1
    row=dict(region_segments=segments_stage.project(report),
             passes={'region-segments':{'execution_status':'completed'}})
    assert segments_stage.outcome(row)=='segments_with_deferred_regions'
    summary=segments_stage.summary([row])
    assert summary['segments_executed']==1 and 'composition_executed' not in summary
