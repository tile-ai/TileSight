"""P3 semantic contracts, independently testable without native TileLang."""
from dataclasses import replace
from types import SimpleNamespace as NS

from tilesight_for_tilelang.semantics.dependency_pass.geometry import Box
from tilesight_for_tilelang.semantics.dependency_pass.relative import Affine, IntervalMap, SymbolicRegion
from tilesight_for_tilelang.semantics.participant_domains import ParticipantDomain
from tilesight_for_tilelang.semantics.scheduling_plan.composition.contracts import (
    Effect, Boundary, OperationInput, SegmentFacts, SegmentInput)
from tilesight_for_tilelang.semantics.scheduling_plan.composition.segment_state import SegmentState
from tilesight_for_tilelang.semantics.scheduling_plan.composition.segment_analysis import analyze_segment
from tilesight_for_tilelang.semantics.scheduling_plan.composition.boundaries import repeated_boundary, complete_loop_body
from tilesight_for_tilelang.semantics.scheduling_plan.composition.compose import compose_regions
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
    assert { (e.source, e.target) for e in result.relations } == {('a', 'parent'), ('b', 'parent')}


def test_independent_operand_storage_has_no_conflict():
    facts = SegmentFacts((item('a', writes=(effect('a', 'write', storage='A'),), path=('lhs',)),
                          item('b', reads=(effect('b', 'read', storage='B'),), path=('rhs',))))
    source = node('expr', ops=('a', 'b'))
    result = analyze_segment(SegmentInput('s', None, (('body', source),), ('a', 'b')), facts)
    assert not result.diagnostics and not result.relations


def test_overlapping_issuer_domains_order_only_shared_threads():
    state = SegmentState()
    state.issue(('a',), ('a',), domain(0, 4))
    state.issue(('b',), ('b',), domain(2, 6))
    state.issue(('c',), ('c',), domain(6, 8))
    assert [(e.source, e.target, e.source_event) for e in state.relations] == [('a', 'b', 'start')]
    assert ('a',) in [ids for ids, _ in state.last]


def test_loop_boundary_zero_and_repeated_writes_do_not_kill_preloop_state():
    inner = Boundary(outgoing_writes=(effect('inside', 'write', size=4),),
                     overwrites=(effect('inside', 'write', size=4),))
    assert repeated_boundary(inner, 'loop', count=0, domain={'extent': 0}) == Boundary()
    repeated = repeated_boundary(inner, 'loop', count=4, domain={'extent': 4})
    assert not repeated.overwrites and repeated.outgoing_writes[0].domain
    state = SegmentState(); state.memory((), (effect('initial', 'write'),))
    state.consume(repeated); state.memory((effect('after', 'read'),), ())
    assert {e.source for e in state.relations if e.target == 'after'} == {'initial', 'loop'}
    assert any(e.basis == 'modeled_boundary_requirement' for e in state.relations)


def test_participant_arms_are_not_serialized_and_exit_union_is_visible():
    root = node('group', 'participant_group', (('then', node('a', ops=('a',))),
                                              ('else', node('b', ops=('b',)))))
    layout = partition_regions(analysis(root))
    facts = SegmentFacts((item('a', writes=(effect('a', 'write'),), participants=domain(0, 16)),
                          item('b', reads=(effect('b', 'read'),), participants=domain(16, 32))))
    result = compose_regions(layout, facts=facts)
    assert not result.root.relations
    assert result.consumed_instances == ('a', 'b')
    assert result.root.boundary.outgoing_writes
    assert not result.root.boundary.overwrites
    report = region_composition_report(result)
    assert report['summary']['latency'] == 'not_run'


def test_group_local_condition_is_consumed_without_new_segment():
    left = node('loop', 'serial_loop', (('body', node('body', ops=('w',))),))
    root = node('group', 'participant_group', (('then', left), ('else', node('empty'))), ('condition',))
    layout = partition_regions(analysis(root, (left,)))
    result = compose_regions(layout, facts=SegmentFacts((item('condition'),)))
    assert result.consumed_instances == ('condition',)
    assert not result.segments
    assert result.root.children[0][1].kind == 'analyzed_loop'


def test_explicit_wait_does_not_claim_unseen_submit_is_completed():
    source = node('wait', ops=('wait',))
    facts = SegmentFacts((item('wait', name='tirx.ptx_wait_group', kind='call', args=(0,)),))
    result = analyze_segment(SegmentInput('s', None, (('body', source),), ('wait',)), facts)
    assert result.boundary.pending_protocols
    assert any(d[-1] == 'async_submission_or_entry_state_required' for d in result.diagnostics)


def test_registered_external_call_retains_unknown_effects():
    source = node('external', ops=('external',))
    facts = SegmentFacts((item('external', name='tirx.call_extern', kind='call'),))
    result = analyze_segment(SegmentInput('s', None, (('body', source),), ('external',)), facts)
    assert result.boundary.unknown_effects == ('external',)
    assert result.diagnostics


def test_shared_barrier_does_not_complete_generic_tile_copy():
    root = node('root', 'sequence', (('copy', node('copy', ops=('copy',))),
                                    ('sync', node('sync', ops=('sync',)))))
    facts = SegmentFacts((item('copy', name='tl.tileop.copy', kind='call', writes=(effect('copy', 'write'),)),
                          item('sync', name='tirx.tvm_storage_sync', kind='call', args=('shared',))))
    result = analyze_segment(SegmentInput('s', None, (('body', root),), ('copy','sync')), facts)
    assert not any(e.source == 'copy' and e.target == 'sync' and e.source_event == 'done'
                   for e in result.relations)


def test_summary_consumption_does_not_duplicate_issue_frontier_as_empty_exit():
    state = SegmentState()
    state.issue(('before',), ('before',), domain())
    state.consume(Boundary(issue_first=((('child',), domain()),), issue_last=((('child',), domain()),)))
    state.issue(('after',), ('after',), domain())
    assert {(e.source,e.target) for e in state.relations} == {('before','child'),('child','after')}


def test_condition_completion_controls_group_without_ordering_arms():
    root = node('group', 'guarded_group', (('then', node('a', ops=('a',))),
                                          ('else', node('b', ops=('b',)))), ops=('condition',))
    facts = SegmentFacts(tuple(item(i) for i in ('condition','a','b')))
    result = analyze_segment(SegmentInput('s',None,(('body',root),),('condition','a','b')),facts)
    assert {(e.source,e.target,e.source_event) for e in result.relations if e.kind=='control_value'} == {
        ('condition','a','done'),('condition','b','done')}
    assert not any({e.source,e.target}=={'a','b'} for e in result.relations)


def test_loop_header_completion_is_separate_from_issue_order():
    inner = node('loop','serial_loop',(('body',node('body',ops=('body',))),),('header',))
    layout = partition_regions(analysis(inner,(inner,)))
    result = compose_regions(layout,facts=SegmentFacts((item('header'),)))
    assert [(e.source,e.target,e.source_event) for e in result.root.relations if e.kind=='loop_header_value'] == [
        ('header','region:loop','done')]


def test_p3_loop_completion_closes_only_body_protocols_and_preserves_source_record():
    body = Boundary(outgoing_writes=(effect('submit', 'write'),),
                    pending_protocols=(('submit','cp_async','unobserved'),), unknown_effects=('unknown',))
    lifted = repeated_boundary(body, 'loop', count=3, domain={'extent':3})
    closed, record = complete_loop_body(lifted, 'loop', count=3, domain={'extent':3})
    assert not closed.pending_protocols and closed.unknown_effects == ('unknown',)
    assert record['closed_protocols'] == body.pending_protocols
    assert body.pending_protocols and lifted.pending_protocols  # immutable source products
    state = SegmentState(); state.pending.append(('external','cp_async','pending'))
    state.consume(closed); state.memory((effect('after','read'),), ())
    assert state.pending == [('external','cp_async','pending')]
    assert any(e.source=='loop' and e.target=='after' and e.source_event=='done' for e in state.relations)


def test_zero_and_unknown_loop_completion_are_scoped_to_executed_body():
    body=Boundary(pending_protocols=(('inside','queue'),), unknown_effects=('inside-unknown',))
    closed, record=complete_loop_body(body,'zero',count=0,domain={'extent':0})
    assert closed==Boundary() and record is None
    header=SegmentState();header.pending.append(('header','queue'))
    header.consume(closed)
    assert header.pending==[('header','queue')]
    unknown, record=complete_loop_body(body,'dynamic',count=None,domain={'extent':'n'})
    assert record['condition']=='body executes' and not unknown.pending_protocols
    assert unknown.unknown_effects==body.unknown_effects and not unknown.overwrites


def test_nested_completion_never_reopens_or_duplicates_closed_protocols():
    child, record=complete_loop_body(Boundary(pending_protocols=(('inner-submit','queue'),)),
                                    'inner',count=2,domain={})
    parent=SegmentState();parent.consume(child);parent.pending.append(('outer-submit','queue'))
    closed, outer=complete_loop_body(parent.boundary(),'outer',count=4,domain={})
    assert record['closed_protocols']==(('inner-submit','queue'),)
    assert outer['closed_protocols']==(('outer-submit','queue'),) and not closed.pending_protocols
