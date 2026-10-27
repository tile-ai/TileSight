"""Native scope/ordinal binding and independent issue/rendezvous closure."""
from dataclasses import replace
import json

import pytest
from conftest import needs_tilelang
from test_pipeline_analysis import native, pipeline
from test_pipeline_native import ids
from test_operation_work import assert_detached, region
from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
from tilesight_for_tilelang.semantics.branch_selection import select_branches
from tilesight_for_tilelang.semantics.scheduling_plan import (
    normalize_execution_structure, analyze_pipeline_scopes, pipeline_analysis_report, execution_structure_report)
from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_closure import close_issue_order, close_rendezvous
from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_participants import ParticipantDomain
from tilesight_for_tilelang.semantics.dependency_pass.geometry import Box


def test_issue_overlap_is_not_completion_or_universal_actor_order():
    def domain(lo, hi, definite=True):
        return ParticipantDomain(('threadIdx.x',), Box(((lo, hi),)), definite, False)
    first = [(('A',), domain(0, 4)), (('B',), domain(4, 8))]
    last = [(('C',), domain(2, 6))]
    result = close_issue_order(first, last, ('A', 'B', 'C'), trip_count=8)
    assert {(e.source, e.target, e.source_event, e.distance) for e in result.relations} == {
        ('C', 'A', 'start', 1), ('C', 'B', 'start', 1)}
    assert not close_issue_order(first, last, ('A', 'B', 'C'), trip_count=1).relations
    assert not close_issue_order(first, last, (), trip_count=8).relations
    assert close_issue_order(first, last, (), trip_count=8).diagnostics
    assert not close_issue_order(first[:1], [(('C',), domain(4, 8))], ('A', 'C')).relations


def test_rendezvous_frontier_uses_tail_first_and_last_prefix():
    front = dict(first=('F',), last=('L',), prefix=('P',), tail=('T',))
    result = close_rendezvous(front, (), ('F', 'L'))
    assert {(e.source, e.target, e.distance) for e in result.relations} == {
        ('T', 'F', 1), ('L', 'P', 1), ('L', 'F', 1)}
    assert not close_rendezvous(front, (), ('F', 'L'), trip_count=1).relations
    assert not close_rendezvous(front, (), ('F',)).relations


def test_assumed_occurrence_only_adds_issue_order_and_preserves_frontier():
    from tilesight_for_tilelang.semantics.scheduling_plan.conservative.contracts import IssueOccurrence
    from tilesight_for_tilelang.semantics.scheduling_plan.conservative.policy import decide_dependency
    domain = ParticipantDomain(('threadIdx.x',), Box(((0, 32),)), False, False, False)
    first, last = ((('A',), domain),), ((('B',), domain),)
    decision = decide_dependency(IssueOccurrence(True, True, False, 'coordinate-independent flag'))
    second = replace(decision, reason='another coordinate-independent flag')
    assumed = (('A', decision), ('B', second))
    closed = close_issue_order(first, last, (), occurrence_assumptions=assumed, trip_count=4)
    edge, = closed.relations
    assert (edge.source, edge.target, edge.source_event, edge.distance) == ('B', 'A', 'start', 1)
    assert edge.decisions[0].rule_id == 'issue_occurrence_every_round'
    assert set(edge.decisions) == {decision, second}
    assert closed.coverage_status == 'limited'
    assert not domain.definite and not domain.source_definite
    assert not close_issue_order(first, last, (), occurrence_assumptions=assumed, trip_count=1).relations
    assert not close_issue_order(first, last, (), occurrence_assumptions=assumed[:1]).relations
    assert not close_rendezvous(dict(first=('A',), last=('B',), prefix=(), tail=()), (), ()).relations


@needs_tilelang
@pytest.mark.parametrize('complete,coordinate,expected', [(True, False, True), (False, False, False), (True, True, False)])
def test_occurrence_attribution_contract_does_not_mutate_memory_or_protocol(monkeypatch, complete, coordinate, expected):
    # Supply the documented query-result variants at the resolver boundary;
    # P1's real segmented structure and physical issuer remain unchanged.
    _, t = native(); k = t.Var('k', 'int32'); a = t.decl_buffer((1,), 'float32')
    result, _ = inspect(pipeline(t, k, t.IfThenElse(k < 3, t.BufferStore(a, a[0]+1, [0]), None)))
    plan = result.plans[0]
    import tilesight_for_tilelang.semantics.scheduling_plan.pipeline_closure as closure
    resolve = closure.ExpressionResolver.resolve
    def unresolved(self, request, context, **kwargs):
        query = resolve(self, request, context, **kwargs)
        return replace(query, status='runtime', value=None, attribution_complete=complete,
                       coordinate_ids=(plan.cross_round.axis_ref,) if coordinate else ())
    monkeypatch.setattr(closure.ExpressionResolver, 'resolve', unresolved)
    before = plan.same_round.frontier
    invariant, _, _, assumed = closure._invariant_endpoints(result.execution, plan, plan.cross_round.axis_ref)
    assert bool(assumed) == expected
    assert not set(ids(plan.same_round, 'store')) & set(invariant)
    closed = closure.analyze_cross_round(result.execution, plan)
    assert closed.issue_occurrence_assumptions == assumed
    assert closed.memory == plan.cross_round.memory
    assert plan.same_round.frontier == before
    assert not closed.synchronization.relations


@needs_tilelang
def test_runtime_occurrence_cannot_hide_another_symbolic_thread_predicate(monkeypatch):
    tvm, t = native(); k = t.Var('k', 'int32'); a = t.decl_buffer((1,), 'float32', scope='local')
    def body(tx):
        return pipeline(t, k, t.IfThenElse(tx % 2 == 0,
            t.IfThenElse(k < 3, t.BufferStore(a, a[0]+1, [0]), None), None))
    result, _ = inspect(with_threads(tvm, t, body))
    import tilesight_for_tilelang.semantics.scheduling_plan.pipeline_closure as closure
    resolve = closure.ExpressionResolver.resolve
    thread_ids = {c.symbol_id for c in result.execution.selected.queries.index.coordinates if c.kind == 'thread'}
    seen = set()
    def unresolved(self, request, context, **kwargs):
        query = resolve(self, request, context, **kwargs)
        if thread_ids.intersection(query.coordinate_ids):
            seen.add('symbolic_thread')
            return query
        seen.add('runtime_flag')
        return replace(query, status='runtime', value=None, attribution_complete=True, coordinate_ids=())
    monkeypatch.setattr(closure.ExpressionResolver, 'resolve', unresolved)
    for plan in result.plans:
        _, _, _, assumed = closure._invariant_endpoints(result.execution, plan, plan.cross_round.axis_ref)
        assert not assumed
    assert seen == {'symbolic_thread', 'runtime_flag'}


def inspect(stmt):
    p1 = normalize_execution_structure(select_branches(analyze_structure(stmt)))
    before = json.dumps(execution_structure_report(p1), sort_keys=True)
    result = analyze_pipeline_scopes(p1)
    report = pipeline_analysis_report(result)
    assert_detached(report)
    assert before == json.dumps(execution_structure_report(p1), sort_keys=True)
    assert report['summary']['boundary_analysis'] == 'not_applicable'
    for row in report['scopes']:
        assert row['cross_round']['scalar_recurrence'] == 'not_run'
        assert row['boundary'] is None
        assert row['boundary_analysis'] == {'execution_status': 'not_applicable', 'reason': 'serial_regions'}
    return result, report


def memory_edges(plan, kind):
    return {(e.source, e.target, e.distance) for e in plan.cross_round.memory.relations
            if any(r[0] == kind for r in e.reasons)}


@needs_tilelang
@pytest.mark.parametrize('offset,period,distance', [(-1, None, 1), (-2, None, 2), (0, 3, 3)])
def test_native_relative_coordinates_and_nonzero_minimum(offset, period, distance):
    _, t = native(); k = t.Var('k', 'int32'); a = t.decl_buffer((64,), 'float32', scope='shared')
    write_index, read_index = (k, k+offset) if period is None else (k % period, k % period)
    body = t.SeqStmt([t.BufferStore(a, t.FloatImm('float32', 1), [write_index]), t.Evaluate(a[read_index])])
    result, report = inspect(pipeline(t, k, body, extent=8, minimum=4))
    plan = result.plans[0]; closure = plan.cross_round
    writer, reader = ids(plan.same_round, 'store')[0], ids(plan.same_round, 'load')[0]
    kind = 'WAR' if period else 'RAW'
    expected = (reader, writer, distance) if period else (writer, reader, distance)
    assert expected in memory_edges(plan, kind)
    assert int(closure.minimum) == 4 and closure.trip_count == 8
    assert closure.axis_ref in plan.same_round.projection.equal_symbols
    assert plan.same_round.frontier.cross_round_status == 'not_run'
    assert report['scopes'][0]['cross_round']['memory']['execution_status'] == 'completed'


@needs_tilelang
@pytest.mark.parametrize('minimum', [0, 4])
def test_segment_extent_and_sequential_scope_identity(minimum):
    _, t = native(); k = t.Var('k', 'int32'); a = t.decl_buffer((1,), 'float32')
    body = t.IfThenElse(k < minimum + 3, t.BufferStore(a, a[0]+1, [0]), t.BufferStore(a, a[0]+2, [0]))
    result, _ = inspect(pipeline(t, k, body, minimum=minimum))
    assert [p.cross_round.trip_count for p in result.plans] == [3, 5]
    assert [int(p.cross_round.minimum) for p in result.plans] == [minimum, minimum + 3]
    for plan in result.plans:
        identities = {e.endpoint_id for e in plan.endpoints}
        assert all(e.source in identities and e.target in identities for e in plan.cross_round.relations)
        assert not plan.cross_round.diagnostics
        assert plan.cross_round.issue.relations


@needs_tilelang
def test_leaf_branch_range_cannot_prove_predicate_over_wider_scope():
    _, t = native(); k = t.Var('k', 'int32'); a = t.decl_buffer((1,), 'float32')
    body = t.IfThenElse(k < 3, t.BufferStore(a, a[0]+1, [0]), t.BufferStore(a, a[0]+2, [0]))
    result, _ = inspect(pipeline(t, k, body))
    plan = result.plans[0]
    from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_closure import _invariant_endpoints
    widened = replace(plan, node=replace(plan.node, effective_domain=None))
    invariant, _, findings, assumed = _invariant_endpoints(result.execution, widened, plan.cross_round.axis_ref)
    assert not assumed
    assert any(reason == 'participant_depends_on_pipeline_axis' for _, reason in findings)
    stores = set(ids(plan.same_round, 'store'))
    assert not stores & set(invariant)


@needs_tilelang
def test_alternating_occurrence_is_not_scope_invariant():
    _, t = native(); k = t.Var('k', 'int32'); a = t.decl_buffer((1,), 'float32')
    body = t.IfThenElse(k % 2 == 0, t.BufferStore(a, a[0]+1, [0]), None)
    result, _ = inspect(pipeline(t, k, body))
    assert any(reason == 'participant_depends_on_pipeline_axis'
               for p in result.plans for _, reason in p.cross_round.diagnostics)


@needs_tilelang
@pytest.mark.parametrize('extent', [0, 1])
def test_native_zero_one_trip_has_no_cyclic_events(extent):
    _, t = native(); k = t.Var('k', 'int32'); a = t.decl_buffer((1,), 'float32')
    result, _ = inspect(pipeline(t, k, t.BufferStore(a, a[0]+1, [0]), extent=extent))
    assert all(not p.cross_round.relations for p in result.plans)
    assert all(not p.cross_round.participant_queries and not p.cross_round.diagnostics for p in result.plans)


@needs_tilelang
def test_symbolic_extent_remains_domain_qualified():
    _, t = native(); k, n = t.Var('k', 'int32'), t.Var('n', 'int32'); a = t.decl_buffer((1,), 'float32')
    result, _ = inspect(pipeline(t, k, t.BufferStore(a, a[0]+1, [0]), extent=n))
    assert result.plans
    closure = result.plans[0].cross_round
    assert closure.trip_count is None and closure.extent.same_as(n)
    assert 'i + distance < trip_count' in closure.iteration_domain


def with_threads(tvm, t, body):
    tx = t.Var('tx', 'int32')
    thread = t.IterVar(tvm.ir.Range(0, 64), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    return t.AttrStmt(thread, 'thread_extent', 64, body(tx))


@needs_tilelang
def test_native_cta_protocol_tail_does_not_complete_async_copy():
    tvm, t = native(); k = t.Var('k', 'int32'); a = t.decl_buffer((1,), 'float32')
    s = t.decl_buffer((1,), 'float32', scope='shared')
    def barrier(): return t.Evaluate(t.call_intrin('int32', 'tirx.tvm_storage_sync', 'shared'))
    copy = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.async_copy'), region(a), region(s)))
    body = t.SeqStmt([t.Evaluate(k+1), barrier(), barrier(),
        t.BufferStore(s, t.FloatImm('float32', 1), [0]), copy])
    result, _ = inspect(with_threads(tvm, t, lambda tx: pipeline(t, k, body)))
    plan = result.plans[0]; same = plan.same_round
    first, last = ids(same, 'tirx.tvm_storage_sync')
    writer, async_id, prefix = ids(same, 'store')[0], ids(same, 'tl.tileop.async_copy')[0], ids(same, 'Add')[0]
    pairs = {(e.source, e.target) for e in plan.cross_round.synchronization.relations}
    assert {(writer, first), (last, prefix), (last, first)} <= pairs
    assert (async_id, first) not in pairs
    assert (writer, last) not in pairs


@needs_tilelang
def test_round_dependent_participant_alias_is_not_invariant():
    tvm, t = native(); k, alias = t.Var('k', 'int32'), t.Var('alias', 'int32')
    a = t.decl_buffer((1,), 'float32', scope='local')
    def body(tx):
        return pipeline(t, k, t.SeqStmt([t.Bind(alias, k),
            t.IfThenElse(tx < alias, t.BufferStore(a, a[0]+1, [0]), None)]))
    result, _ = inspect(with_threads(tvm, t, body))
    plan = result.plans[0]
    stores = set(ids(plan.same_round, 'store'))
    assert not stores & set(plan.cross_round.invariant_endpoints)
    assert not any(e.source in stores or e.target in stores for e in plan.cross_round.issue.relations)
    assert any(plan.cross_round.axis_ref in q.coordinate_ids for q in plan.cross_round.participant_queries)
    # A constant box/definite bit must not hide the original k-dependent source.
    from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_closure import _invariant_endpoints
    projection = replace(plan.same_round.projection, operations=tuple(
        replace(op, definite=True, domain=replace(op.domain, definite=True))
        for op in plan.same_round.projection.operations))
    forced = replace(plan, same_round=replace(plan.same_round, projection=projection))
    invariant, queries, findings, assumed = _invariant_endpoints(result.execution, forced, plan.cross_round.axis_ref)
    assert not assumed
    assert not stores & set(invariant)
    assert any(identity in stores and reason == 'participant_depends_on_pipeline_axis'
               for identity, reason in findings)


@needs_tilelang
def test_nonliteral_thread_extent_uses_captured_query_identity():
    tvm, t = native(); k, tx, nt = (t.Var(name, 'int32') for name in ('k', 'tx', 'nt'))
    a = t.decl_buffer((1,), 'float32')
    thread = t.IterVar(tvm.ir.Range(0, nt), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    stmt = t.SeqStmt([t.Bind(nt, 64), t.AttrStmt(thread, 'thread_extent', nt,
        pipeline(t, k, t.BufferStore(a, a[0]+1, [0])))])
    result, _ = inspect(stmt)
    plan = result.plans[0]
    stores = set(ids(plan.same_round, 'store'))
    assert stores <= set(plan.cross_round.invariant_endpoints)
    assert plan.cross_round.participant_queries
    assert plan.cross_round.issue.relations
    assert not any(reason == 'participant_source_query_unavailable' for _, reason in plan.cross_round.diagnostics)


@needs_tilelang
def test_selected_cta_constraints_reuse_p1_bindings():
    tvm, t = native(); k, bx = t.Var('k', 'int32'), t.Var('bx', 'int32')
    a = t.decl_buffer((1,), 'float32')
    block = t.IterVar(tvm.ir.Range(0, 4), bx, t.IterVar.ThreadIndex, 'blockIdx.x')
    barrier = t.Evaluate(t.call_intrin('int32', 'tirx.tvm_storage_sync', 'shared'))
    stmt = t.AttrStmt(block, 'thread_extent', 4, t.IfThenElse(bx > 0,
        with_threads(tvm, t, lambda tx: pipeline(t, k, t.SeqStmt([
            t.BufferStore(a, a[0]+1, [0]), barrier]))), None))
    result, report = inspect(stmt)
    assert result.execution.representative_cta.linear_id == 1
    plan = result.plans[0]
    assert plan.cross_round.coordinate_bindings == result.execution.selected.coordinate_bindings
    assert plan.cross_round.issue.relations
    assert plan.cross_round.synchronization.relations
    assert not plan.cross_round.diagnostics


@needs_tilelang
def test_conditional_barrier_never_establishes_definite_protocol():
    tvm, t = native(); k = t.Var('k', 'int32')
    barrier = t.Evaluate(t.call_intrin('int32', 'tirx.tvm_storage_sync', 'shared'))
    result, _ = inspect(with_threads(tvm, t, lambda tx: pipeline(t, k, t.IfThenElse(tx < k, barrier, None))))
    for plan in result.plans:
        assert not plan.same_round.rendezvous_frontier['first']
        assert not plan.cross_round.synchronization.relations
        assert plan.cross_round.synchronization.diagnostics


@needs_tilelang
def test_pending_queue_and_missing_axis_are_explicit_not_complete():
    _, t = native(); k = t.Var('k', 'int32')
    result, report = inspect(pipeline(t, k, t.Evaluate(t.call_intrin('handle', 'tirx.ptx_wait_group', 0))))
    assert result.plans[0].cross_round.synchronization.diagnostics
    from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_closure import analyze_cross_round
    missing = replace(result.execution, selected=replace(result.execution.selected, queries=None))
    closure = analyze_cross_round(missing, result.plans[0])
    assert closure.memory is None and closure.issue.execution_status == 'not_run'
    assert closure.diagnostics
