"""Retained choices export may-effects without destroying structural order."""
import pytest
from conftest import needs_tilelang
from test_operation_work import native
from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
from tilesight_for_tilelang.semantics.branch_selection import select_branches
from tilesight_for_tilelang.semantics.dependency_pass import analyze_dependencies, dependency_report

pytestmark = needs_tilelang


def run(stmt):
    structure = select_branches(analyze_structure(stmt))
    result = analyze_dependencies(structure)
    return result, dependency_report(result)


def data_relations(result, kind='RAW'):
    return [r for r in result.relations if r.kind == kind and r.provenance.startswith('ordinary_')]


def test_optional_write_keeps_initial_source_and_issue_bypass():
    _, t = native()
    a = t.decl_buffer((1,), 'float32', scope='local')
    flag = t.decl_buffer((1,), 'int32')
    result, report = run(t.SeqStmt([
        t.BufferStore(a, t.FloatImm('float32', 1), [0]),
        t.IfThenElse(flag[0] > 0, t.BufferStore(a, t.FloatImm('float32', 2), [0]), None),
        t.Evaluate(a[0])]))
    writes = [e.endpoint_id for e in result.endpoints if e.site.kind == 'store']
    read = next(e.endpoint_id for e in result.endpoints if e.site.kind == 'load' and
                e.site.expression.buffer.same_as(a))
    assert {r.source for r in data_relations(result) if r.target == read} == set(writes)
    update = next(r for r in data_relations(result) if r.source == writes[1] and r.target == read)
    assert update.interpretation == 'conservative' and update.conditions[0]['source_optional']
    assert update.conditions[-1]['execution_applicability'] == 'when_endpoints_execute'
    optional = {e for branch in report['ordinary']['branch_exits'] for e in branch['endpoints']}
    reachable = {writes[0]}
    for _ in result.endpoints:
        reachable.update(r.target for r in result.relations if r.kind == 'issue_order' and
                         r.source in reachable and r.source not in optional and r.target not in optional)
    assert read in reachable  # The condition itself still executes on the bypass.
    assert report['ordinary']['branch_exits']
    assert not any(i.code in ('execution_condition_projection_pending', 'branch_relation_activation_unresolved')
                   for i in result.issues)


def test_later_mandatory_write_replaces_optional_writer():
    _, t = native()
    a = t.decl_buffer((1,), 'float32', scope='local'); flag = t.decl_buffer((1,), 'int32')
    result, _ = run(t.SeqStmt([
        t.IfThenElse(flag[0] > 0, t.BufferStore(a, t.FloatImm('float32', 1), [0]), None),
        t.BufferStore(a, t.FloatImm('float32', 2), [0]), t.Evaluate(a[0])]))
    writes = [e.endpoint_id for e in result.endpoints if e.site.kind == 'store']
    assert {r.source for r in data_relations(result)} == {writes[-1]}


def test_private_alternative_arms_have_no_cross_arm_edges():
    _, t = native()
    a = t.decl_buffer((2,), 'float32', scope='local'); flag = t.decl_buffer((1,), 'int32')
    result, report = run(t.SeqStmt([
        t.IfThenElse(flag[0] > 0, t.BufferStore(a, t.FloatImm('float32', 1), [0]),
                     t.BufferStore(a, t.FloatImm('float32', 2), [1])),
        t.Evaluate(a[0] + a[1])]))
    writes = {e.endpoint_id for e in result.endpoints if e.site.kind == 'store'}
    assert not any(r.source in writes and r.target in writes for r in result.relations)
    assert {r.source for r in data_relations(result)} == writes
    assert len(report['ordinary']['branch_exits']) == 2


def test_optional_partial_write_preserves_initial_region():
    from tilesight_for_tilelang.semantics.dependency_pass.transfer import (
        event_summary, optional_summary, compose)
    from test_dependency_transfer import event, ordered
    initial = event_summary(event('initial', 'write', 0, 8))
    update = optional_summary(event_summary(event('update', 'write', 0, 4)))
    summary = compose(compose(initial, update, ordered), event_summary(event('read', 'read', 0, 8)), ordered)
    raw = {(c.source.event.endpoint, c.overlap.box.bounds) for c in summary.conflicts if c.kind == 'RAW'}
    assert raw == {('initial', ((0, 8),)), ('update', ((0, 4),))}
    final = compose(summary, event_summary(event('last', 'write', 0, 4)), ordered)
    assert {(f.event.endpoint, f.box.bounds, f.optional) for f in final.writers} == {
        ('initial', ((4, 8),), False), ('last', ((0, 4),), False)}


def test_conditional_arm_internal_order_keeps_activation_metadata():
    _, t = native()
    a = t.decl_buffer((1,), 'float32', scope='local'); flag = t.decl_buffer((1,), 'int32')
    result, _ = run(t.IfThenElse(flag[0] > 0, t.SeqStmt([
        t.BufferStore(a, t.FloatImm('float32', 1), [0]), t.Evaluate(a[0])]), None))
    relation = next(iter(data_relations(result)))
    assert relation.conditions[-1]['source_branch_scopes'] == relation.conditions[-1]['target_branch_scopes']
    assert relation.conditions[-1]['source_branch_scopes']


def test_loop_export_keeps_conditional_writer_optional():
    _, t = native()
    k = t.Var('k', 'int32'); a = t.decl_buffer((1,), 'float32', scope='local')
    result, report = run(t.SeqStmt([
        t.BufferStore(a, t.FloatImm('float32', 0), [0]),
        t.For(k, 0, 8, t.ForKind.SERIAL, t.SeqStmt([
            t.Evaluate(a[0]), t.IfThenElse(k % 2 == 0,
                t.BufferStore(a, t.FloatImm('float32', 1), [0]), None)])),
        t.Evaluate(a[0])]))
    carries = [c for c in report['ordinary']['candidates'] if c['iteration_scope'] == 'relative']
    assert carries and all(c['selection'] != 'nearest' for c in carries)
    assert any('conditional_write_recurrence' in c['reasons'] for c in carries)
    last = [e.endpoint_id for e in result.endpoints if e.site.kind == 'load'][-1]
    writes = {e.endpoint_id for e in result.endpoints if e.site.kind == 'store'}
    assert {r.source for r in data_relations(result) if r.target == last} == writes
    assert any(c['source_optional'] for c in report['ordinary']['candidates'] if c['target'] == last)


def test_unknown_per_thread_choice_does_not_assume_cta_wide_exclusion():
    tvm, t = native()
    tx = t.Var('tx', 'int32'); a = t.decl_buffer((1,), 'float32', scope='shared')
    flags = t.decl_buffer((1,), 'int32', scope='local')
    thread = t.IterVar(tvm.ir.Range(0, 8), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    result, report = run(t.AttrStmt(thread, 'thread_extent', 8, t.SeqStmt([
        t.IfThenElse(flags[0] > 0, t.BufferStore(a, t.FloatImm('float32', 1), [0]),
                     t.BufferStore(a, t.FloatImm('float32', 2), [0])), t.Evaluate(a[0])])))
    writes = {e.endpoint_id for e in result.endpoints if e.site.kind == 'store'}
    assert not any(r.source in writes and r.target in writes for r in result.relations)
    assert any(c['selection'] == 'unordered_concurrent' for c in report['ordinary']['candidates'])
    assert any(i.code == 'branch_cross_thread_order_unresolved' for i in result.issues)


def test_nested_choices_keep_both_activation_scopes():
    _, t = native()
    flags = t.decl_buffer((2,), 'int32'); a = t.decl_buffer((1,), 'float32', scope='local')
    result, report = run(t.SeqStmt([
        t.IfThenElse(flags[0] > 0, t.IfThenElse(flags[1] > 0,
            t.BufferStore(a, t.FloatImm('float32', 1), [0]), None), None), t.Evaluate(a[0])]))
    edge = next(iter(data_relations(result)))
    assert len(edge.conditions[-1]['source_branch_scopes']) == 2
    assert edge.conditions[0]['source_optional']


def test_unknown_operation_still_retains_its_local_diagnostic():
    _, t = native()
    flag = t.decl_buffer((1,), 'int32')
    result, _ = run(t.IfThenElse(flag[0] > 0, t.Evaluate(t.call_extern('int32', 'unknown_effect')), None))
    assert any(i.code == 'operation_effect_unresolved' for i in result.issues)


def test_unresolved_thread_membership_is_not_an_ordinary_choice():
    tvm, t = native()
    tx = t.Var('tx', 'int32'); a = t.decl_buffer((1,), 'float32', scope='shared')
    flags = t.decl_buffer((8,), 'int32')
    thread = t.IterVar(tvm.ir.Range(0, 8), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    result, report = run(t.AttrStmt(thread, 'thread_extent', 8,
        t.IfThenElse(flags[tx] > 0, t.BufferStore(a, t.FloatImm('float32', 1), [0]), None)))
    assert any(i.code == 'participant_relation_activation_unresolved' for i in result.issues)
    assert not report['ordinary']['branch_exits']
