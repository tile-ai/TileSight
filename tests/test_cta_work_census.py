"""The CTA census counts semantic Work without building synchronization graphs."""
from dataclasses import replace

import pytest

from tests.test_contextual_cta_partition import fixture
from tests.test_contextual_loop_execution import add_break, expression, wrap
from tilesight_for_tilelang.contracts.source.work import SourceWorkPhase, SourceWorkProjection
from tilesight_for_tilelang.contracts.core import Diagnostic
from tilesight_for_tilelang.contracts.work import (
    AccessProjectionSet, InterpretedWork, LogicalWorkSpec, MultiplicityLedger,
    MultiplicityLedgerEntry, WorkAxisOwnership, WorkDomainOwnership, WorkEvidence, WorkFacet,
)
from tilesight_for_tilelang.model.work.cta_census import count_source_cta_work
from tilesight_for_tilelang.vnext_schema import (
    BufferAccessFact, ControlFact, ResolvedPhase, SemanticRegionFact, ValueExpressionFact,
)


def work_for(source, flops=10):
    # Each protocol operation is one explicitly supplied tile Work: 10 FLOPs,
    # 4 bytes read, 2 bytes written. This tests counting, not Work extraction.
    operations = {}
    for op in source.bundle.semantic.operations:
        evidence = (WorkEvidence('e:' + op.id, (op.id,), (op.id,), 'one tile', 'count', 'exact'),)
        operations[op.id] = InterpretedWork(op.id,
            WorkFacet('compute', 'complete', LogicalWorkSpec('tl.work/v1', 'pointwise', flops, 6, (), (op.id,)), evidence),
            WorkFacet('access', 'complete', AccessProjectionSet(('global',), 4, 2,
                (('read', 'global', 'float32', 4), ('write', 'global', 'float16', 2))), evidence))
    by_region = {op.region_id: op.id for op in source.bundle.semantic.operations}
    phases = tuple(SourceWorkPhase(phase.id, tuple(by_region[r] for r in phase.semantic_region_ids if r in by_region),
        tuple(operations[by_region[r]] for r in phase.semantic_region_ids if r in by_region)) for phase in source.graph.phases)
    axes = tuple(WorkAxisOwnership(axis.id, {'kind': 'whole_axis'}, axis.extent or 'zero',
        'finite_region', (axis.id,)) for axis in source.bundle.semantic.axes if axis.kind in {'serial', 'unrolled'})
    ledger = MultiplicityLedger((MultiplicityLedgerEntry('grid', 'launch', {'kind': 'whole_axis'},
        1, 'work_grid', (), (source.bundle.semantic.root_region_id,)),))
    return SourceWorkProjection(WorkDomainOwnership(axes), ledger, tuple(operations.values()), phases, ())


def test_unequal_cta_counts_select_compute_max_without_any_event_builder(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('census must not build or project synchronization')
    monkeypatch.setattr('tilesight_for_tilelang.model.graph.synchronization.build_source_synchronization_plan', forbidden)
    monkeypatch.setattr('tilesight_for_tilelang.model.graph.pipeline.project_source_event_phases', forbidden)
    source = fixture().source_dag()
    result = count_source_cta_work(source, work=work_for(source))
    assert result.status == 'complete', result.unresolved
    assert [row.compute_flops for row in result.ctas] == [30, 40]
    assert [row.logical_read_bytes for row in result.ctas] == [12, 16]
    assert [row.logical_write_bytes for row in result.ctas] == [6, 8]
    assert result.selected_coordinates == (('cta', 1),)
    assert result.externally_iterated_axis_ids == ('axis:time',)


def test_zero_compute_keeps_lexicographic_tie_not_largest_memory():
    source = fixture().source_dag()
    result = count_source_cta_work(source, work=work_for(source, 0))
    assert result.status == 'complete', result.unresolved
    assert result.ctas[1].logical_read_bytes > result.ctas[0].logical_read_bytes
    assert result.selected_coordinates == (('cta', 0),)
    assert any('zero_compute_selection' in a for a in result.assumptions)


@pytest.mark.parametrize('role', ['synchronization', 'synchronization_attribute', 'unknown_role'])
def test_sync_attributes_do_not_become_work_quantities_but_remain_in_identity(role):
    from tilesight_for_tilelang.vnext_schema import PrimitiveArgument, PrimitiveCallPayload
    f = fixture()
    source = f.source_dag()
    baseline = count_source_cta_work(source, work=work_for(source))
    results = []
    for value in (0, 1):
        op = f.ops[0]
        payload = op.primitive_payload or PrimitiveCallPayload('test', 'test', ())
        f.ops[0] = replace(op, primitive_payload=replace(payload, arguments=(
            PrimitiveArgument('opaque_sync_policy', role, literal=value),)))
        source = f.source_dag()
        result = count_source_cta_work(source, work=work_for(source))
        results.append(result)
        if role == 'unknown_role':
            assert result.status == 'incomplete'
            assert any('unknown_work_argument_role' in e for e in result.unresolved)
        else:
            assert result.status == 'complete', result.unresolved
            assert result.ctas == baseline.ctas
    assert results[0].semantic_digest != results[1].semantic_digest


def test_nested_break_targets_only_inner_loop():
    f = fixture()
    wrap(f, 'time', 'inner', 4)
    add_break(f, 'inner', target='inner')
    source = f.source_dag()
    result = count_source_cta_work(source, work=work_for(source))
    assert result.status == 'complete', result.unresolved
    assert [row.compute_flops for row in result.ctas] == [30, 40]


def test_break_before_work_and_zero_body_do_not_fabricate_occurrence():
    f = fixture()
    add_break(f, 'time', target='time')
    f.regions = [replace(r, child_ids=tuple(reversed(r.child_ids))) if r.id == 'time' else r for r in f.regions]
    source = f.source_dag()
    result = count_source_cta_work(source, work=work_for(source))
    assert result.status == 'complete', result.unresolved
    assert [row.compute_flops for row in result.ctas] == [20, 20]
    assert all(dict(row.phase_counts)['phase:' + f.ops[0].id] == 0 for row in result.ctas)


def test_iteration_budget_rejects_instead_of_returning_truncated_estimate():
    source = fixture().source_dag()
    result = count_source_cta_work(source, work=work_for(source), max_iterations_per_cta=1)
    assert result.status == 'incomplete'
    assert result.selected_coordinates is None
    assert 'cta_census_iteration_limit' in result.unresolved


def test_time_multiplicity_cannot_still_belong_to_single_work():
    source = fixture().source_dag()
    work = replace(work_for(source), domain_ownership=WorkDomainOwnership(()))
    result = count_source_cta_work(source, work=work)
    assert result.status == 'incomplete'
    assert 'cta_census_time_axes_not_external' in result.unresolved


def test_duplicate_work_operation_owner_is_rejected():
    f = fixture()
    source = f.source_dag()
    work = work_for(source)
    original = work.phases[1]
    duplicate = replace(original, operations=(*original.operations, *original.operations),
                        operation_ids=(*original.operation_ids, *original.operation_ids))
    result = count_source_cta_work(source, work=replace(work, phases=(work.phases[0], duplicate, *work.phases[2:])))
    assert result.status == 'incomplete'
    assert 'cta_census_duplicate_work_owner' in result.unresolved


def test_cta_dependent_branch_selects_only_its_actual_work():
    f = fixture()
    expression(f, 'take', 'gt', ('cta_value', f.literal(0)))
    target = f.ops[0].region_id
    f.regions = [replace(r, child_ids=('branch',)) if r.id == 'time' else
                 replace(r, parent_id='branch') if r.id == target else r for r in f.regions]
    f.regions.append(SemanticRegionFact('branch', 'branch', f.source, f.occ,
        'branch', 'time', child_ids=(target,), control_id='branch_control'))
    f.controls.append(ControlFact('branch_control', 'branch_control', f.source, f.occ,
        'conditional_branch', 'branch', condition_expr_id='take', true_region_id=target))
    source = f.source_dag()
    result = count_source_cta_work(source, work=work_for(source))
    assert result.status == 'complete', result.unresolved
    assert [row.compute_flops for row in result.ctas] == [20, 40]


def test_generic_initialization_once_and_loop_count_uses_updated_scalar_state():
    f = fixture()
    root = f.semantic.root_region_id
    counter = replace(f.semantic.buffers[0], id='counter', stable_id='counter', shape=(1,), scope='local', dtype='int32')
    f.semantic = replace(f.semantic, buffers=(*f.semantic.buffers, counter))
    zero, one = f.literal(0), f.literal(1)
    f.accesses.append(BufferAccessFact('counter_read', 'counter_read', f.source, f.occ,
        'counter', 'read', (zero,), region_shape=(1,)))
    f.exprs.append(ValueExpressionFact('current', 'current', f.source, f.occ,
        'value', 'buffer.load', 'int32', 'load', access_leaf_id='counter_read'))
    expression(f, 'next_count', 'add', ('current', one))
    wrap(f, 'time', 'inner', 2, root='current')
    f.append(0, 'increment', 'scalar.store', operation=True)
    f.accesses.append(BufferAccessFact('increment_access', 'increment_access', f.source, f.occ,
        'counter', 'write', (zero,), value_root_id='next_count', region_shape=(1,)))
    f.ops[-1] = replace(f.ops[-1], call_identity=None, primitive_payload=None, access_ids=('increment_access',))
    f.regions = [replace(r, child_ids=('time',)) if r.id == 'side0' else
                 replace(r, child_ids=(*r.child_ids, 'r:increment')) if r.id == 'time' else
                 replace(r, parent_id='time') if r.id == 'r:increment' else r for r in f.regions]
    f.accesses.append(BufferAccessFact('init_access', 'init_access', f.source, f.occ,
        'counter', 'write', (zero,), value_root_id=one, region_shape=(1,)))
    f.ops.append(replace(f.ops[0], id='init', region_id='init_region', access_ids=('init_access',)))
    f.regions = [replace(r, child_ids=('init_region', *r.child_ids)) if r.id == root else r for r in f.regions]
    f.regions.append(SemanticRegionFact('init_region', 'init_region', f.source, f.occ,
        'operation', root, operation_id='init'))
    source = f.source_dag()
    source.graph = replace(source.graph, phases=(*source.graph.phases,
        ResolvedPhase('phase:init', 'actor:generic', ('init_region',), candidate_action_ids=('init',))))
    result = count_source_cta_work(source, work=work_for(source))
    assert result.status == 'complete', result.unresolved
    assert [dict(r.phase_counts)['phase:' + f.ops[0].id] for r in result.ctas] == [1, 3]
    assert [dict(r.phase_counts)['phase:init'] for r in result.ctas] == [1, 1]


@pytest.mark.parametrize('unequal', [False, True])
def test_merged_phase_work_counts_are_checked_not_multiplied_per_operation(unequal):
    f = fixture()
    f.append(0, 'second', 'pure', operation=True)
    f.ops[-1] = replace(f.ops[-1], call_identity=None, primitive_payload=None)
    if not unequal:
        f.regions = [replace(r, child_ids=('time',)) if r.id == 'side0' else
                     replace(r, child_ids=(*r.child_ids, 'r:second')) if r.id == 'time' else
                     replace(r, parent_id='time') if r.id == 'r:second' else r for r in f.regions]
    source = f.source_dag()
    first = next(p for p in source.graph.phases if p.id == 'phase:' + f.ops[0].id)
    source.graph = replace(source.graph, phases=tuple(
        replace(p, semantic_region_ids=(*first.semantic_region_ids, 'r:second')) if p.id == first.id else p
        for p in source.graph.phases if p.id != 'phase:second'))
    result = count_source_cta_work(source, work=work_for(source))
    if unequal:
        assert result.status == 'incomplete'
        assert any('merged_phase_counts_differ' in e for e in result.unresolved)
    else:
        assert result.status == 'complete', result.unresolved
        assert [r.compute_flops for r in result.ctas] == [40, 60]
        assert [dict(r.phase_counts)[first.id] for r in result.ctas] == [1, 2]


@pytest.mark.parametrize('facet', ['compute', 'access'])
def test_unknown_work_facet_is_not_treated_as_zero(facet):
    source = fixture().source_dag()
    work = work_for(source)
    phase = work.phases[0]
    op = phase.operations[0]
    previous = getattr(op, facet)
    unknown = replace(previous, status='unsupported', value=None,
        evidence=tuple(replace(e, proof_kind='unsupported') for e in previous.evidence),
        diagnostics=(Diagnostic('unknown_quantity', 'error', 'No exact amount supplied'),))
    changed = replace(op, **{facet: unknown})
    work = replace(work, phases=(replace(phase, operations=(changed,)), *work.phases[1:]))
    result = count_source_cta_work(source, work=work)
    assert result.status == 'incomplete'
    assert result.selected_coordinates is None
    assert any('work_quantity_incomplete' in e for e in result.unresolved)


def test_zero_trip_counts_and_budget_without_work_events():
    f = fixture()
    wrap(f, 'time', 'zero', 0)
    source = f.source_dag()
    result = count_source_cta_work(source, work=work_for(source))
    assert result.status == 'complete', result.unresolved
    assert [row.compute_flops for row in result.ctas] == [20, 20]
    limited = count_source_cta_work(source, work=work_for(source), max_iterations_per_cta=1)
    assert limited.status == 'incomplete'
    assert 'cta_census_iteration_limit' in limited.unresolved
