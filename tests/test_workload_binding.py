"""Domain counting is owned by workload; P1 projection applies weights once."""
from types import SimpleNamespace as NS
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.contracts import SourceRef, OperationFact, OperationWorkResult, LocalWorkQuantity
from tilesight_for_tilelang.semantics.workload.binding import bind_source_work
from tilesight_for_tilelang.semantics.workload.projection import project_instance_work
from tilesight_for_tilelang.semantics.scheduling_plan.instance_inputs import InstanceInput
from tilesight_for_tilelang.semantics.participant_domains import ParticipantDomain
from tilesight_for_tilelang.semantics.dependency_pass.geometry import Box


def source_work(executions, basis='scalar_invocation', local=1, participants=None):
    participants = participants or ParticipantDomain(('threadIdx.x',), Box(((0, 128),)), True, True)
    axes = tuple(NS(execution=k, extent=NS(value=n)) for k, n in executions)
    tree = NS(occurrence=(0,), context=NS(axes=axes, participants=participants), children=())
    fact = OperationFact(SourceRef(('root',)), (0,), ('value',), 'ctx', 'actor', 'bound', 'scalar', 'add',
        (LocalWorkQuantity('operation_count', 'operations', local, 'exact_numeric', basis),))
    bound = bind_source_work(NS(normalized_root=tree), OperationWorkResult((fact,), None))
    return bound, participants


def test_logical_elements_exclude_physical_and_temporal_multipliers():
    bound, participants = source_work((('parallel_element', 128), ('parallel_element', 16), ('temporal', 7), ('thread', 128)))
    assert bound.operations[0].scalar_count == 2048
    rows = project_instance_work(bound, (InstanceInput('instance', bound.operations[0].source_id, (), (3, 2), participants),))
    assert rows[0].quantities[0].value == 3072
    assert rows[0].multiplicity == (3, 2)


def test_collective_is_not_multiplied_by_thread_or_element_domain():
    bound, participants = source_work((('parallel_element', 2048),), 'collective_invocation', 4096)
    row, = project_instance_work(bound, (InstanceInput('i', bound.operations[0].source_id, (), (1, 1), participants),))
    assert row.quantities[0].value == 4096


def test_physical_participant_specialization_uses_explicit_p1_input():
    bound, _ = source_work((('thread', 128),))
    subset = ParticipantDomain(('threadIdx.x',), Box(((32, 64),)), True, False)
    row, = project_instance_work(bound, (InstanceInput('i', bound.operations[0].source_id, (), (1, 1), subset),))
    assert row.quantities[0].value == 32


def test_unresolved_weight_retains_quantity_gap_not_zero():
    bound, participants = source_work(())
    row, = project_instance_work(bound, (InstanceInput('i', bound.operations[0].source_id, (), None, participants),))
    assert row.quantities[0].value is None
    assert 'instance_weight_unresolved' in row.issues


def test_inactive_projection_retains_identity_without_cost():
    bound, participants = source_work((('parallel_element', 8),))
    row, = project_instance_work(bound, (InstanceInput(
        'dead', bound.operations[0].source_id, (), (1, 1), participants,
        activation='inactive'),))
    assert row.instance_id == 'dead'
    assert row.quantities == ()
    assert row.disposition == 'inactive'


@needs_tilelang
@pytest.mark.parametrize('predicate_kind,expected_status,expected_activation', (
    ('empty', 'inactive', 'inactive'),
    ('unknown', 'unresolved', 'active'),
))
def test_instance_projection_builder_distinguishes_empty_from_unknown(
        predicate_kind, expected_status, expected_activation):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.contracts import SourceRef
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    from tilesight_for_tilelang.semantics.scoped_context import snapshot_expressions
    from tilesight_for_tilelang.semantics.workload.instance_projection import (
        build_instance_work_projection)
    t = tvm.tirx
    i = t.Var('i', 'int32')
    unknown = t.Var('unknown', 'int32')
    axis = NS(execution='parallel_element', variable=i, numeric_minimum=0,
              numeric_extent=8, source=SourceRef(('loop',)), physical_tag=None,
              extent=NS(value=t.IntImm('int32', 8)))
    expression = i >= 8 if predicate_kind == 'empty' else i < unknown
    predicate = NS(value=expression if predicate_kind == 'empty' else None,
                   original=expression)
    expressions = ExpressionContext({})
    expressions.bind_range(i, tvm.ir.Range.from_min_extent(
        t.IntImm('int32', 0), t.IntImm('int32', 8)))
    context = NS(context=NS(axes=(axis,), predicates=(predicate,),
        expressions=snapshot_expressions(expressions), empty=False))
    bound, participants = source_work((('parallel_element', 8),))
    source_id = bound.operations[0].source_id
    projection = NS(current_operation_id='placement', workload_ref=source_id,
                    current_domain_ref='domain', charging_relation='owner',
                    charge_ref=None, diagnostics=())
    instance = NS(instance_id='instance', source_operation_id='placement', bindings=(),
                  disposition='active', participants=participants, pipeline_id=None,
                  segment_id=None, cost_weight=(1, 1))
    execution = NS(selected=NS(operation_projections=(projection,)),
                   operations=(NS(operation_id='placement', context=context),),
                   instances=(instance,))
    projected, = build_instance_work_projection(execution)
    assert projected.logical_count_status == expected_status
    assert projected.activation == expected_activation
    row, = project_instance_work(bound, (InstanceInput(
        projected.instance_id, projected.workload_ref, (), (1, 1),
        projected.participant_domain, projected.work_scope_ref,
        projected.current_operation_id, projected.logical_count,
        projected.logical_count_status, projected.activation,
        projected.charging_relation, projected.charge_ref,
        projected.lineage_ref, projected.diagnostics),))
    assert row.disposition == ('inactive' if predicate_kind == 'empty' else 'costed')
    assert (row.quantities == ()) == (predicate_kind == 'empty')
    if predicate_kind == 'unknown':
        assert 'logical_element_predicate_unresolved' in row.issues


def test_conditional_full_cta_membership_preserves_per_invocation_logical_work():
    domain=ParticipantDomain(('threadIdx.x',),Box(((0,128),)),False,False,
        conditions=('k % 2 == 0',),membership_definite=True,membership_full_cta=True)
    bound,_=source_work((('parallel_element',256),),participants=domain)
    source,=bound.operations
    assert source.scalar_count==256 and source.logical_participants is None
    assert not source.issues
    row,=project_instance_work(bound,(InstanceInput('i',source.source_id,(),(1,1),domain),))
    assert row.quantities[0].value==256 and not row.issues


def test_partial_non_ws_logical_domain_binds_without_a_ws_role():
    participants = ParticipantDomain(('threadIdx.x',), Box(((0, 32),)), True, False)
    axis = NS(execution='parallel_element', extent=NS(value=16))
    operation = NS(occurrence=(0, 0), loop=None,
                   context=NS(axes=(axis,), participants=participants), children=())
    entry = NS(occurrence=(0,), loop=axis,
               context=NS(axes=(axis,), participants=participants),
               children=(('body', operation),))
    fact = OperationFact(SourceRef(('root',)), (0, 0), ('value',), 'ctx', 'actor', 'bound',
        'scalar', 'add', (LocalWorkQuantity('operation_count', 'operations', 1,
                                           'exact_numeric', 'scalar_invocation'),))
    bound = bind_source_work(NS(normalized_root=entry), OperationWorkResult((fact,), None))
    source, = bound.operations
    assert source.scalar_count == 16
    assert source.logical_participants == participants
    assert not source.issues
    row, = project_instance_work(bound, (InstanceInput('i', source.source_id, (), (1, 1), participants),))
    assert row.quantities[0].value == 16
    assert not row.issues


def test_partial_non_ws_logical_domain_rejects_a_different_p1_domain():
    participants = ParticipantDomain(('threadIdx.x',), Box(((0, 32),)), True, False)
    axis = NS(execution='parallel_element', extent=NS(value=16))
    operation = NS(occurrence=(0, 0), loop=None,
                   context=NS(axes=(axis,), participants=participants), children=())
    entry = NS(occurrence=(0,), loop=axis,
               context=NS(axes=(axis,), participants=participants),
               children=(('body', operation),))
    fact = OperationFact(SourceRef(('root',)), (0, 0), ('value',), 'ctx', 'actor', 'bound',
        'scalar', 'add', (LocalWorkQuantity('operation_count', 'operations', 1,
                                           'exact_numeric', 'scalar_invocation'),))
    bound = bind_source_work(NS(normalized_root=entry), OperationWorkResult((fact,), None))
    narrower = ParticipantDomain(('threadIdx.x',), Box(((0, 16),)), True, False)
    row, = project_instance_work(bound, (InstanceInput('i', bound.operations[0].source_id,
                                                        (), (1, 1), narrower),))
    assert row.quantities[0].value is None
    assert 'logical_instance_participant_mismatch' in row.issues


def test_unresolved_source_domain_does_not_claim_an_instance_mismatch():
    uncertain = ParticipantDomain(('threadIdx.x',), Box(((0, 32),)), False, False)
    axis = NS(execution='parallel_element', extent=NS(value=16))
    operation = NS(occurrence=(0, 0), loop=None,
                   context=NS(axes=(axis,), participants=uncertain), children=())
    entry = NS(occurrence=(0,), loop=axis,
               context=NS(axes=(axis,), participants=uncertain),
               children=(('body', operation),))
    fact = OperationFact(SourceRef(('root',)), (0, 0), ('value',), 'ctx', 'actor', 'bound',
        'scalar', 'add', (LocalWorkQuantity('operation_count', 'operations', 1,
                                           'exact_numeric', 'scalar_invocation'),))
    bound = bind_source_work(NS(normalized_root=entry), OperationWorkResult((fact,), None))
    exact = ParticipantDomain(('threadIdx.x',), Box(((0, 32),)), True, False)
    row, = project_instance_work(bound, (InstanceInput('i', bound.operations[0].source_id,
                                                        (), (1, 1), exact),))
    assert row.quantities[0].value is None
    assert 'logical_participant_membership_unresolved' in row.issues
    assert 'logical_instance_participant_mismatch' not in row.issues
