"""Domain counting is owned by workload; P1 projection applies weights once."""
from types import SimpleNamespace as NS
from tilesight_for_tilelang.semantics.contracts import SourceRef, OperationFact, OperationWorkResult, LocalWorkQuantity
from tilesight_for_tilelang.semantics.workload.binding import bind_source_work
from tilesight_for_tilelang.semantics.workload.projection import project_instance_work
from tilesight_for_tilelang.semantics.scheduling_plan.instance_inputs import InstanceInput


def source_work(executions, basis='scalar_invocation', local=1):
    participants = NS(definite=True, full_cta=True, box=NS(bounds=((0, 128),)))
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
    subset = NS(definite=True, full_cta=False, box=NS(bounds=((32, 64),)))
    row, = project_instance_work(bound, (InstanceInput('i', bound.operations[0].source_id, (), (1, 1), subset),))
    assert row.quantities[0].value == 32


def test_unresolved_weight_retains_quantity_gap_not_zero():
    bound, participants = source_work(())
    row, = project_instance_work(bound, (InstanceInput('i', bound.operations[0].source_id, (), None, participants),))
    assert row.quantities[0].value is None
    assert 'instance_weight_unresolved' in row.issues
