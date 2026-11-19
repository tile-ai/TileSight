from dataclasses import replace
import pytest

from tilesight_for_tilelang.semantics.model_facts import (
    Access, Dependency, Launch, Operation, Pipeline, Quantity, ParticipantCountFact)
from tilesight_for_tilelang.semantics.scheduling_plan.composition.operation_graph import (
    normalize_operation_graph)
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import (
    ProgramTable, Region, ScalarComputeSpec, SyncSpec)
from tilesight_for_tilelang.semantics.scheduling_plan.composition.tile_work_binding import (
    bind_tile_work, close_program, tile_work_binding_report)


def draft(*operations, trip_count=16):
    ids = tuple(row.instance_id for row in operations)
    pipeline = Pipeline('body', ids, ())
    root = Region('loop:k', 'loop', (Region('body', 'pipeline', pipeline='body'),),
                  trip_count=trip_count, coordinate_ref='loop:k')
    return ProgramTable('unit', root, (pipeline,), tuple(operations),
                        Launch('main', (('blockIdx.x', 1),), 32))


def scalar(identity='add', value=7., *, attributes=()):
    return Operation(identity, 'source:' + identity, 'actor', 'scalar', 'add', 'float32',
        (Quantity('operation_count', 'operations', value, 'scalar_invocation'),),
        attributes=attributes)


def test_transformed_transfer_uses_tile_bytes_even_when_rectangular_projection_exists():
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import TransferSpec
    # Equal byte counts alone do not turn a gather into contiguous cache access.
    src = Access('image', 'global', 'read', 'float16', (64, 32), (0, 0),
                 (64, 32), projection=(), element_bytes=2)
    dst = replace(src, buffer='tile', storage='smem', mode='write')
    row = Operation('im2col', 'source', 'actor', 'copy', 'im2col', 'float16',
                    (Quantity('declared_read_bytes', 'bytes', 4096, 'closed_tile'),
                     Quantity('declared_write_bytes', 'bytes', 4096, 'closed_tile')),
                    (src, dst), attributes=(('address_transform', 'im2col'),
                        ('transfer_engine', 'tma'),
                        ('transfer_cost_policy', 'im2col/full_destination_tile_bytes/v1')))
    result = bind_tile_work(draft(row))
    assert not result.requirements
    spec = result.operations[0].primitive
    assert isinstance(spec, TransferSpec) and spec.bytes == 4096 and spec.access is None
    assert spec.engine == 'tma'
    assert ('im2col', 'transformed_address_cache_reuse_not_modeled') in result.assumptions


def test_structural_loop_does_not_rescale_projected_quantity():
    prepared, _ = normalize_operation_graph(draft(scalar(), trip_count=16))
    result = bind_tile_work(prepared)
    primitive, = result.operations
    assert isinstance(primitive.primitive, ScalarComputeSpec)
    assert primitive.primitive.count == 7.
    assert result.ledger[0].scale == 1.


@pytest.mark.parametrize('dtype,units',[('uint16',1.),('uint32',1.),('uint64',2.)])
def test_unsigned_integer_cost_uses_width_without_changing_operation_count(dtype,units):
    row=replace(scalar(),dtype=dtype)
    result=bind_tile_work(draft(row))
    assert not result.requirements
    primitive=result.operations[0].primitive
    assert primitive.count==7. and primitive.issue_units==units
    assert primitive.compute_dtype==dtype
    assert any(dtype in reason for _,reason in result.assumptions)


def test_ws_averaged_scalar_basis_is_not_rescaled():
    operation = scalar('average', 2.5, attributes=(('ws_average', 'representative_task_mean'),))
    prepared, _ = normalize_operation_graph(draft(operation, trip_count=64))
    result = bind_tile_work(prepared)
    assert result.operations[0].primitive.count == 2.5
    assert result.operations[0].actor == 'actor'


@pytest.mark.parametrize('name,input_dtype', [('convert', 'float32'), ('conditional', 'float8_e4m3fn')])
def test_audited_fp8_cost_omission_retains_events_and_source_work(name, input_dtype):
    row = replace(scalar('fp8'), name=name, dtype='float8_e4m3fn',
                  attributes=(('input_dtype', input_dtype), ('compute_dtype', 'float8_e4m3fn')))
    table = draft(row)
    result = bind_tile_work(table)
    assert not result.requirements
    event, = result.operations
    assert event.primitive == SyncSpec()
    assert (event.instance_id, event.source_id, event.actor) == (row.instance_id, row.source_id, row.actor)
    assert result.assumptions == ((row.instance_id,
        'fp8_cuda_' + name + '_compute_cost_omitted; dependencies_retained'),)
    closed = close_program(table, result)
    assert closed.root == table.root and closed.pipelines == table.pipelines
    assert row.quantities[0].value == 7.


@pytest.mark.parametrize('name,input_dtype,dtype', [
    ('add', 'float8_e4m3fn', 'float8_e4m3fn'),
    ('convert', 'float8_e4m3fn', 'float32'),
    ('convert', 'float16', 'float8_e4m3fn'),
    ('conditional', 'float32', 'float32'),
    ('convert', 'float32', 'float8_e5m2'),
])
def test_fp8_cost_omission_does_not_cover_other_operations(name, input_dtype, dtype):
    row = replace(scalar(), name=name, dtype=dtype,
                  attributes=(('input_dtype', input_dtype), ('compute_dtype', dtype)))
    result = bind_tile_work(draft(row))
    assert isinstance(result.operations[0].primitive, ScalarComputeSpec)
    assert not result.assumptions


def test_missing_physical_quantity_uses_detached_p3_participant_count_once():
    quantity = Quantity('operation_count', 'operations', None, 'scalar_invocation',
        local_value=2., counting_kind='physical_threads', instance_weight=(3, 2))
    operation = Operation('subset', 'source', 'actor', 'scalar', 'add', 'float32',
        (quantity,), participant_count=ParticipantCountFact(
            'exact_subset', 16, ('threadIdx.x',), ((0, 16),)))
    prepared, _ = normalize_operation_graph(draft(operation))
    result = bind_tile_work(prepared)
    assert result.operations[0].primitive.count == 48.
    assert ('subset', 'tile_count_from_p3_participants:exact_subset') in result.assumptions


def test_logical_quantity_does_not_multiply_physical_participants():
    quantity = Quantity('operation_count', 'operations', None, 'scalar_invocation',
        local_value=2., counting_kind='logical_elements', domain_count=5.,
        instance_weight=(1, 1))
    operation = Operation('logical', 'source', 'actor', 'scalar', 'add', 'float32',
        (quantity,), participant_count=ParticipantCountFact(
            'all_threads', 256, ('threadIdx.x',), ((0, 256),)))
    table = draft(operation)
    roundtrip = type(table).from_payload(table.payload())
    assert roundtrip.operations[0].participant_count == operation.participant_count
    assert roundtrip.operations[0].quantities[0].instance_weight == (1, 1)
    prepared, _ = normalize_operation_graph(roundtrip)
    result = bind_tile_work(prepared)
    assert result.operations[0].primitive.count == 10.
    assert ('logical', 'tile_count_from_workload_logical_domain') in result.assumptions


def test_binding_exactly_partitions_unregistered_operation():
    unknown = Operation('unknown', 'source', 'actor', 'rng', 'sample', 'float32')
    prepared, _ = normalize_operation_graph(draft(scalar(), unknown))
    result = bind_tile_work(prepared)
    assert [row.instance_id for row in result.operations] == ['add']
    requirement, = result.requirements
    assert requirement.instance_id == 'unknown'
    assert requirement.code == 'primitive_rule_unavailable:rng'
    report = tile_work_binding_report(result)
    assert report['execution_status'] == 'completed_with_requirements'
    closed = close_program(prepared, result)
    assert closed.schema == 'tilesight-program-table/v1'
    assert {row.instance_id for row in closed.operations} == {'add', 'unknown'}


def test_proven_inactive_operation_is_retained_as_zero_work():
    inactive = Operation('dead', 'source:dead', 'actor', 'scalar', 'store', 'float32',
                         disposition='inactive')
    prepared, _ = normalize_operation_graph(draft(inactive))
    result = bind_tile_work(prepared)
    assert result.requirements == ()
    assert isinstance(result.operations[0].primitive, SyncSpec)
    assert ('dead', 'inactive_zero_work') in result.assumptions


def test_inactive_zero_work_preserves_surrounding_dependency_chain():
    before, after = scalar('before'), scalar('after')
    inactive = Operation('dead', 'source:dead', 'actor', 'scalar', 'store', 'float32',
                         disposition='inactive')
    dependencies = (
        Dependency('before', 'done', 'dead', 'start', 0),
        Dependency('dead', 'done', 'after', 'start', 0),
    )
    pipeline = Pipeline('body', ('before', 'dead', 'after'), dependencies)
    root = Region('body', 'pipeline', pipeline='body')
    table = ProgramTable('unit', root, (pipeline,), (before, inactive, after),
                         Launch('main', (('blockIdx.x', 1),), 32))
    prepared, _ = normalize_operation_graph(table)
    result = bind_tile_work(prepared)
    closed = close_program(prepared, result)
    assert closed.pipelines[0].operations == ('before', 'dead', 'after')
    assert closed.pipelines[0].dependencies == dependencies
    zero = next(row.primitive for row in result.operations if row.instance_id == 'dead')
    assert isinstance(zero, SyncSpec)
    assert zero.timing_seconds == 0.


def test_copy_decomposition_is_final_before_tile_work_binding():
    copy = Operation('copy', 'source', 'actor', 'copy', 'copy', 'float32',
        (Quantity('declared_read_bytes', 'bytes', 64., 'tile'),
         Quantity('declared_write_bytes', 'bytes', 32., 'tile')),
        (Access('R', 'register', 'read', 'float32', (16,), ('0',), (16,), element_bytes=4.),
         Access('S', 'smem', 'write', 'float16', (16,), ('0',), (16,), element_bytes=2.)))
    prepared, graph = normalize_operation_graph(draft(copy))
    assert {row.instance_id for row in graph.operations} == {'copy:cast', 'copy'}
    result = bind_tile_work(prepared)
    assert {row.instance_id for row in result.operations} == {'copy:cast', 'copy'}
    edge, = prepared.pipelines[0].dependencies
    assert (edge.source, edge.target) == ('copy:cast', 'copy')


def test_w4a16_cost_components_keep_closed_counts_and_dependency_endpoints():
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.decomposition import decompose_operations
    operation = Operation('unpack', 'source', 'actor', 'scalar', 'call_extern', 'float16',
        (Quantity('integer_ops', 'operations', 64., 'closed_tile'),
         Quantity('flops', 'flops', 64., 'closed_tile'),
         Quantity('select_count', 'operations', 32., 'closed_tile')),
        attributes=(('cost_implementation', 'w4a16_dequant_word/source_invocation/v1'),
                    ('compute_dtype', 'uint32')))
    edges = (Dependency('before', 'done', 'unpack', 'start', 0),
             Dependency('unpack', 'done', 'after', 'start', 1))
    rows, rewritten, _ = decompose_operations((operation,), edges)
    assert [r.name for r in rows] == ['bitwise_and', 'sub', 'select']
    assert [next(q.value for q in r.quantities if q.metric == 'operation_count') for r in rows] == [64., 64., 32.]
    assert [dict(r.attributes)['compute_dtype'] for r in rows] == ['uint32', 'float16', 'float16']
    assert rewritten[:2] == (Dependency('before', 'done', 'unpack:bits', 'start', 0), edges[1])
    assert rows[-1].instance_id == operation.instance_id
    assert all(r.source_id == 'source' and r.actor == 'actor' for r in rows)
    assert dict(operation.attributes)['compute_dtype'] == 'uint32'


def test_reuse_dependency_exists_before_tile_work_binding():
    source = scalar('source')
    reuse = scalar('reuse', 0., attributes=(('reuse_instance', 'source'),
                                            ('reuse_source', 'source-op')))
    prepared, _ = normalize_operation_graph(draft(source, reuse))
    edge, = prepared.pipelines[0].dependencies
    assert (edge.source, edge.source_event, edge.target, edge.target_event) == (
        'source', 'done', 'reuse', 'start')
    result = bind_tile_work(prepared)
    assert {row.instance_id for row in result.operations} == {'source', 'reuse'}


def test_binding_is_tied_to_exact_normalized_draft():
    left, _ = normalize_operation_graph(draft(scalar()))
    right, _ = normalize_operation_graph(draft(replace(scalar(), actor='different-actor')))
    binding = bind_tile_work(left)
    with pytest.raises(ValueError, match='different normalized draft'):
        close_program(right, binding)


def test_binding_rejects_identity_drift_even_with_matching_digest_claim():
    prepared, _ = normalize_operation_graph(draft(scalar()))
    binding = bind_tile_work(prepared)
    malformed = replace(binding, operations=(replace(binding.operations[0], actor='different-actor'),))
    with pytest.raises(ValueError, match='identity differs'):
        close_program(prepared, malformed)
