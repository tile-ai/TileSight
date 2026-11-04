from dataclasses import replace
import json
import pytest
from conftest import needs_tilelang

from tilesight_for_tilelang.semantics.model_facts import (
    Access, Dependency, Launch, Operation, Pipeline, Quantity)
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import (
    AnalyzableProgramTable, LoopCoordinate, ProgramTable, Region, ScalarComputeSpec,
    TransferSpec)
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.normalize import normalize_program
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.validation import validate_analyzable_table


def draft(operation, *, dependencies=()):
    pipeline = Pipeline('body', (operation.instance_id,), dependencies)
    root = Region('loop:k', 'loop', (Region('body', 'pipeline', pipeline='body'),),
                  trip_count=4, coordinate_ref='loop:k')
    return ProgramTable('unit', root, (pipeline,), (operation,),
                        Launch('main', (('blockIdx.x', 1),), 32))


def test_scalar_draft_closes_and_v2_round_trips():
    operation = Operation('add', 'source', 'actor', 'scalar', 'add', 'float32',
        (Quantity('operation_count', 'operations', 32., 'scalar_invocation'),))
    result = normalize_program(draft(operation))
    assert result.requirements == ()
    assert isinstance(result.table, AnalyzableProgramTable)
    assert isinstance(result.table.operations[0].primitive, ScalarComputeSpec)
    detached = AnalyzableProgramTable.from_payload(json.loads(json.dumps(result.table.payload())))
    assert detached == result.table


def test_incomplete_draft_stays_reportable_and_is_not_closed():
    operation = Operation('add', 'source', 'actor', 'scalar', 'add', 'float32',
        (Quantity('operation_count', 'operations', None, 'scalar_invocation'),))
    result = normalize_program(draft(operation))
    assert result.table is None
    assert ('add', 'scalar_operation_count_unresolved') in result.requirements
    assert result.draft.payload()['schema'] == 'tilesight-program-table/v1'


def test_cache_projection_is_tagged_with_stable_enclosing_loop():
    access = Access('A', 'global', 'read', 'float32', (16,), ('k',), (16,),
                    projection=('loop:k',), element_bytes=4.)
    target = Access('S', 'smem', 'write', 'float32', (16,), ('0',), (16,), element_bytes=4.)
    operation = Operation('copy', 'source', 'actor', 'copy', 'copy', 'float32',
        (Quantity('declared_read_bytes', 'bytes', 64., 'tile'),
         Quantity('declared_write_bytes', 'bytes', 64., 'tile')),
        (access, target))
    result = normalize_program(draft(operation))
    primitive = result.table.operations[0].primitive
    assert isinstance(primitive, TransferSpec)
    assert primitive.bytes is None and primitive.access is not None
    assert primitive.access.projection == (LoopCoordinate('loop:k'),)
    assert primitive.access.tensor.endswith(':loop:k')


def test_closed_validation_rejects_duplicate_dependencies():
    operation = Operation('add', 'source', 'actor', 'scalar', 'add', 'float32',
        (Quantity('operation_count', 'operations', 32., 'scalar_invocation'),))
    closed = normalize_program(draft(operation)).table
    edge = Dependency('add', 'done', 'add', 'start', 1)
    malformed = replace(closed, pipelines=(replace(closed.pipelines[0], dependencies=(edge, edge)),))
    with pytest.raises(ValueError, match='duplicate dependency'):
        validate_analyzable_table(malformed)


def test_public_analyze_rejects_draft_without_implicit_upgrade():
    from tilesight_for_tilelang.semantics.program_binding.analysis import analyze_table
    operation = Operation('add', 'source', 'actor', 'scalar', 'add', 'float32',
        (Quantity('operation_count', 'operations', 32., 'scalar_invocation'),))
    with pytest.raises(TypeError, match='closed AnalyzableProgramTable'):
        analyze_table(draft(operation), object(), object())


def test_malformed_transfer_is_rejected_before_emission():
    operation = Operation('copy', 'source', 'actor', 'copy', 'copy', 'float32',
        (Quantity('declared_read_bytes', 'bytes', 64., 'tile'),
         Quantity('declared_write_bytes', 'bytes', 64., 'tile')),
        (Access('A', 'global', 'read', 'float32', (16,), ('0',), (16,), element_bytes=4.),
         Access('S', 'smem', 'write', 'float32', (16,), ('0',), (16,), element_bytes=4.)))
    closed = normalize_program(draft(operation)).table
    row = closed.operations[0]
    malformed = replace(closed, operations=(replace(row,
        primitive=replace(row.primitive, constructor='nonsense')),))
    with pytest.raises(ValueError, match='constructor or direction'):
        validate_analyzable_table(malformed)


def test_converting_copy_decomposes_once_and_rewrites_internal_endpoint():
    operation = Operation('copy', 'source', 'actor', 'copy', 'copy', 'float32',
        (Quantity('declared_read_bytes', 'bytes', 64., 'tile'),
         Quantity('declared_write_bytes', 'bytes', 32., 'tile')),
        (Access('R', 'register', 'read', 'float32', (16,), ('0',), (16,), element_bytes=4.),
         Access('S', 'smem', 'write', 'float16', (16,), ('0',), (16,), element_bytes=2.)))
    first = normalize_program(draft(operation))
    assert [row.instance_id for row in first.table.operations] == ['copy:cast', 'copy']
    edge, = first.table.pipelines[0].dependencies
    assert (edge.source, edge.source_event, edge.target, edge.target_event) == (
        'copy:cast', 'done', 'copy', 'start')
    second = normalize_program(first.draft)
    assert [row.instance_id for row in second.table.operations] == ['copy:cast', 'copy']


@needs_tilelang
def test_signed_distance_survives_v2_and_region_emission():
    from tilesight_for_tilelang.backend import load
    from tilesight_for_tilelang.semantics.program_binding.operations import emit_operations
    from tilesight_for_tilelang.semantics.program_binding.regions import build_binding_index, emit_regions
    operation = Operation('add', 'source', 'actor', 'scalar', 'add', 'float32',
        (Quantity('operation_count', 'operations', 32., 'scalar_invocation'),))
    edge = Dependency('add', 'done', 'add', 'start', -1)
    closed = normalize_program(draft(operation, dependencies=(edge,))).table
    index = build_binding_index(closed)
    emitted = emit_operations(closed, load().sight, index)
    regions = emit_regions(closed, load().sight, emitted.operations, index)
    dependency, = regions.body.body.dependencies
    assert dependency.distance == -1
