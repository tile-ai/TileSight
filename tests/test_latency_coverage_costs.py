from dataclasses import replace
import pytest

from test_tile_work_binding import draft, scalar
from tilesight_for_tilelang.semantics.model_facts import Access, Operation, Quantity, Dependency
from tilesight_for_tilelang.semantics.scheduling_plan.composition.operation_graph import normalize_operation_graph
from tilesight_for_tilelang.semantics.scheduling_plan.composition.tile_work_binding import bind_tile_work
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import SyncSpec, ReductionComputeSpec
from tilesight_for_tilelang.semantics.workload.scan_cost import segmented_scan_adds


def access(buffer, storage, mode, dtype='float32', width=4):
    return Access(buffer, storage, mode, dtype, (16,), (0,), (16,), element_bytes=width)


def test_global_copy_preserves_both_traffic_legs_and_event_distances():
    op = Operation('copy', 'source', 'actor', 'copy', 'copy', 'float32',
        (Quantity('declared_read_bytes', 'bytes', 64., 'collective_invocation'),
         Quantity('declared_write_bytes', 'bytes', 64., 'collective_invocation')),
        (access('a', 'global', 'read'), access('b', 'global', 'write')))
    table = draft(scalar('before'), op, scalar('after'))
    edges = (Dependency('before', 'done', 'copy', 'start', 2),
             Dependency('copy', 'done', 'after', 'start', 3),
             Dependency('copy', 'start', 'after', 'start', 0))
    table = replace(table, pipelines=(replace(table.pipelines[0], dependencies=edges),))
    result, _ = normalize_operation_graph(table)
    assert result.pipelines[0].dependencies == (
        replace(edges[0], target='copy:load'), edges[1], replace(edges[2], source='copy:load'),
        Dependency('copy:load', 'done', 'copy', 'start', 0))
    binding = bind_tile_work(result)
    assert not binding.requirements
    copies = [o for o in binding.operations if o.source_id == 'source']
    assert [(o.primitive.src_storage, o.primitive.dst_storage, o.primitive.bytes) for o in copies] == [
        ('global', 'register', 64.), ('register', 'global', 64.)]
    again, _ = normalize_operation_graph(result)
    assert again.operations == result.operations


def test_global_copy_dtype_conversion_chains_load_cast_store_once():
    op = Operation('copy', 'source', 'actor', 'copy', 'copy', 'float16',
        (Quantity('declared_read_bytes', 'bytes', 64., 'collective_invocation'),
         Quantity('declared_write_bytes', 'bytes', 32., 'collective_invocation')),
        (access('a', 'global', 'read'), access('b', 'global', 'write', 'float16', 2)))
    table, _ = normalize_operation_graph(draft(op))
    result = bind_tile_work(table)
    assert not result.requirements
    assert [o.instance_id for o in result.operations] == ['copy:load', 'copy:cast', 'copy']
    assert result.operations[1].primitive.count == 16.
    assert result.operations[2].primitive.bytes == 32.


def test_atomic_cost_keeps_source_and_complete_dependency():
    op = Operation('atomic', 'source', 'actor', 'atomic_scalar', 'tl.atomic_add_ret_elem_op', 'int32',
        (Quantity('atomic_update_count', 'operations', 8., 'scalar_invocation', buffer='s'),
         Quantity('declared_read_bytes', 'bytes', 32., 'scalar_invocation', buffer='s'),
         Quantity('declared_write_bytes', 'bytes', 32., 'scalar_invocation', buffer='s')),
        (access('s', 'smem', 'read_write', 'int32'),))
    original = draft(op, scalar('consumer'))
    edge = Dependency('atomic','done','consumer','start',2)
    original = replace(original,pipelines=(replace(original.pipelines[0],dependencies=(edge,)),))
    table, _ = normalize_operation_graph(original)
    assert edge in table.pipelines[0].dependencies
    result = bind_tile_work(table)
    assert not result.requirements
    assert [o.instance_id for o in result.operations][:3] == ['atomic:read', 'atomic:update', 'atomic']
    assert {o.source_id for o in result.operations[:3]} == {'source'}
    assert result.operations[1].primitive.count == 8.
    assert all(reason == 'atomic_rmw_no_contention' for _, reason in result.assumptions)


@pytest.mark.parametrize('n,reverse,expected', [(0,False,0),(1,False,0),(32,False,129),
    (33,False,130),(33,True,161),(256,False,1256),(256,True,1256)])
def test_scan_cost_handles_tail_and_direction(n, reverse, expected):
    assert segmented_scan_adds(n, reverse) == expected


def test_empty_scan_preserves_event_without_zero_byte_requirements():
    op = Operation('empty','source','actor','scan','tl.tileop.cumsum','float32',
        tuple(Quantity(metric,unit,0.,'collective_invocation') for metric,unit in (
            ('implementation_add_count','operations'),('declared_read_bytes','bytes'),
            ('declared_write_bytes','bytes'))),
        (access('s','smem','read'),access('s','smem','write')))
    table, _ = normalize_operation_graph(draft(op))
    result = bind_tile_work(table)
    assert not result.requirements
    assert len(result.operations) == 1
    assert result.operations[0].instance_id == 'empty'
    assert isinstance(result.operations[0].primitive,SyncSpec)


def test_scan_logical_and_implementation_work_are_distinct():
    op = Operation('scan', 'source', 'actor', 'scan', 'tl.tileop.cumsum', 'float32',
        tuple(Quantity(metric, unit, value, 'collective_invocation') for metric, unit, value in (
            ('combine_count','operations',1020.), ('implementation_add_count','operations',5024.),
            ('declared_read_bytes','bytes',4096.), ('declared_write_bytes','bytes',4096.))),
        (access('s','smem','read'), access('s','smem','write')))
    table, _ = normalize_operation_graph(draft(op))
    result = bind_tile_work(table)
    assert not result.requirements
    assert result.operations[1].primitive.count == 5024.
    assert result.operations[0].primitive.bytes == result.operations[2].primitive.bytes == 4096.
    assert op.quantities[0].value == 1020.


def test_rng_policy_preserves_inventory_with_zero_resources():
    op = Operation('rng', 'source', 'actor', 'rng_sample', 'tl.rng_rand_float', 'float32',
                   (Quantity('random_sample_count','operations',2048.,'scalar_invocation'),))
    table = draft(op)
    result = bind_tile_work(table)
    assert not result.requirements
    assert isinstance(result.operations[0].primitive, SyncSpec)
    assert table.operations[0].quantities[0].value == 2048.
    assert result.assumptions == (('rng','rng_cost_ignored_non_dominant'),)


def test_allreduce_primitive_consumes_closed_group_count_without_thread_rescaling():
    op = Operation('reduce','source','actor','allreduce','tirx.tvm_thread_allreduce','float32',
        (Quantity('combine_count','operations',254.,'collective_group'),),
        attributes=(('reducer','sum'),('reduction_extent','128'),('collective_group_count','2'),
                    ('tuple_size','1'),('result_dtype','float32')))
    result = bind_tile_work(draft(op))
    assert not result.requirements
    spec = result.operations[0].primitive
    assert isinstance(spec, ReductionComputeSpec)
    assert spec.combine_count == 254. and spec.input_shape == (2,128)


@pytest.mark.parametrize('kind,reducer', [('absmax', 'max'), ('abssum', 'sum')])
@pytest.mark.parametrize('clear,combines', [(True, 508.), (False, 512.)])
def test_absolute_reduction_preserves_work_dtype_and_event_contract(kind, reducer, clear, combines):
    src = Access('input', 'register', 'read', 'bfloat16', (4,128), (0,0), (4,128), element_bytes=2.)
    dst = Access('output', 'register', 'conditional_read_write', 'float32', (4,), (0,), (4,), element_bytes=4.)
    op = Operation('reduce', 'source', 'actor', 'reduction', kind, 'bfloat16',
        (Quantity('abs_count', 'operations', 256., 'collective_invocation'),
         Quantity('combine_count', 'operations', combines / 2, 'collective_invocation')),
        (src, dst), multiplicity=(1,2), attributes=(('axis','1'),('clear',str(int(clear))),
            ('input_dtype','bfloat16'),('compute_dtype','bfloat16')))
    edges = (Dependency('before','done','reduce','start',2),
             Dependency('reduce','done','after','start',3),
             Dependency('reduce','start','after','start',0),
             Dependency('reduce','done','reduce','start',1))
    table = draft(scalar('before'), op, scalar('after'))
    table = replace(table, pipelines=(replace(table.pipelines[0], dependencies=edges),))
    normalized, _ = normalize_operation_graph(table)
    assert normalized.pipelines[0].dependencies == (
        replace(edges[0], target='reduce:abs'), edges[1],
        replace(edges[2], source='reduce:abs'), replace(edges[3], target='reduce:abs'),
        Dependency('reduce:abs','done','reduce','start',0))
    result = bind_tile_work(normalized)
    assert not result.requirements
    absolute, reduction = [o for o in result.operations if o.source_id == 'source']
    assert absolute.actor == reduction.actor == 'actor'
    assert absolute.primitive.op_class == 'abs'
    assert absolute.primitive.count == 256.  # Already scaled; do not multiply again.
    assert absolute.primitive.result_dtype == 'bfloat16'
    assert reduction.primitive.reducer == reducer
    assert reduction.primitive.combine_count == combines / 2
    assert reduction.primitive.input_dtype == 'bfloat16'
    assert reduction.primitive.output_dtype == 'float32'
    assert dict(normalized.operations[2].attributes)['clear'] == str(int(clear))
    again, _ = normalize_operation_graph(normalized)
    assert again == normalized


def test_absolute_reduction_missing_work_remains_a_requirement():
    op = Operation('reduce','source','actor','reduction','absmax','float32',
        (Quantity('combine_count','operations',15.,'collective_invocation'),),
        (access('a','register','read'), replace(access('b','register','write'), shape=(1,), extents=(1,))),
        attributes=(('axis','0'),))
    normalized, _ = normalize_operation_graph(draft(op))
    assert normalized.operations == (op,)
    assert bind_tile_work(normalized).requirements
