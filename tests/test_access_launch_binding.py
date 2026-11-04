"""Launch inputs, physical view identity, and explicit cache limitations."""
from types import SimpleNamespace as NS
from dataclasses import replace
import pytest
from conftest import needs_tilelang

pytestmark = needs_tilelang


def access(buffer, offsets, extents, *, storage='S'):
    return NS(buffer=buffer, offsets=tuple(offsets), extents=tuple(extents), strides=tuple(buffer.strides),
              element_offset=buffer.elem_offset, diagnostics=(), storage_ref=storage, mode='read', view_ref='view')


def axis(variable, extent, *, temporal=False, minimum=0):
    from tilesight_for_tilelang.semantics.contracts import SourceRef
    return NS(variable=variable, extent=NS(value=extent), minimum=NS(value=minimum),
              execution='temporal' if temporal else 'coherent_parameter',
              physical_tag=None if temporal else 'blockIdx.x', source=SourceRef(('loop',)))


def test_launch_binds_declared_integer_inputs_only():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.launch_projection import project_launch
    t = tvm.tirx
    n = t.Var('seq_len_q', 'int32')
    device = NS(grid=((n + 127) // 128, 16, 1), thread_count=384, dynamic_shared_bytes=1024)
    launch, issues = project_launch(device, {'seq_len_q': 8192})
    assert launch.grid == (('blockIdx.x', 64), ('blockIdx.y', 16), ('blockIdx.z', 1))
    assert launch.shared_bytes == 1024 and not issues
    for wrong in ({}, {'seq_len_q': [8192]}, {'seq_len_q': True}, {'seq_len_q': 8192.}):
        unknown, issues = project_launch(device, wrong)
        assert unknown.grid[0][1] is None and issues


def test_context_shapes_strides_offsets_and_representative_cta_are_distinct():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.operand_projection import access_row
    t = tvm.tirx
    n, bx = t.Var('N', 'int32'), t.Var('bx', 'int32')
    a = t.decl_buffer((n, 16), 'float32', strides=(32, 1), elem_offset=8)
    ctx = NS(vmap={n: t.IntImm('int32', 128)})
    row = access_row(access(a, (bx * 8 + 2, 0), (4, 16)), (axis(bx, 16),), {bx: 0}, context=ctx)
    assert row.shape == (128, 16) and row.strides == ('32', '1')
    assert row.projection == ('blockIdx.x',) and not row.issues
    assert 'bx' in row.offsets[0] and row.element_offset == '8'
    same = access_row(access(a, (bx * 8 + 2, 0), (4, 16)), (axis(bx, 16),), {}, context=ctx)
    other = access_row(access(a, (bx * 8 + 3, 0), (4, 16)), (axis(bx, 16),), {}, context=ctx)
    assert same.cache_identity == row.cache_identity != other.cache_identity


def test_overlapping_physical_stride_and_nonlinear_coordinate_are_not_exact():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.operand_projection import access_row
    t = tvm.tirx
    bx = t.Var('bx', 'int32')
    overlap = t.decl_buffer((2, 2), 'float32', strides=(1, 1))
    row = access_row(access(overlap, (bx, 0), (1, 1)), (axis(bx, 2),), {})
    assert row.projection is None and 'cache_layout_not_proven_injective' in row.issues
    a = t.decl_buffer((16,), 'float32')
    row = access_row(access(a, (bx // 4,), (1,)), (axis(bx, 16),), {})
    assert row.projection is None and 'cache_coordinate_not_disjoint_affine' in row.issues


def test_equivalent_transposed_views_share_axis_order_and_cache_identity():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.operand_projection import access_row
    t = tvm.tirx
    x, y = t.Var('x', 'int32'), t.Var('y', 'int32')
    ax, ay = axis(x, 4), axis(y, 4)
    ay.physical_tag = 'blockIdx.y'
    a = t.decl_buffer((8, 16), 'float32', strides=(16, 1))
    b = t.decl_buffer((16, 8), 'float32', strides=(1, 16))
    first = access_row(access(a, (x * 2, y * 4), (2, 4)), (ax, ay), {})
    second = access_row(access(b, (y * 4, x * 2), (4, 2)), (ax, ay), {})
    assert first.cache_identity == second.cache_identity
    assert first.projection == second.projection == ('blockIdx.x', 'blockIdx.y')


def test_temporal_coordinate_survives_until_region_binding():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.operand_projection import access_row
    t = tvm.tirx
    k = t.Var('k', 'int32')
    domain = axis(k, 4, temporal=True, minimum=2)
    a = t.decl_buffer((64,), 'float32')
    row = access_row(access(a, (k * 8,), (8,)), (domain,), {})
    assert row.projection == ('loop:' + domain.source.node_id,) and not row.issues
    specialized = access_row(access(a, (k * 8,), (8,)), (domain,), {k: 3})
    assert specialized.projection == () and specialized.offsets == ('24',)


def weighted_table():
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import (
        ProgramTable, Pipeline, Region, Operation, Access, Quantity, Launch)
    a = Access('A', 'global', 'read', 'float32', (256,), ('0',), (256,), projection=(), element_bytes=4.)
    b = replace(a, buffer='S', storage='smem', mode='write')
    op = Operation('copy', 'source', 'actor', 'copy', 'copy', 'float32',
        (Quantity('declared_read_bytes', 'bytes', 16384., 'collective_invocation'),
         Quantity('declared_write_bytes', 'bytes', 16384., 'collective_invocation')),
        (a, b), multiplicity=(16, 1))
    root = Region('loop', 'loop', (Region('body', 'pipeline', pipeline='p'),), trip_count=1)
    return ProgramTable('weighted', root, (Pipeline('p', ('copy',), ()),), (op,), Launch('main', (('blockIdx.x', 1),), 128))


@pytest.mark.parametrize('store', (False, True))
def test_weighted_copy_uses_work_once_without_allocating_larger_tile(store):
    from tilesight_for_tilelang.backend import load, arch
    from tilesight_for_tilelang.semantics.program_binding.analysis import analyze_table
    table = weighted_table()
    if store:
        op = table.operations[0]
        table = replace(table, operations=(replace(op, accesses=(replace(op.accesses[1], mode='read'),
                                                                replace(op.accesses[0], mode='write'))),))
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.normalize import normalize_program
    draft = table
    table = normalize_program(table).table
    ts = load()
    result = analyze_table(table, ts, arch(ts, 'H200_SXM', 'set_to_microbench'))
    assert not result.requirements and result.result is not None
    bound = tuple(result.program.op_sites())[0].op
    assert bound.bytes == 16384. and bound.access is None
    assert draft.operations[0].accesses[0].extents == (256,)
    traffic = result.result.launches['main'].traffic_total
    assert (traffic.payload_write_bytes if store else traffic.payload_read_bytes) == 16384.
    assert any('bytes_only_assume_miss' in reason for _, reason in result.assumptions)


def test_bytes_only_copy_does_not_require_cache_loop_binding():
    from tilesight_for_tilelang.backend import load
    from tilesight_for_tilelang.semantics.program_binding.operations import emit_operations
    from tilesight_for_tilelang.semantics.program_binding.regions import build_binding_index
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.normalize import normalize_program
    table = weighted_table()
    original = table.operations[0]
    missing = replace(original.accesses[0], projection=('loop:missing',))
    for weight in ((16, 1), (1, 1)):
        op = replace(original, accesses=(missing, original.accesses[1]), multiplicity=weight)
        normalized = normalize_program(replace(table, operations=(op,)))
        result = emit_operations(normalized.table, load().sight, build_binding_index(normalized.table))
        assert result.operations['copy'].bytes == 16384.
        assert any(reason == 'cache_loop_reference_not_bound' for _, reason in normalized.assumptions)


def test_loop_cache_axis_is_resolved_per_enclosing_region():
    from tilesight_for_tilelang.backend import load
    from tilesight_for_tilelang.semantics.program_binding.operations import emit_operations
    from tilesight_for_tilelang.semantics.program_binding.regions import emit_regions, build_binding_index
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.normalize import normalize_program
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import Pipeline, Region, ProgramTable
    table = weighted_table()
    op = table.operations[0]
    q = tuple(replace(q, value=1024.) for q in op.quantities)
    a = replace(op.accesses[0], projection=('loop:k',), cache_identity='view:same')
    first = replace(op, instance_id='a', quantities=q, accesses=(a, op.accesses[1]), multiplicity=(1, 1))
    second = replace(first, instance_id='b')
    root = Region('root', 'sequence', tuple(Region('loop'+n, 'loop',
        (Region('body'+n, 'pipeline', pipeline='p'+n),), trip_count=3, coordinate_ref='loop:k') for n in 'ab'))
    table = replace(table, root=root, pipelines=tuple(Pipeline('p'+n, (n,), ()) for n in 'ab'), operations=(first, second))
    table = ProgramTable.from_payload(table.payload())
    table = normalize_program(table).table
    sight = load().sight
    index = build_binding_index(table)
    ops = emit_operations(table, sight, index)
    regions = emit_regions(table, sight, ops.operations, index)
    for n, child in zip('ab', regions.body.children):
        assert ops.operations[n].access.index_map.work_axes == (child.loop_id,)
    assert ops.operations['a'].access.tensor != ops.operations['b'].access.tensor
    from tilesight_for_tilelang.backend import arch
    from tilesight_for_tilelang.semantics.program_binding.analysis import analyze_table
    ts = load()
    result = analyze_table(table, ts, arch(ts, 'H200_SXM', 'set_to_microbench'))
    assert not result.requirements and result.result is not None
    assert result.result.launches['main'].traffic_total.payload_read_bytes == 6144.


def test_gqa_input_binding_reaches_device_launch_and_view_geometry():
    from examples.run import request
    from tilesight_for_tilelang.staged import profile_staged_request
    profile = profile_staged_request(request('gqa'), table_only=True)
    assert profile.failure is None
    assert profile.table.launch.grid == (('blockIdx.x', 64), ('blockIdx.y', 16), ('blockIdx.z', 1))
    assert not any('launch_extent_unresolved' in item for item in profile.table.requirements)
    global_views = [a for row in profile.projection_report['operands'] for a in row['accesses'] if a['storage'] == 'global']
    assert global_views and all(None not in a['shape'] for a in global_views)
    assert any(a['projection'] is not None and '64' in a['offsets'][1] for a in global_views)
