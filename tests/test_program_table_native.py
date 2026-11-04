"""Native semantic quantity checks, not golden latency matching."""
import json
from dataclasses import replace
import pytest
from conftest import needs_tilelang


@needs_tilelang
def test_launch_constant_expression_and_unbound_coordinate_are_distinct():
    from types import SimpleNamespace as NS
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.launch_projection import project_launch
    t = tvm.tirx
    device = NS(grid=(t.FloorDiv(t.IntImm('int32', 1024), t.IntImm('int32', 32)),
                      t.Var('unknown_grid', 'int32'), 1), thread_count=128, dynamic_shared_bytes=None)
    launch, issues = project_launch(device)
    assert launch.grid == (('blockIdx.x', 32), ('blockIdx.y', None), ('blockIdx.z', 1))
    assert issues == (('blockIdx.y', 'launch_extent_unresolved'),)
    assert launch.shared_bytes is None


@needs_tilelang
def test_workload_ids_join_real_p1_instances_without_rekeying():
    from examples.run import request
    from tilesight_for_tilelang.entry import resolve
    from tilesight_for_tilelang.capture import capture
    from tilesight_for_tilelang.semantics.context import input_context
    from tilesight_for_tilelang.semantics.structure import extract_structure
    from tilesight_for_tilelang.semantics.structure_pass import normalize_structure
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    from tilesight_for_tilelang.semantics.workload import extract_operation_work
    from tilesight_for_tilelang.semantics.workload.binding import bind_source_work
    from tilesight_for_tilelang.semantics.workload.projection import project_instance_work
    from tilesight_for_tilelang.semantics.scheduling_plan import normalize_execution_structure
    from tilesight_for_tilelang.semantics.scheduling_plan.instance_inputs import instance_inputs
    req = request('gelu')
    resolved = resolve(req)
    captured = capture(resolved.prim_func, target_arch=req.target_arch, pass_configs=dict(resolved.pass_configs))
    context, _, _ = input_context(captured.planned, dict(req.bindings), require_complete=False)
    selected = select_branches(normalize_structure(extract_structure(captured.planned.body), context))
    work = bind_source_work(selected, extract_operation_work(selected))
    p1 = normalize_execution_structure(selected)
    projected = project_instance_work(work, instance_inputs(p1))
    assert {i.source_id for i in projected} == {o.source_id for o in work.operations}
    assert len(projected) == len(p1.instances) == 177
    assert all(not i.issues for i in projected)
    assert {q.value for i in projected for q in i.quantities if q.metric == 'operation_count'} == {0., 2048.}
    assert all('reuse_source' in dict(i.attributes) or 'fused_into' in dict(i.attributes)
               for i in projected if any(q.metric == 'operation_count' and q.value == 0 for q in i.quantities))


@pytest.fixture(scope='module')
def examples():
    from examples.run import request
    from tilesight_for_tilelang.staged import profile_staged_request
    return {name: profile_staged_request(request(name), table_only=True) for name in ('gelu', 'sum')}


@needs_tilelang
def test_staged_primfunc_entry_matches_source_request():
    from examples.run import request
    from tilesight_for_tilelang.entry import resolve
    from tilesight_for_tilelang.staged import profile_staged_primfunc, profile_staged_request
    requested = request('sum')
    resolved = resolve(requested)
    source = profile_staged_request(requested, table_only=True)
    direct = profile_staged_primfunc(
        resolved.prim_func, target_arch=requested.target_arch,
        pass_configs=dict(resolved.pass_configs), bindings=requested.bindings,
        name='sum-direct', table_only=True)
    assert source.failure is None and direct.failure is None
    assert replace(direct.table, input_identity=source.table.input_identity).digest == source.table.digest
    direct_output, source_output = dict(direct.pipeline_output_report), dict(source.pipeline_output_report)
    direct_output.pop('input_identity')
    source_output.pop('input_identity')
    assert direct_output == source_output


@needs_tilelang
def test_real_example_work_is_single_invocation_and_detached(examples):
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import ProgramTable
    gelu, reduction = (examples[n] for n in ('gelu', 'sum'))
    for p in (gelu, reduction):
        assert p.failure is None
        assert not p.table.requirements
        assert not any(o.issues for o in p.table.operations)
        detached = ProgramTable.from_payload(json.loads(json.dumps(p.table.payload())))
        assert detached.digest == p.table.digest
    scalar = [q.value for o in gelu.table.operations for q in o.quantities if q.metric == 'operation_count']
    assert scalar and set(scalar) == {0., 2048.}
    from collections import Counter
    arithmetic = Counter()
    for row in gelu.table.operations:
        for q in row.quantities:
            if q.metric == 'operation_count':
                arithmetic[row.name] += q.value
    assert +arithmetic == {'add': 2048., 'mul': 10240., 'fma': 22528.,
                           'min': 4096., 'max': 4096., 'convert': 4096.}
    edges = {(e.source, e.source_event, e.target, e.target_event, e.distance)
             for p in gelu.table.pipelines for e in p.dependencies}
    for row in gelu.table.operations:
        source = dict(row.attributes).get('reuse_instance')
        if source:
            assert (source, 'done', row.instance_id, 'start', 0) in edges
    copies = [o for o in gelu.table.operations if o.family == 'copy']
    assert len(copies) == 2
    assert all(next(q.value for q in o.quantities if q.metric == 'declared_read_bytes') == 4096. for o in copies)
    assert all(a.projection == ('blockIdx.x',) for o in copies for a in o.accesses if a.storage == 'global')
    convert = [o for o in reduction.table.operations if o.name == 'convert']
    assert any(q.metric == 'operation_count' and q.value == 8192. for o in convert for q in o.quantities)
    reduce = next(o for o in reduction.table.operations if o.family == 'reduction')
    assert next(q.value for q in reduce.quantities if q.metric == 'combine_count') == 16382.


@needs_tilelang
def test_native_binding_does_not_reapply_multiplicity():
    from tilesight_for_tilelang.backend import load
    from tilesight_for_tilelang.semantics.program_binding.operations import bind_operations
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import (
        ProgramTable, Region, Operation, Quantity)
    row = Operation('a', 'source', 'actor', 'scalar', 'add', 'float32',
                    (Quantity('operation_count', 'operations', 32., 'scalar_invocation'),), multiplicity=(16, 1))
    table = ProgramTable('test', Region('root', 'sequence'), (), (row,))
    result = bind_operations(table, load().sight)
    assert result.requirements == ()
    assert result.operations['a'].spec.work_items[0].count == 32.


@needs_tilelang
@pytest.mark.parametrize(('dtype', 'issue_units'), (('int8', 1.), ('uint8', 1.), ('int64', 2.)))
def test_cuda_integer_work_uses_width_derived_int32_throughput(dtype, issue_units):
    from tilesight_for_tilelang.backend import load
    from tilesight_for_tilelang.semantics.program_binding.operations import bind_operations
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import (
        Operation, ProgramTable, Quantity, Region)
    row = Operation('integer', 'source', 'actor', 'scalar', 'convert', dtype,
                    (Quantity('operation_count', 'operations', 32., 'scalar_invocation'),))
    table = ProgramTable('test', Region('root', 'sequence'), (), (row,))
    result = bind_operations(table, load().sight)
    work = result.operations['integer'].spec.work_items[0]
    assert work.dtype.name == dtype
    assert work.issue_equivalent_flops_per_op == issue_units
    assert ('integer', 'cuda_integer_uses_int32_throughput:' + dtype) in result.assumptions


@needs_tilelang
@pytest.mark.parametrize('dtype', ('uint8', 'int64'))
def test_cuda_integer_throughput_reaches_analyze(dtype):
    from tilesight_for_tilelang.backend import arch, load
    from tilesight_for_tilelang.semantics.program_binding.analysis import analyze_table
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import (
        Launch, Operation, Pipeline, ProgramTable, Quantity, Region)
    row = Operation('integer', 'source', 'actor', 'scalar', 'bitwise', dtype,
                    (Quantity('operation_count', 'operations', 32., 'scalar_invocation'),))
    root = Region('root', 'loop', (Region('body', 'pipeline', pipeline='body'),), trip_count=1)
    table = ProgramTable('test', root,
                         (Pipeline('body', ('integer',), ()),), (row,),
                         Launch('main', (('blockIdx.x', 1),), 32))
    ts = load()
    result = analyze_table(table, ts, arch(ts, 'H200_SXM', 'set_to_microbench'))
    assert not result.requirements
    assert result.result is not None


@needs_tilelang
def test_real_tables_can_bind_without_original_ir(examples):
    from tilesight_for_tilelang.backend import load
    from tilesight_for_tilelang.semantics.program_binding.operations import bind_operations
    from tilesight_for_tilelang.semantics.program_binding import bind_regions
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import ProgramTable
    sight = load().sight
    for profile in examples.values():
        table = ProgramTable.from_payload(json.loads(json.dumps(profile.table.payload())))
        ops = bind_operations(table, sight)
        assert not ops.requirements
        from tilesight.modeling.ir import Timing
        for row in table.operations:
            if {'reuse_source', 'fused_into'} & dict(row.attributes).keys():
                assert ops.operations[row.instance_id].kind == 'sync'
                assert ops.operations[row.instance_id].timing == Timing(0.)
        region = bind_regions(table, sight, ops.operations)
        assert region.status == 'bound'
        assert all(not op.reads and not op.writes for op in ops.operations.values())


@needs_tilelang
def test_weighted_copy_is_reported_without_inflating_cache_footprint(examples):
    from tilesight_for_tilelang.backend import load
    from tilesight_for_tilelang.semantics.program_binding.operations import bind_operations
    table = examples['gelu'].table
    copy = next(o for o in table.operations if o.family == 'copy')
    modified = replace(copy, multiplicity=(16, 1), quantities=tuple(replace(q, value=q.value * 16) for q in copy.quantities))
    result = bind_operations(replace(table, operations=(modified,)), load().sight)
    assert not result.requirements
    assert result.operations[copy.instance_id].bytes == 4096. * 16
    assert result.operations[copy.instance_id].access is None
    assert modified.accesses == copy.accesses
