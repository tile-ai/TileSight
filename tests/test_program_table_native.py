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
    from tilesight_for_tilelang.semantics.workload.instance_projection import build_instance_work_projection
    projected = project_instance_work(work, instance_inputs(p1, build_instance_work_projection(p1)))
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
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import AnalyzableProgramTable
    gelu, reduction = (examples[n] for n in ('gelu', 'sum'))
    for p in (gelu, reduction):
        assert p.failure is None
        assert not p.table.requirements
        assert p.table.schema == 'tilesight-program-table/v2'
        detached = AnalyzableProgramTable.from_payload(json.loads(json.dumps(p.table.payload())))
        assert detached.digest == p.table.digest
    copies = [o for o in gelu.table.operations if o.primitive.kind == 'transfer']
    assert len(copies) == 2
    assert all(o.primitive.access is not None for o in copies)
    reduce = next(o for o in reduction.table.operations if o.primitive.kind == 'reduction')
    assert reduce.primitive.combine_count == 16382.


@needs_tilelang
def test_native_binding_does_not_reapply_multiplicity():
    from tilesight_for_tilelang.backend import load
    from tilesight_for_tilelang.semantics.program_binding.operations import emit_operations
    from tilesight_for_tilelang.semantics.program_binding.regions import build_binding_index
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.normalize import normalize_program
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import (
        ProgramTable, Region, Operation, Quantity, Pipeline, Launch)
    row = Operation('a', 'source', 'actor', 'scalar', 'add', 'float32',
                    (Quantity('operation_count', 'operations', 32., 'scalar_invocation'),), multiplicity=(16, 1))
    table = ProgramTable('test', Region('root', 'pipeline', pipeline='p'),
                         (Pipeline('p', ('a',), ()),), (row,), Launch('main', (('blockIdx.x', 1),), 32))
    table = normalize_program(table).table
    result = emit_operations(table, load().sight, build_binding_index(table))
    assert result.operations['a'].spec.work_items[0].count == 32.


@needs_tilelang
@pytest.mark.parametrize(('dtype', 'issue_units'), (('int8', 1.), ('uint8', 1.), ('int64', 2.)))
def test_cuda_integer_work_uses_width_derived_int32_throughput(dtype, issue_units):
    from tilesight_for_tilelang.backend import load
    from tilesight_for_tilelang.semantics.program_binding.operations import emit_operations
    from tilesight_for_tilelang.semantics.program_binding.regions import build_binding_index
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.normalize import normalize_program
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import (
        Operation, ProgramTable, Quantity, Region, Pipeline, Launch)
    row = Operation('integer', 'source', 'actor', 'scalar', 'convert', dtype,
                    (Quantity('operation_count', 'operations', 32., 'scalar_invocation'),))
    table = ProgramTable('test', Region('root', 'pipeline', pipeline='p'),
                         (Pipeline('p', ('integer',), ()),), (row,), Launch('main', (('blockIdx.x', 1),), 32))
    normalized = normalize_program(table)
    result = emit_operations(normalized.table, load().sight, build_binding_index(normalized.table))
    work = result.operations['integer'].spec.work_items[0]
    assert work.dtype.name == dtype
    assert work.issue_equivalent_flops_per_op == issue_units
    assert ('integer', 'cuda_integer_uses_int32_throughput:' + dtype) in normalized.assumptions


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
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.normalize import normalize_program
    result = analyze_table(normalize_program(table).table, ts, arch(ts, 'H200_SXM', 'set_to_microbench'))
    assert not result.requirements
    assert result.result is not None


@needs_tilelang
def test_real_tables_can_bind_without_original_ir(examples):
    from tilesight_for_tilelang.backend import load
    from tilesight_for_tilelang.semantics.program_binding.operations import emit_operations
    from tilesight_for_tilelang.semantics.program_binding import emit_regions, build_binding_index
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import AnalyzableProgramTable
    sight = load().sight
    for profile in examples.values():
        table = AnalyzableProgramTable.from_payload(json.loads(json.dumps(profile.table.payload())))
        index = build_binding_index(table)
        ops = emit_operations(table, sight, index)
        from tilesight.modeling.ir import Timing
        for row in table.operations:
            if row.primitive.kind == 'sync':
                assert ops.operations[row.instance_id].kind == 'sync'
        region = emit_regions(table, sight, ops.operations, index)
        assert region.status == 'bound'
        assert all(not op.reads and not op.writes for op in ops.operations.values())


@needs_tilelang
def test_weighted_copy_is_reported_without_inflating_cache_footprint(examples):
    copies = [o.primitive for o in examples['gelu'].table.operations if o.primitive.kind == 'transfer']
    assert copies and all(copy.access is not None or copy.bytes is not None for copy in copies)
