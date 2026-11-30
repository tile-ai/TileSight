"""Internal handoff consistency checks; no source-semantic admission rules."""
from collections import Counter
import math


def validate_table(table, *, require_work=True):
    def unique(values, name):
        if len(values) != len(set(values)):
            raise ValueError('duplicate ' + name)
    unique([p.pipeline_id for p in table.pipelines], 'pipeline ID')
    unique([o.instance_id for o in table.operations], 'operation instance ID')
    pipelines = {p.pipeline_id: p for p in table.pipelines}
    region_ids, referenced = [], []
    def visit(region):
        region_ids.append(region.region_id)
        if region.kind in ('pipeline','serial'):
            if region.children:
                raise ValueError('operation region must be a leaf; nested structure cannot enter a pipeline')
            if region.pipeline not in pipelines:
                raise ValueError('unknown pipeline reference')
            referenced.append(region.pipeline)
            if pipelines[region.pipeline].serial != (region.kind=='serial'):
                raise ValueError('serial region/table mode mismatch')
        elif region.kind == 'loop':
            if len(region.children) != 1:
                raise ValueError('loop must have one body')
        elif region.kind not in ('sequence', 'deferred'):
            raise ValueError('unknown table region kind')
        for child in region.children:
            visit(child)
    visit(table.root)
    unique(region_ids, 'region ID')
    if Counter(referenced) != Counter({i: 1 for i in pipelines}):
        raise ValueError('pipeline ownership is not one-to-one')
    members = [i for p in table.pipelines for i in p.operations]
    unique(members, 'pipeline operation ownership')
    if require_work and set(members) != {o.instance_id for o in table.operations}:
        raise ValueError('operation table differs from pipeline members')
    for p in table.pipelines:
        ordinal={identity:i for i,identity in enumerate(p.operations)}
        for edge in p.dependencies:
            if edge.source not in ordinal or edge.target not in ordinal:
                raise ValueError('dependency endpoint outside pipeline')
            if edge.source_event not in ('start', 'done') or edge.target_event not in ('start', 'done'):
                raise ValueError('invalid event kind')
            if type(edge.distance) is not int:
                raise ValueError('invalid dependency distance')
            if p.serial and (edge.distance or ordinal[edge.source]>=ordinal[edge.target]):
                raise ValueError('serial operation order violates recorded dependency')


def validate_analyzable_table(table):
    """Validate the complete V2 contract consumed by the mechanical emitter."""
    from .contracts import (AnalyzableProgramTable, TransferSpec, LoopCoordinate,
                            LaunchCoordinate,
                            ScalarComputeSpec, GemmComputeSpec, ReductionComputeSpec,
                            SyncSpec)
    if not isinstance(table, AnalyzableProgramTable):
        raise TypeError('closed validation requires AnalyzableProgramTable')
    if table.requirements:
        raise ValueError('analyzable table cannot contain requirements')
    if table.launch is None:
        raise ValueError('analyzable table requires launch')
    if type(table.launch.threads) is not int or table.launch.threads <= 0:
        raise ValueError('invalid launch thread count')
    if any(type(extent) is not int or extent <= 0 for _, extent in table.launch.grid):
        raise ValueError('invalid launch grid')

    operation_ids = [o.instance_id for o in table.operations]
    if len(operation_ids) != len(set(operation_ids)):
        raise ValueError('duplicate operation instance ID')
    pipelines = {p.pipeline_id: p for p in table.pipelines}
    if len(pipelines) != len(table.pipelines):
        raise ValueError('duplicate pipeline ID')
    region_ids, referenced, ancestors = [], [], {}

    def visit(region, loops):
        region_ids.append(region.region_id)
        if region.kind == 'loop':
            if len(region.children) != 1 or type(region.trip_count) is not int or region.trip_count <= 0:
                raise ValueError('closed loop requires one body and positive numeric trip count')
            loops = loops + (region.region_id,)
        elif region.kind in ('pipeline', 'serial'):
            if region.children:
                raise ValueError('operation region must be a leaf; nested structure cannot enter a pipeline')
            if region.pipeline not in pipelines:
                raise ValueError('unknown pipeline reference')
            referenced.append(region.pipeline)
            pipeline = pipelines[region.pipeline]
            if pipeline.serial != (region.kind == 'serial'):
                raise ValueError('serial region/table mode mismatch')
            for identity in pipeline.operations:
                ancestors[identity] = loops
        elif region.kind == 'deferred':
            raise ValueError('closed table cannot contain deferred regions')
        elif region.kind != 'sequence':
            raise ValueError('unknown table region kind')
        for child in region.children:
            visit(child, loops)

    visit(table.root, ())
    if len(region_ids) != len(set(region_ids)):
        raise ValueError('duplicate region ID')
    if Counter(referenced) != Counter({identity: 1 for identity in pipelines}):
        raise ValueError('pipeline ownership is not one-to-one')
    members = [identity for p in table.pipelines for identity in p.operations]
    if len(members) != len(set(members)):
        raise ValueError('pipeline operation ownership is not unique')
    if set(members) != set(operation_ids):
        raise ValueError('primitive table differs from pipeline members')
    if not operation_ids:
        raise ValueError('closed table requires an executable operation')
    for pipeline in table.pipelines:
        ordinal = {identity: i for i, identity in enumerate(pipeline.operations)}
        keys = [(e.source, e.source_event, e.target, e.target_event, e.distance)
                for e in pipeline.dependencies]
        if len(keys) != len(set(keys)):
            raise ValueError('duplicate dependency')
        for edge in pipeline.dependencies:
            if edge.source not in ordinal or edge.target not in ordinal:
                raise ValueError('dependency endpoint outside pipeline')
            if edge.source_event not in ('start', 'done') or edge.target_event not in ('start', 'done'):
                raise ValueError('invalid event kind')
            if type(edge.distance) is not int:
                raise ValueError('invalid dependency distance')
            if pipeline.serial and (edge.distance or ordinal[edge.source] >= ordinal[edge.target]):
                raise ValueError('serial operation order violates recorded dependency')

    supported = (ScalarComputeSpec, GemmComputeSpec, ReductionComputeSpec, TransferSpec, SyncSpec)
    launch_axes = {axis for axis, _ in table.launch.grid}
    if table.policy.missing_traffic_policy not in (None, 'assume_miss'):
        raise ValueError('unknown missing traffic policy')
    for operation in table.operations:
        if not operation.instance_id or not operation.actor:
            raise ValueError('primitive operation identity and actor are required')
        primitive = operation.primitive
        if not isinstance(primitive, supported):
            raise ValueError('unknown primitive specification')
        if isinstance(primitive, ScalarComputeSpec):
            if (primitive.constant_divisor is not None and type(primitive.constant_divisor) is not int or
                    type(primitive.nonnegative_dividend) is not bool or
                    primitive.instruction_form not in (None, 'unsigned_max_16x2')):
                raise ValueError('invalid scalar operand cost facts')
            if (primitive.engine not in ('cuda', 'sfu') or
                    not all(isinstance(dtype, str) and dtype for dtype in
                            (primitive.input_dtype, primitive.compute_dtype, primitive.result_dtype)) or
                    not math.isfinite(primitive.count) or primitive.count < 0 or
                    not math.isfinite(primitive.semantic_flops_per_op) or
                    not math.isfinite(primitive.issue_units) or primitive.issue_units <= 0):
                raise ValueError('invalid scalar primitive work')
        elif isinstance(primitive, GemmComputeSpec):
            if (not all(isinstance(dtype, str) and dtype for dtype in
                        (primitive.a_dtype, primitive.b_dtype, primitive.result_dtype,
                         primitive.compute_dtype, primitive.accumulation_dtype)) or
                    any(type(value) is not int or value <= 0
                        for value in (primitive.m, primitive.n, primitive.k, primitive.batch))):
                raise ValueError('invalid GEMM primitive geometry')
            if primitive.batch != 1 or primitive.engine != 'tensor':
                raise ValueError('unsupported GEMM primitive policy')
            if primitive.assigned_flops is not None and (
                    not math.isfinite(primitive.assigned_flops) or primitive.assigned_flops < 0):
                raise ValueError('invalid GEMM assigned work')
        elif isinstance(primitive, ReductionComputeSpec):
            if (primitive.engine not in ('cuda', 'sfu') or
                    not primitive.input_shape or not primitive.output_shape or
                    not all(type(value) is int and value > 0
                            for value in (*primitive.input_shape, *primitive.output_shape)) or
                    primitive.axis not in range(len(primitive.input_shape)) or
                    type(primitive.tile_step) is not int or primitive.tile_step <= 0 or
                    not math.isfinite(primitive.combine_count) or primitive.combine_count < 0):
                raise ValueError('invalid reduction primitive geometry')
        elif isinstance(primitive, SyncSpec):
            if not math.isfinite(primitive.timing_seconds) or primitive.timing_seconds < 0:
                raise ValueError('invalid sync timing')
        if isinstance(primitive, TransferSpec):
            if primitive.memory_completion_class is not None and (
                    primitive.memory_completion_class != 'cp_async' or
                    primitive.src_storage != 'global' or primitive.engine != 'ldst'):
                raise ValueError('invalid transfer completion class')
            if primitive.shared_read_service_bytes is not None and (
                    primitive.src_storage != 'smem' or primitive.dst_storage != 'register' or
                    primitive.engine != 'ldst' or primitive.bytes is None or
                    not math.isfinite(primitive.shared_read_service_bytes) or
                    primitive.shared_read_service_bytes < primitive.bytes):
                raise ValueError('invalid shared read service demand')
            storages = {'global', 'smem', 'register'}
            if (primitive.constructor not in ('load', 'store') or
                    primitive.engine not in ('tma', 'ldst') or
                    primitive.src_storage not in storages or primitive.dst_storage not in storages or
                    primitive.src_storage == primitive.dst_storage or
                    (primitive.constructor == 'store' and primitive.dst_storage != 'global') or
                    (primitive.constructor == 'load' and primitive.dst_storage == 'global')):
                raise ValueError('invalid transfer constructor or direction')
            if (primitive.bytes is None) == (primitive.access is None):
                raise ValueError('transfer must select exactly one of bytes or cache access')
            if primitive.bytes is not None and (not math.isfinite(primitive.bytes) or primitive.bytes <= 0):
                raise ValueError('invalid transfer bytes')
            if primitive.access is not None:
                if (not primitive.access.tensor or
                        not math.isfinite(primitive.access.element_bytes) or primitive.access.element_bytes <= 0 or
                        len(primitive.access.extents) != len(primitive.access.tensor_shape) or
                        not all(type(value) is int and value > 0
                                for value in (*primitive.access.extents, *primitive.access.tensor_shape))):
                    raise ValueError('invalid cache access geometry')
                for coordinate in primitive.access.projection:
                    if isinstance(coordinate, LoopCoordinate) and coordinate.region_id not in ancestors[operation.instance_id]:
                        raise ValueError('cache loop coordinate is not an enclosing loop')
                    if isinstance(coordinate, LaunchCoordinate) and coordinate.axis not in launch_axes:
                        raise ValueError('cache launch coordinate is not a launch axis')
                    if not isinstance(coordinate, (LoopCoordinate, LaunchCoordinate)):
                        raise ValueError('unknown cache coordinate')
