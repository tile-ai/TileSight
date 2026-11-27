"""Mechanical emission of closed primitive specifications."""
from dataclasses import dataclass
from .dtypes import bind_primitive_dtypes

from ..scheduling_plan.composition.program_table.contracts import (
    ScalarComputeSpec, GemmComputeSpec, ReductionComputeSpec, TransferSpec,
    SyncSpec, LaunchCoordinate, LoopCoordinate)


@dataclass(frozen=True)
class PrimitiveBindings:
    operations: dict
    assumptions: tuple = ()


def emit_operations(table, sight, index, *, arch=None):
    from tilesight.modeling.ops.schema import (ElementwiseOpSpec, TensorOperandSpec,
        TensorResultSpec, ScalarWorkSpec, ReduceOpSpec, ReductionAxisSpec, GemmOpSpec)
    from tilesight.modeling.ir import Timing
    operations = {}
    assumptions = []
    for ordinal, row in enumerate(table.operations):
        identity = 'op_' + str(ordinal)
        common = dict(actor=row.actor, metadata=(('source_instance', row.instance_id),))
        primitive = bind_primitive_dtypes(row.primitive)
        if primitive != row.primitive:
            common['metadata'] += (('source_dtype_fields', tuple(
                (name, getattr(row.primitive, name)) for name in
                ('input_dtype', 'compute_dtype', 'result_dtype') if hasattr(row.primitive, name))),
                ('dtype_binding_policy', 'backend_cost_dtype_translation_count_preserved'))
        if isinstance(primitive, SyncSpec):
            operations[row.instance_id] = sight.Sync(identity, timing=Timing(primitive.timing_seconds), **common)
        elif isinstance(primitive, ScalarComputeSpec):
            from .integer_cost import issue_cost
            units, policy = issue_cost(primitive, arch)
            if policy:
                assumptions.append((row.instance_id, policy))
                common['metadata'] += (('integer_cost_policy', policy),
                                       ('constant_divisor', primitive.constant_divisor))
            work = ScalarWorkSpec(primitive.op_class, primitive.count, primitive.engine,
                primitive.compute_dtype, primitive.semantic_flops_per_op, units,
                attrs={'issue_unit': 'cuda_instruction' if primitive.engine == 'cuda' else 'sfu_op'})
            spec = ElementwiseOpSpec(identity,
                (TensorOperandSpec('input', (1,), primitive.input_dtype),),
                TensorResultSpec('output', (1,), primitive.result_dtype), (work,),
                compute_dtype=primitive.compute_dtype)
            operations[row.instance_id] = sight.Compute(identity, spec, **common)
        elif isinstance(primitive, GemmComputeSpec):
            if primitive.assigned_flops is None:
                spec = GemmOpSpec(identity, m=primitive.m, n=primitive.n, k=primitive.k,
                    a_storage_dtype=primitive.a_dtype, b_storage_dtype=primitive.b_dtype,
                    result_storage_dtype=primitive.result_dtype, compute_dtype=primitive.compute_dtype,
                    accumulation_dtype=primitive.accumulation_dtype)
            else:
                work = ScalarWorkSpec('mma', primitive.assigned_flops / 2, primitive.engine,
                    primitive.compute_dtype, 2., 2.,
                    attrs={'accumulation_dtype': primitive.accumulation_dtype})
                spec = ElementwiseOpSpec(identity,
                    (TensorOperandSpec('work', (1,), primitive.a_dtype),),
                    TensorResultSpec('result', (1,), primitive.result_dtype), (work,),
                    compute_dtype=primitive.compute_dtype, accumulation_dtype=primitive.accumulation_dtype,
                    attrs={'source_family': 'gemm', 'source_mnk': (primitive.m, primitive.n, primitive.k),
                           'source_operand_dtypes': (primitive.a_dtype, primitive.b_dtype)})
            operations[row.instance_id] = sight.Compute(identity, spec, engine=primitive.engine, **common)
        elif isinstance(primitive, ReductionComputeSpec):
            work = ScalarWorkSpec(primitive.combine_class, primitive.combine_count,
                primitive.engine, primitive.compute_dtype, primitive.semantic_flops_per_op,
                primitive.issue_units,
                attrs={'issue_unit': 'cuda_instruction' if primitive.engine == 'cuda' else 'sfu_op'})
            spec = ReduceOpSpec(identity,
                (TensorOperandSpec('input', primitive.input_shape, primitive.input_dtype),),
                TensorResultSpec('output', primitive.output_shape, primitive.output_dtype),
                (ReductionAxisSpec(primitive.axis, primitive.input_shape[primitive.axis],
                                   primitive.tile_step, ('input',)),),
                reducer=primitive.reducer, work=(work,), compute_dtype=primitive.compute_dtype,
                accumulation_dtype=primitive.accumulation_dtype)
            operations[row.instance_id] = sight.Compute(identity, spec, **common)
        elif isinstance(primitive, TransferSpec):
            if (primitive.shared_read_service_bytes is not None and
                    type(arch).__name__ in ('H200_SXM', 'H200_NVL')):
                common['metadata'] += (('shared_read_service_bytes', primitive.shared_read_service_bytes),)
            from .memory_cost import completion_extra
            extra, policy = completion_extra(primitive, arch)
            if policy:
                common['latency_extra_s'] = extra
                common['metadata'] += (('memory_completion_policy', policy),)
                assumptions.append((row.instance_id, policy))
            constructor = sight.Load if primitive.constructor == 'load' else sight.Store
            if primitive.access is None:
                operations[row.instance_id] = constructor(identity, primitive.src_storage,
                    primitive.dst_storage, primitive.engine, bytes=primitive.bytes, **common)
            else:
                projection = tuple(coordinate.axis if isinstance(coordinate, LaunchCoordinate)
                    else index.region_ids[coordinate.region_id] if isinstance(coordinate, LoopCoordinate)
                    else (_ for _ in ()).throw(TypeError('unknown cache coordinate'))
                    for coordinate in primitive.access.projection)
                access = sight.TileAccess(primitive.access.tensor, sight.Projection(projection),
                    primitive.access.extents, primitive.access.element_bytes,
                    tensor_shape=primitive.access.tensor_shape, access_id=identity)
                operations[row.instance_id] = constructor(identity, primitive.src_storage,
                    primitive.dst_storage, primitive.engine, access=access, **common)
        else:
            raise TypeError('unknown primitive specification: ' + type(primitive).__name__)
    return PrimitiveBindings(operations, tuple(assumptions))
