"""Build public primitives exclusively from detached, numerically bound rows."""
from dataclasses import dataclass
from math import prod


@dataclass(frozen=True)
class PrimitiveBindings:
    operations: dict
    requirements: tuple = ()
    assumptions: tuple = ()


def bind_operations(table, sight):
    from tilesight.modeling.ops.schema import (ElementwiseOpSpec, TensorOperandSpec, TensorResultSpec,
                                             ScalarWorkSpec, ReduceOpSpec, ReductionAxisSpec)
    from tilesight.modeling.ir import Timing
    operations, requirements, assumptions = {}, [], []
    for ordinal, row in enumerate(table.operations):
        identity = 'op_' + str(ordinal)
        common = dict(actor=row.actor, metadata=(('source_instance', row.instance_id),))
        quantities = {}
        for q in row.quantities:
            quantities[q.metric] = quantities.get(q.metric, 0) + (q.value or 0)
        def pending(reason):
            requirements.append((row.instance_id, reason))
        if row.issues or any(q.value is None for q in row.quantities):
            pending('operation_fields_unresolved')
            continue
        disposition = row.disposition
        cost_attributes = dict(row.attributes)
        if 'reuse_source' in cost_attributes or 'fused_into' in cost_attributes:
            if any(q.value != 0 for q in row.quantities):
                raise ValueError('normalized value endpoint must have zero own work')
            operations[row.instance_id] = sight.Sync(identity, timing=Timing(0.), **common)
            assumptions.append((row.instance_id, 'statement_local_expression_cost_normalization'))
            continue
        if row.family == 'scalar' and row.name in ('load', 'store') and row.accesses and all(a.storage == 'register' for a in row.accesses):
            disposition = 'register_value_endpoint'
        elif row.family in ('control', 'synchronization'):
            disposition = 'control_endpoint'
        if disposition in ('register_value_endpoint', 'control_endpoint'):
            operations[row.instance_id] = sight.Sync(identity, timing=Timing(0.), **common)
            assumptions.append((row.instance_id, disposition))
            continue
        if row.family == 'copy':
            if len(row.accesses) != 2:
                pending('copy_operand_schema_unavailable'); continue
            src, dst = row.accesses
            if src.dtype != dst.dtype:
                pending('copy_conversion_needs_explicit_endpoint_mapping'); continue
            if row.multiplicity != (1, 1):
                pending('weighted_copy_cost_and_footprint_mapping_pending'); continue
            engine = 'tma' if {src.storage, dst.storage} == {'global', 'smem'} else 'ldst'
            assumptions.append((row.instance_id, 'public_default_copy_engine:' + engine))
            global_access = src if src.storage == 'global' else dst if dst.storage == 'global' else None
            if global_access is not None:
                a = global_access
                if a.projection is None or a.issues or not all(type(n) is int and n > 0 for n in (*a.shape, *a.extents)):
                    pending('cache_access_not_materialized'); continue
                access = sight.TileAccess(a.buffer, sight.Projection(a.projection), a.extents, a.element_bytes,
                                          tensor_shape=a.shape, access_id=identity)
                method = sight.Load if src.storage == 'global' else sight.Store
                operations[row.instance_id] = method(identity, src.storage, dst.storage, engine, access=access, **common)
                continue
            if src.storage != dst.storage:
                operations[row.instance_id] = sight.Load(identity, src.storage, dst.storage, engine,
                    bytes=quantities['declared_read_bytes'], **common)
                continue
            if src.storage != 'register':
                pending('same_storage_copy_mapping_pending'); continue
            count, cls = quantities['declared_read_bytes'] / src.element_bytes, 'mov'
        elif row.family == 'scalar' and row.name in ('load', 'store'):
            if len(row.accesses) != 1 or row.accesses[0].storage != 'smem':
                pending('scalar_memory_mapping_pending'); continue
            is_read = row.name == 'load'
            operations[row.instance_id] = sight.Load(identity, 'smem' if is_read else 'register',
                'register' if is_read else 'smem', 'ldst',
                bytes=quantities['read_bytes' if is_read else 'write_bytes'], **common)
            continue
        elif row.family == 'scalar' and 'operation_count' in quantities:
            count, cls = quantities['operation_count'], row.name
        elif row.family == 'reduction':
            if len(row.accesses) != 2 or 'combine_count' not in quantities:
                pending('reduction_geometry_missing'); continue
            src, dst = row.accesses
            try:
                axis = int(dict(row.attributes)['axis'])
            except (ValueError, KeyError):
                pending('reduction_axis_missing'); continue
            if row.name not in ('sum', 'max', 'min') or not all(type(n) is int and n > 0 for n in (*src.extents, *dst.extents)):
                pending('reduction_rule_unavailable'); continue
            cls = 'add' if row.name == 'sum' else row.name
            work = ScalarWorkSpec(cls, quantities['combine_count'], 'cuda', src.dtype,
                                  1. if row.name == 'sum' else 0., 1., attrs={'issue_unit': 'cuda_instruction'})
            spec = ReduceOpSpec(identity, (TensorOperandSpec('input', src.extents, src.dtype),),
                TensorResultSpec('output', dst.extents, dst.dtype),
                (ReductionAxisSpec(axis, src.extents[axis], src.extents[axis], ('input',)),),
                reducer=row.name, work=(work,), compute_dtype=src.dtype, accumulation_dtype=dst.dtype)
            operations[row.instance_id] = sight.Compute(identity, spec, **common)
            continue
        else:
            pending('primitive_rule_unavailable:' + row.family); continue
        engine = 'sfu' if cls in ('exp', 'exp2', 'log', 'log2', 'sqrt', 'rsqrt', 'sin', 'cos', 'tanh') else 'cuda'
        semantic = quantities.get('flops', 0.) / count if count else 0.
        work = ScalarWorkSpec(cls, count, engine, row.dtype, semantic, 1.,
                              attrs={'issue_unit': 'cuda_instruction' if engine == 'cuda' else 'sfu_op'})
        # Shape one describes one aggregate value-producing event. ScalarWorkSpec
        # already holds all lane/element work; no fake storage is allocated here.
        spec = ElementwiseOpSpec(identity, (TensorOperandSpec('input', (1,), row.dtype),),
            TensorResultSpec('output', (1,), row.dtype), (work,), compute_dtype=row.dtype)
        operations[row.instance_id] = sight.Compute(identity, spec, **common)
    return PrimitiveBindings(operations, tuple(requirements), tuple(assumptions))
