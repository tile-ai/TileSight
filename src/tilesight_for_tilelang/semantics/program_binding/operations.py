"""Build public primitives exclusively from detached, numerically bound rows."""
from dataclasses import dataclass
from math import prod
import math


_CUDA_INTEGER_BITS = {'bool': 1, 'int8': 8, 'uint8': 8, 'int16': 16, 'int32': 32, 'int64': 64}


@dataclass(frozen=True)
class PrimitiveBindings:
    operations: dict
    requirements: tuple = ()
    assumptions: tuple = ()


def bind_operations(table, sight):
    from tilesight.modeling.ops.schema import (ElementwiseOpSpec, TensorOperandSpec, TensorResultSpec,
                                             ScalarWorkSpec, ReduceOpSpec, ReductionAxisSpec, GemmOpSpec)
    from tilesight.modeling.ir import Timing
    from .regions import operation_loop_axes
    loop_axes = operation_loop_axes(table)
    operations, requirements, assumptions = {}, [], []
    for ordinal, row in enumerate(table.operations):
        identity = 'op_' + str(ordinal)
        common = dict(actor=row.actor, metadata=(('source_instance', row.instance_id),))
        quantities = {}
        for q in row.quantities:
            quantities[q.metric] = quantities.get(q.metric, 0) + (q.value or 0)
        def pending(reason):
            requirements.append((row.instance_id, reason))
        def global_move(src, dst, access, amount, *, force_bytes=False):
            if type(amount) not in (int, float) or not math.isfinite(amount) or amount <= 0:
                pending('global_transfer_bytes_unresolved'); return
            method = sight.Load if src == 'global' else sight.Store
            references = loop_axes.get(row.instance_id, {})
            missing = tuple(k for k in (access.projection or ()) if k.startswith('loop:') and k not in references)
            projection = tuple(references.get(k, k) for k in (access.projection or ()))
            assumptions.extend((row.instance_id, a) for a in access.assumptions)
            usable = (not force_bytes and not missing and access.projection is not None and not access.issues and
                      all(type(n) is int and n > 0 for n in (*access.shape, *access.extents)) and
                      amount == prod(access.extents) * access.element_bytes)
            if not usable:
                operations[row.instance_id] = method(identity, src, dst, engine, bytes=amount, **common)
                reasons = (*access.issues, *(('cache_loop_reference_not_bound',) if missing else ()),
                           'weighted_copy_cache_reuse_not_modeled' if force_bytes else 'public_cache_projection_unavailable')
                assumptions.extend((row.instance_id, reason) for reason in reasons)
                assumptions.append((row.instance_id, 'bytes_only_assume_miss; cache_interference_not_modeled'))
                return
            tensor = access.cache_identity or access.buffer
            if any(k.startswith('loop:') for k in access.projection):
                tensor += ':' + ':'.join(projection)
                assumptions.append((row.instance_id, 'cross_loop_scope_cache_reuse_not_modeled'))
            tile = sight.TileAccess(tensor, sight.Projection(projection), access.extents, access.element_bytes,
                                    tensor_shape=access.shape, access_id=identity)
            operations[row.instance_id] = method(identity, src, dst, engine, access=tile, **common)
        if row.issues or any(q.value is None for q in row.quantities):
            pending('operation_fields_unresolved')
            continue
        disposition = row.disposition
        cost_attributes = dict(row.attributes)
        result_dtype = row.dtype
        if cost_attributes.get('cost_policy') == 'dependency_only_integer_bookkeeping':
            operations[row.instance_id] = sight.Sync(identity, timing=Timing(0.), **common)
            assumptions.append((row.instance_id, 'dependency_only_integer_bookkeeping'))
            continue
        if row.family == 'value_reference':
            if row.quantities or row.accesses:
                raise ValueError('value reference must have no work or memory effects')
            # Sync is the public zero-duration event primitive. No barrier or
            # ordering relation is inferred from this value identity.
            operations[row.instance_id] = sight.Sync(identity, timing=Timing(0.), **common)
            continue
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
        if row.family == 'gemm':
            try:
                m, n, k = (int(cost_attributes[x]) for x in ('m', 'n', 'k'))
                a, b, c = row.accesses[:3]
            except (KeyError, ValueError, TypeError):
                pending('gemm_geometry_missing'); continue
            if not math.isclose(quantities.get('flops', -1), 2*m*n*k):
                pending('gemm_scaled_work_needs_semantic_projection'); continue
            spec = GemmOpSpec(identity, m=m, n=n, k=k, a_storage_dtype=a.dtype,
                b_storage_dtype=b.dtype, result_storage_dtype=c.dtype,
                compute_dtype=a.dtype, accumulation_dtype=c.dtype)
            operations[row.instance_id] = sight.Compute(identity, spec, engine='tensor', **common)
            continue
        if row.family == 'fill':
            if len(row.accesses) != 1 or row.accesses[0].storage != 'register':
                pending('fill_storage_mapping_pending'); continue
            count, cls = quantities['declared_write_elements'], 'mov'
        elif row.family == 'copy' and len(row.accesses) == 2 and all(a.storage == 'register' for a in row.accesses):
            src, dst = row.accesses
            count = quantities['declared_read_bytes'] / src.element_bytes
            cls = 'mov' if src.dtype == dst.dtype else 'cast'
            result_dtype = dst.dtype
            cost_attributes.update(input_dtype=src.dtype, compute_dtype=dst.dtype)
        elif row.family == 'copy':
            if len(row.accesses) != 2:
                pending('copy_operand_schema_unavailable'); continue
            src, dst = row.accesses
            if src.dtype != dst.dtype:
                pending('copy_conversion_needs_explicit_endpoint_mapping'); continue
            engine = 'tma' if {src.storage, dst.storage} == {'global', 'smem'} else 'ldst'
            assumptions.append((row.instance_id, 'public_default_copy_engine:' + engine))
            global_access = src if src.storage == 'global' else dst if dst.storage == 'global' else None
            if global_access is not None:
                metric = 'declared_read_bytes' if src.storage == 'global' else 'declared_write_bytes'
                global_move(src.storage, dst.storage, global_access, quantities.get(metric), force_bytes=row.multiplicity != (1, 1))
                continue
            if src.storage != dst.storage:
                operations[row.instance_id] = sight.Load(identity, src.storage, dst.storage, engine,
                    bytes=quantities['declared_read_bytes'], **common)
                continue
            if src.storage != 'register':
                pending('same_storage_copy_mapping_pending'); continue
            count, cls = quantities['declared_read_bytes'] / src.element_bytes, 'mov'
        elif row.family == 'scalar' and row.name in ('load', 'store'):
            if len(row.accesses) != 1 or row.accesses[0].storage not in ('smem', 'global'):
                pending('scalar_memory_mapping_pending'); continue
            is_read = row.name == 'load'
            if row.accesses[0].storage == 'global':
                engine = 'ldst'
                global_move('global' if is_read else 'register', 'register' if is_read else 'global',
                            row.accesses[0], quantities.get('read_bytes' if is_read else 'write_bytes'))
                continue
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
        compute_dtype = cost_attributes.get('compute_dtype', row.dtype)
        if compute_dtype == 'bool':
            compute_dtype = 'int32'
            assumptions.append((row.instance_id, 'predicate_instruction_uses_int32_throughput'))
        issue_units = 1.
        integer_bits = _CUDA_INTEGER_BITS.get(compute_dtype) if engine == 'cuda' else None
        if integer_bits is not None and compute_dtype != 'int32':
            issue_units = float(math.ceil(integer_bits / 32.))
            assumptions.append((row.instance_id, 'cuda_integer_uses_int32_throughput:' + compute_dtype))
            if issue_units > 1.:
                assumptions.append((row.instance_id, 'cuda_integer_issue_units:' + str(int(issue_units))))
        work = ScalarWorkSpec(cls, count, engine, compute_dtype, semantic, issue_units,
                              attrs={'issue_unit': 'cuda_instruction' if engine == 'cuda' else 'sfu_op'})
        # Shape one describes one aggregate value-producing event. ScalarWorkSpec
        # already holds all lane/element work; no fake storage is allocated here.
        spec = ElementwiseOpSpec(identity, (TensorOperandSpec('input', (1,), cost_attributes.get('input_dtype', row.dtype)),),
            TensorResultSpec('output', (1,), result_dtype), (work,), compute_dtype=compute_dtype)
        operations[row.instance_id] = sight.Compute(identity, spec, **common)
    return PrimitiveBindings(operations, tuple(requirements), tuple(assumptions))
