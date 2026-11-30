"""Bind detached per-instance semantic work to backend-neutral primitives."""
from math import ceil, isclose, isfinite, prod
from fractions import Fraction

from ..program_table.contracts import (ProgramTable, PrimitiveOperation,
    ScalarComputeSpec, GemmComputeSpec, ReductionComputeSpec, TransferSpec,
    SyncSpec, CacheAccessSpec, LaunchCoordinate, LoopCoordinate, AnalysisPolicy)
from .contracts import (TileWorkBindingResult, TileWorkLedgerEntry,
                        TileWorkRequirement, validate_binding)


_CUDA_INTEGER_BITS = {'bool': 1, 'int8': 8, 'uint8': 8, 'int16': 16, 'uint16': 16,
                      'int32': 32, 'uint32': 32, 'int64': 64, 'uint64': 64}
_FP8_E4M3 = frozenset(('float8_e4m3fn', 'float8_e4m3', 'fp8_e4m3'))


def _operation_coordinates(table):
    """Map source coordinate tokens to stable enclosing loop region IDs."""
    pipelines = {p.pipeline_id: p for p in table.pipelines}
    result = {}

    def visit(node, coordinates):
        if node.kind == 'loop' and node.coordinate_ref:
            coordinates = {**coordinates, node.coordinate_ref: LoopCoordinate(node.region_id)}
        if node.kind in ('pipeline', 'serial'):
            for identity in pipelines[node.pipeline].operations:
                result[identity] = coordinates
        for child in node.children:
            visit(child, coordinates)

    visit(table.root, {})
    return result


def bind_tile_work(table):
    """Lower the final semantic inventory without changing its graph."""
    if not isinstance(table, ProgramTable):
        raise TypeError('tile-work binding requires ProgramDraftTable')
    from ..program_table.validation import validate_table
    validate_table(table)
    coordinates = _operation_coordinates(table)
    pending_reasons = {}
    assumptions, operations = [], []
    ledger = []
    assume_miss = False

    def pending(row, reason):
        pending_reasons.setdefault(row.instance_id, []).append(reason)

    for row in table.operations:
        quantities = {}
        for quantity in row.quantities:
            value = quantity.value
            if value is None and quantity.local_value is not None and quantity.instance_weight is not None:
                weight = Fraction(*quantity.instance_weight)
                if quantity.counting_kind == 'physical_threads':
                    participants = row.participant_count
                    if (participants is not None and participants.status in ('all_threads', 'exact_subset', 'assumed_equality')
                            and participants.count is not None):
                        value = float(quantity.local_value * participants.count * weight)
                        assumptions.append((row.instance_id,
                                            'tile_count_from_p3_participants:' + participants.status))
                        if participants.status == 'assumed_equality':
                            assumptions.extend((row.instance_id, reason) for reason in participants.reasons)
                elif quantity.counting_kind == 'logical_elements' and quantity.domain_count is not None:
                    value = float(quantity.local_value * quantity.domain_count * weight)
                    assumptions.append((row.instance_id, 'tile_count_from_workload_logical_domain'))
                elif quantity.counting_kind == 'collective':
                    value = float(quantity.local_value * weight)
                    assumptions.append((row.instance_id, 'tile_count_from_collective_invocation'))
                elif quantity.counting_kind == 'collective_group' and quantity.domain_count is not None:
                    value = float(quantity.local_value * quantity.domain_count * weight)
                    assumptions.append((row.instance_id, 'tile_count_from_collective_groups'))
            if value is not None:
                quantities[quantity.metric] = quantities.get(quantity.metric, 0) + value
        attrs = dict(row.attributes)
        if attrs.get('cost_approximation'):
            assumptions.append((row.instance_id, attrs['cost_approximation']))
        assumptions.extend((row.instance_id, a) for a in attrs.get('work_cost_assumptions', ()))
        spec = None

        def amount(metric, *, allow_zero=False):
            value = quantities.get(metric)
            return value if (type(value) in (int, float) and isfinite(value) and
                             (value >= 0 if allow_zero else value > 0)) else None

        def transfer(src, dst, access, byte_count, engine, *, force_bytes=False,
                     force_bytes_reason='weighted_copy_cache_reuse_not_modeled'):
            nonlocal assume_miss
            if byte_count is None:
                pending(row, 'global_transfer_bytes_unresolved')
                return None
            refs = coordinates.get(row.instance_id, {})
            launch_axes = {name for name, _ in table.launch.grid}
            missing = tuple(k for k in (access.projection or ()) if k not in refs and k not in launch_axes)
            projection = tuple(refs[k] if k in refs else LaunchCoordinate(k)
                               for k in (access.projection or ()))
            assumptions.extend((row.instance_id, value) for value in access.assumptions)
            usable = (not force_bytes and not missing and access.projection is not None and not access.issues and
                      all(type(n) is int and n > 0 for n in (*access.shape, *access.extents)) and
                      byte_count == prod(access.extents) * access.element_bytes)
            cache = None
            if usable:
                tensor = access.cache_identity or access.buffer
                loop_ids = tuple(p.region_id for p in projection if isinstance(p, LoopCoordinate))
                if loop_ids:
                    tensor += ':' + ':'.join(loop_ids)
                cache = CacheAccessSpec(tensor, projection,
                                        access.extents, access.element_bytes, access.shape)
                if any(isinstance(p, LoopCoordinate) for p in projection):
                    assumptions.append((row.instance_id, 'cross_loop_scope_cache_reuse_not_modeled'))
            else:
                assume_miss = True
                reasons = (tuple(access.issues) +
                    (('cache_loop_reference_not_bound',) if missing else ()) +
                    ((force_bytes_reason,) if force_bytes else ()) +
                    ('public_cache_projection_unavailable', 'bytes_only_assume_miss'))
                assumptions.extend((row.instance_id, reason) for reason in reasons)
            constructor = 'load' if src == 'global' or dst != 'global' else 'store'
            return TransferSpec(constructor, src, dst, engine,
                                None if cache is not None else byte_count, cache,
                                memory_completion_class=attrs.get('memory_completion_class'))

        if row.disposition == 'inactive':
            spec = SyncSpec()
            assumptions.append((row.instance_id, 'inactive_zero_work'))
        elif attrs.get('cost_policy') == 'dependency_only_integer_bookkeeping':
            spec = SyncSpec()
            assumptions.append((row.instance_id, 'dependency_only_integer_bookkeeping'))
        elif row.family == 'value_reference':
            if row.quantities or row.accesses:
                pending(row, 'value_reference_has_effects')
            else:
                spec = SyncSpec()
                assumptions.append((row.instance_id, 'value_reference'))
        elif row.family in ('rng_init', 'rng_sample'):
            spec = SyncSpec()
            assumptions.append((row.instance_id, 'rng_cost_ignored_non_dominant'))
        elif 'reuse_source' in attrs or 'fused_into' in attrs:
            if any(q.value not in (0, 0.) for q in row.quantities):
                pending(row, 'normalized_value_endpoint_has_work')
            else:
                spec = SyncSpec()
                assumptions.append((row.instance_id, 'statement_local_expression_cost_normalization'))
        else:
            disposition = row.disposition
            if (row.family == 'scalar' and row.name in ('load', 'store') and row.accesses and
                    all(a.storage == 'register' for a in row.accesses)):
                disposition = 'register_value_endpoint'
            elif row.family in ('control', 'synchronization'):
                disposition = 'control_endpoint'
            if disposition in ('register_value_endpoint', 'control_endpoint'):
                spec = SyncSpec()
                assumptions.append((row.instance_id, disposition))
            elif row.family == 'matrix_work':
                # Frozen instruction shape/precision and already allocated
                # S5 work. Packed pointer dtypes and thread counts play no role.
                metric = 'integer_ops' if 'integer_ops' in quantities else 'flops'
                count = amount(metric, allow_zero=True)
                try:
                    m, n, k = (int(attrs[x]) for x in ('m', 'n', 'k'))
                    a, b, accum, compute = (attrs[x] for x in ('a_dtype', 'b_dtype', 'accumulation_dtype', 'compute_dtype'))
                    if count is None or min(m, n, k) <= 0:
                        raise ValueError('matrix cost work unavailable')
                except (KeyError, ValueError, TypeError):
                    pending(row, 'matrix_cost_work_unresolved')
                else:
                    spec = GemmComputeSpec(m, n, k, 1, a, b, row.dtype,
                        compute, accum, assigned_flops=count)
                    assumptions.append((row.instance_id, 'warp_mma_frozen_work_register_traffic_included'))
            elif row.family == 'gemm':
                try:
                    m, n, k = (int(attrs[x]) for x in ('m', 'n', 'k'))
                    batch = int(attrs.get('batch', 1))
                    a, b, c = row.accesses[:3]
                except (KeyError, ValueError, TypeError, IndexError):
                    pending(row, 'gemm_geometry_missing')
                else:
                    from ....work_partitions import certified_flops
                    integer_gemm = a.dtype.startswith(('int', 'uint')) and b.dtype.startswith(('int', 'uint'))
                    metric = 'integer_ops' if integer_gemm and 'integer_ops' in quantities else 'flops'
                    assigned = certified_flops(row, quantities.get(metric), 2 * m * n * k)
                    matches = isclose(quantities.get(metric, -1), 2 * m * n * k)
                    if not matches and assigned is None:
                        pending(row, 'gemm_scaled_work_needs_semantic_projection')
                    elif batch != 1:
                        pending(row, 'batched_gemm_primitive_unavailable')
                    else:
                        spec = GemmComputeSpec(m, n, k, batch, a.dtype, b.dtype,
                            c.dtype, attrs.get('compute_dtype', a.dtype),
                            attrs.get('accumulation_dtype', c.dtype), attrs.get('engine', 'tensor'),
                            assigned_flops=None if matches else assigned)
                        if not matches:
                            assumptions.append((row.instance_id, 'partitioned_gemm_explicit_tensor_work'))
            elif row.family == 'fill':
                count = amount('declared_write_elements', allow_zero=True)
                if (len(row.accesses) == 1 and row.accesses[0].storage == 'smem' and
                        amount('declared_write_bytes', allow_zero=True) is not None):
                    spec = TransferSpec('load', 'register', 'smem', 'ldst',
                                        amount('declared_write_bytes', allow_zero=True))
                    assumptions.append((row.instance_id, 'shared_fill_constant_generation_cost_omitted'))
                elif len(row.accesses) != 1 or row.accesses[0].storage != 'register' or count is None:
                    pending(row, 'fill_storage_mapping_pending')
                else:
                    spec = ScalarComputeSpec('mov', 'cuda', row.dtype, row.dtype, row.dtype,
                                             count, 0., 1.)
            elif row.family == 'copy' and len(row.accesses) == 2 and all(a.storage == 'register' for a in row.accesses):
                src, dst = row.accesses
                read = amount('declared_read_bytes', allow_zero=True)
                if read is None or not src.element_bytes:
                    pending(row, 'copy_register_count_unresolved')
                else:
                    spec = ScalarComputeSpec('mov' if src.dtype == dst.dtype else 'cast', 'cuda',
                        src.dtype, dst.dtype, dst.dtype, read / src.element_bytes, 0., 1.)
            elif row.family == 'copy':
                if len(row.accesses) != 2:
                    pending(row, 'copy_operand_schema_unavailable')
                else:
                    src, dst = row.accesses
                    bitwise = attrs.get('transfer_mode') == 'bitwise'
                    if bitwise and amount('declared_read_bytes') != amount('declared_write_bytes'):
                        pending(row, 'bitwise_transfer_byte_count_mismatch')
                    elif src.dtype != dst.dtype and not bitwise:
                        pending(row, 'copy_conversion_needs_explicit_endpoint_mapping')
                    else:
                        engine = attrs.get('transfer_engine') or ('tma' if {src.storage, dst.storage} == {'global', 'smem'} else 'ldst')
                        assumptions.append((row.instance_id, ('source_transfer_engine:' if attrs.get('transfer_engine')
                                                             else 'public_default_copy_engine:') + engine))
                        global_access = src if src.storage == 'global' else dst if dst.storage == 'global' else None
                        if global_access is not None:
                            metric = 'declared_read_bytes' if src.storage == 'global' else 'declared_write_bytes'
                            spec = transfer(src.storage, dst.storage, global_access, amount(metric), engine,
                                            force_bytes=row.multiplicity != (1, 1) or bool(attrs.get('address_transform')),
                                            force_bytes_reason='transformed_address_cache_reuse_not_modeled'
                                            if attrs.get('address_transform') else 'weighted_copy_cache_reuse_not_modeled')
                            if attrs.get('address_transform'):
                                assumptions.append((row.instance_id, attrs['transfer_cost_policy']))
                        elif src.storage != dst.storage:
                            count = amount('declared_read_bytes')
                            if count is None:
                                pending(row, 'copy_transfer_bytes_unresolved')
                            else:
                                spec = TransferSpec('load', src.storage, dst.storage, engine, count)
                        else:
                            pending(row, 'same_storage_copy_mapping_pending')
            elif row.family == 'scalar' and row.name in ('load', 'store'):
                if len(row.accesses) != 1 or row.accesses[0].storage not in ('smem', 'global'):
                    pending(row, 'scalar_memory_mapping_pending')
                else:
                    access, is_read = row.accesses[0], row.name == 'load'
                    count = amount('read_bytes' if is_read else 'write_bytes')
                    if access.storage == 'global':
                        spec = transfer('global' if is_read else 'register',
                                        'register' if is_read else 'global', access, count, 'ldst')
                    elif count is None:
                        pending(row, 'scalar_memory_bytes_unresolved')
                    else:
                        spec = TransferSpec('load', 'smem' if is_read else 'register',
                                            'register' if is_read else 'smem', 'ldst', count,
                                            shared_read_service_bytes=amount('shared_read_service_bytes') if is_read else None)
            elif row.family == 'allreduce':
                try:
                    length = int(attrs['reduction_extent'])
                    groups = int(attrs['collective_group_count'])
                    components = int(attrs['tuple_size'])
                    reducer = attrs['reducer']
                    dtype = attrs['result_dtype']
                except (KeyError, ValueError, TypeError):
                    pending(row, 'allreduce_group_geometry_unresolved')
                else:
                    count = amount('combine_count', allow_zero=True)
                    if count is None or min(length, groups, components) <= 0:
                        pending(row, 'allreduce_group_count_unresolved')
                    elif reducer not in ('sum', 'min', 'max'):
                        pending(row, 'allreduce_reducer_mapping_unavailable')
                    else:
                        spec = ReductionComputeSpec(reducer, 1, (groups * components, length),
                            (groups * components,), dtype, dtype, dtype, dtype,
                            'add' if reducer == 'sum' else reducer, count, 'cuda',
                            1. if reducer == 'sum' and dtype.startswith(('float', 'bfloat')) else 0., 1., length)
                        assumptions.append((row.instance_id, 'allreduce_logical_combines_communication_omitted'))
            elif row.family == 'reduction':
                if len(row.accesses) != 2 or amount('combine_count', allow_zero=True) is None:
                    pending(row, 'reduction_geometry_missing')
                else:
                    src, dst = row.accesses
                    try:
                        axis = int(attrs['axis'])
                    except (ValueError, KeyError, TypeError):
                        pending(row, 'reduction_axis_missing')
                    else:
                        if (row.name not in ('sum', 'max', 'min') or
                                not all(type(n) is int and n > 0 for n in (*src.extents, *dst.extents))):
                            pending(row, 'reduction_rule_unavailable')
                        else:
                            spec = ReductionComputeSpec(row.name, axis, src.extents, dst.extents,
                                src.dtype, dst.dtype, attrs.get('compute_dtype', src.dtype),
                                attrs.get('accumulation_dtype', dst.dtype),
                                'add' if row.name == 'sum' else row.name, quantities['combine_count'],
                                'cuda', 1. if row.name == 'sum' else 0., 1., src.extents[axis])
            elif row.family == 'scalar':
                count = amount('operation_count', allow_zero=True)
                if count is None:
                    pending(row, 'scalar_operation_count_unresolved')
                else:
                    engine = 'sfu' if row.name in ('exp', 'exp2', 'log', 'log2', 'sqrt', 'rsqrt',
                                                   'sin', 'cos', 'tanh') else 'cuda'
                    compute_dtype = attrs.get('compute_dtype', row.dtype)
                    if compute_dtype == 'bool':
                        compute_dtype = 'int32'
                        assumptions.append((row.instance_id, 'predicate_instruction_uses_int32_throughput'))
                    issue_units = 1.
                    integer_bits = _CUDA_INTEGER_BITS.get(compute_dtype) if engine == 'cuda' else None
                    if integer_bits is not None and compute_dtype != 'int32':
                        issue_units = float(ceil(integer_bits / 32.))
                        assumptions.append((row.instance_id,
                                            'cuda_integer_uses_int32_throughput:' + compute_dtype))
                    semantic = quantities.get('flops', 0.) / count if count else 0.
                    spec = ScalarComputeSpec(row.name, engine, attrs.get('input_dtype', row.dtype),
                                             compute_dtype, row.dtype, count, semantic, issue_units,
                                             constant_divisor=attrs.get('constant_divisor'),
                                             nonnegative_dividend=attrs.get('nonnegative_dividend', False),
                                             instruction_form=attrs.get('instruction_form'))
                    # Explicit cost approximation for the two audited FP8 operations.
                    # Retain the event and its edges; source work remains in the draft.
                    if (engine == 'cuda' and compute_dtype in _FP8_E4M3 and
                            row.dtype in _FP8_E4M3 and (
                                (row.name == 'convert' and spec.input_dtype in ('float32', 'fp32')) or
                                (row.name == 'conditional' and spec.input_dtype in _FP8_E4M3))):
                        spec = SyncSpec()
                        assumptions.append((row.instance_id,
                            'fp8_cuda_' + row.name + '_compute_cost_omitted; dependencies_retained'))
            else:
                pending(row, 'primitive_rule_unavailable:' + row.family)

        if spec is not None:
            operations.append(PrimitiveOperation(row.instance_id, row.source_id, row.actor, spec))
            ledger.append(TileWorkLedgerEntry(row.instance_id, row.source_id,
                                              type(spec).__name__, 1.0))

    requirements = tuple(TileWorkRequirement(identity, reasons[0], tuple(reasons[1:]))
                         for identity, reasons in pending_reasons.items())
    assumptions = tuple(dict.fromkeys(assumptions))
    result = TileWorkBindingResult(tuple(operations), requirements, tuple(ledger), assumptions,
                                   AnalysisPolicy('assume_miss' if assume_miss else None),
                                   table.digest)
    validate_binding(result, table.operations)
    return result
