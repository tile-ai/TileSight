"""Close a reportable semantic program draft into a backend-neutral V2 table."""
from dataclasses import dataclass, replace
from math import ceil, isclose, isfinite, prod
import json

from .contracts import (ProgramTable, AnalyzableProgramTable, PrimitiveOperation,
    ScalarComputeSpec, GemmComputeSpec, ReductionComputeSpec, TransferSpec,
    SyncSpec, CacheAccessSpec, LaunchCoordinate, LoopCoordinate, AnalysisPolicy)


_CUDA_INTEGER_BITS = {'bool': 1, 'int8': 8, 'uint8': 8, 'int16': 16, 'int32': 32, 'int64': 64}


@dataclass(frozen=True)
class NormalizationResult:
    draft: ProgramTable
    table: AnalyzableProgramTable | None
    requirements: tuple = ()
    assumptions: tuple = ()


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


def _decompose_converting_copies(table):
    from .conversions import converting_stores
    rows = {o.instance_id: o for o in table.operations}
    converted, pipelines, records = [], [], []
    for pipeline in table.pipelines:
        members = tuple(rows[i] for i in pipeline.operations)
        operations, edges, audit = converting_stores(members, pipeline.dependencies)
        converted.extend(operations)
        records.extend((pipeline.pipeline_id,) + tuple(r) for r in audit)
        pipelines.append(replace(pipeline, operations=tuple(o.instance_id for o in operations),
                                 dependencies=edges))
    ledger = table.ledger
    if records:
        ledger += (('copy_decomposition', json.dumps(records)),)
    return replace(table, operations=tuple(converted), pipelines=tuple(pipelines), ledger=ledger)


def prepare_draft(table):
    """Apply implementation decomposition, then adapt completion targets once."""
    from .events import normalize_table_events
    return normalize_table_events(_decompose_converting_copies(table))


def normalize_program(table):
    """Return a closed V2 table or the same reportable V1 draft with reasons."""
    if not isinstance(table, ProgramTable):
        raise TypeError('program normalization requires ProgramDraftTable')
    from .validation import validate_table
    validate_table(table)
    draft = prepare_draft(table)
    validate_table(draft)
    coordinates = _operation_coordinates(draft)
    requirements = list(draft.requirements)
    assumptions, operations = [], []
    assume_miss = False

    def inspect_region(region):
        if region.kind == 'deferred':
            requirements.append((region.region_id, 'program_region_deferred'))
        if region.kind == 'loop' and (type(region.trip_count) is not int or region.trip_count <= 0):
            requirements.append((region.region_id, 'program_loop_trip_count_unresolved'))
        for child in region.children:
            inspect_region(child)

    inspect_region(draft.root)
    if not draft.operations:
        requirements.append((draft.root.region_id, 'program_body_empty'))

    def pending(row, reason):
        requirements.append((row.instance_id, reason))

    for row in draft.operations:
        quantities = {}
        for quantity in row.quantities:
            if quantity.value is not None:
                quantities[quantity.metric] = quantities.get(quantity.metric, 0) + quantity.value
        attrs = dict(row.attributes)
        spec = None

        def amount(metric, *, allow_zero=False):
            value = quantities.get(metric)
            return value if (type(value) in (int, float) and isfinite(value) and
                             (value >= 0 if allow_zero else value > 0)) else None

        def transfer(src, dst, access, byte_count, engine, *, force_bytes=False):
            nonlocal assume_miss
            if byte_count is None:
                pending(row, 'global_transfer_bytes_unresolved')
                return None
            refs = coordinates.get(row.instance_id, {})
            missing = tuple(k for k in (access.projection or ()) if k.startswith('loop:') and k not in refs)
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
                    (('weighted_copy_cache_reuse_not_modeled',) if force_bytes else ()) +
                    ('public_cache_projection_unavailable', 'bytes_only_assume_miss'))
                assumptions.extend((row.instance_id, reason) for reason in reasons)
            constructor = 'load' if src == 'global' or dst != 'global' else 'store'
            return TransferSpec(constructor, src, dst, engine,
                                None if cache is not None else byte_count, cache)

        if attrs.get('cost_policy') == 'dependency_only_integer_bookkeeping':
            spec = SyncSpec()
            assumptions.append((row.instance_id, 'dependency_only_integer_bookkeeping'))
        elif row.family == 'value_reference':
            if row.quantities or row.accesses:
                pending(row, 'value_reference_has_effects')
            else:
                spec = SyncSpec()
                assumptions.append((row.instance_id, 'value_reference'))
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
            elif row.family == 'gemm':
                try:
                    m, n, k = (int(attrs[x]) for x in ('m', 'n', 'k'))
                    batch = int(attrs.get('batch', 1))
                    a, b, c = row.accesses[:3]
                except (KeyError, ValueError, TypeError, IndexError):
                    pending(row, 'gemm_geometry_missing')
                else:
                    if not isclose(quantities.get('flops', -1), 2 * m * n * k):
                        pending(row, 'gemm_scaled_work_needs_semantic_projection')
                    elif batch != 1:
                        pending(row, 'batched_gemm_primitive_unavailable')
                    else:
                        spec = GemmComputeSpec(m, n, k, batch, a.dtype, b.dtype,
                            c.dtype, attrs.get('compute_dtype', a.dtype),
                            attrs.get('accumulation_dtype', c.dtype), attrs.get('engine', 'tensor'))
            elif row.family == 'fill':
                count = amount('declared_write_elements', allow_zero=True)
                if len(row.accesses) != 1 or row.accesses[0].storage != 'register' or count is None:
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
                    if src.dtype != dst.dtype:
                        pending(row, 'copy_conversion_needs_explicit_endpoint_mapping')
                    else:
                        engine = 'tma' if {src.storage, dst.storage} == {'global', 'smem'} else 'ldst'
                        assumptions.append((row.instance_id, 'public_default_copy_engine:' + engine))
                        global_access = src if src.storage == 'global' else dst if dst.storage == 'global' else None
                        if global_access is not None:
                            metric = 'declared_read_bytes' if src.storage == 'global' else 'declared_write_bytes'
                            spec = transfer(src.storage, dst.storage, global_access, amount(metric), engine,
                                            force_bytes=row.multiplicity != (1, 1))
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
                                            'register' if is_read else 'smem', 'ldst', count)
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
                                             compute_dtype, row.dtype, count, semantic, issue_units)
            else:
                pending(row, 'primitive_rule_unavailable:' + row.family)

        if spec is not None:
            operations.append(PrimitiveOperation(row.instance_id, row.source_id, row.actor, spec))

    if draft.launch is None:
        requirements.append(('launch', 'launch_missing'))
    elif (type(draft.launch.threads) is not int or draft.launch.threads <= 0 or
          any(type(extent) is not int or extent <= 0 for _, extent in draft.launch.grid)):
        requirements.append(('launch', 'launch_fields_unresolved'))

    requirements = tuple(dict.fromkeys(requirements))
    assumptions = tuple(dict.fromkeys(assumptions))
    if requirements:
        return NormalizationResult(replace(draft, requirements=requirements, assumptions=assumptions), None,
                                   requirements, assumptions)
    closed = AnalyzableProgramTable(draft.input_identity, draft.root, draft.pipelines,
        tuple(operations), draft.launch, AnalysisPolicy('assume_miss' if assume_miss else None),
        assumptions, draft.ledger)
    from .validation import validate_analyzable_table
    validate_analyzable_table(closed)
    return NormalizationResult(draft, closed, (), assumptions)
