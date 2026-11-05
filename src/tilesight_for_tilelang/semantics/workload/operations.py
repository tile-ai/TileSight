"""Single-invocation source work. No control replay, aggregation or timing."""

from ...progress import fact
from ..contracts import (ExpressionQuery, LocalWorkFormula, LocalWorkQuantity,
                         OperationFact, OperationWorkResult, StructureQueryLog)
from ..expression_query import ExpressionResolver
from ..expressions import _safe_value
from ..issuers import context_reference
from ..operations import (TILE_FAMILIES, _SYNC_CALLS, _SFU,
                          _CUDA_CALLS, _LEAF_CALLS, ADDRESS_CALLS, _op_name)
from ..scoped_context import restore_expressions
from ..structure_pass import walk_structure
from ..structure_queries import structure_query_report
from ..call_descriptions import CALL_DESCRIPTIONS
from ..access_effects import clear_location


def _formula(operator, *values):
    if any(v is None for v in values):
        return None
    if all(type(v) is int for v in values):
        if operator == 'product':
            result = 1
            for v in values:
                result *= v
            return result
        if operator == 'fresh_combines':
            return max(values[0] - 1, 0)
    return LocalWorkFormula(operator, tuple(values))


def _dtype(dtype):
    from tilelang import tvm
    value = tvm.DataType(str(dtype))
    lanes, bits = int(value.lanes), int(value.bits)
    width = 1 if str(dtype) == 'bool' else bits // 8 if bits > 0 and bits % 8 == 0 else None
    return lanes, width, str(dtype).startswith(('float', 'bfloat'))


def _nonnegative_extent(value, context):
    if value is None:
        return False
    if type(value) is int:
        return value >= 0
    # Retained typed AST is not a license to cancel unchecked intermediates.
    return _safe_value(value, context) and bool(context.analyzer.can_prove(value >= 0))


def _boolean_selector(value, context):
    if type(value) is int:
        return value in (0, 1)
    if value is None or not _safe_value(value, context):
        return False
    return str(getattr(value, 'dtype', '')) == 'bool' or bool(
        context.analyzer.can_prove((value == 0) | (value == 1)))


def _region(description, query, context, issues, family):
    """Query only extents from the structure-owned operand. Never decode again."""
    if description is None or description.buffer is None:
        issues.append(family + '_region_unavailable')
        return None, (), False
    issues.extend(family + '_' + d for d in description.diagnostics)
    if 'vector_region_unavailable' in description.diagnostics:
        return None, (), False
    extents = tuple(value if path is None else query(path, issues)
                    for value, path in zip(description.extents, description.extent_paths))
    valid = not description.diagnostics and all(_nonnegative_extent(n, context) for n in extents)
    if not valid:
        issues.append(family + '_extent_unverified')
    return description.buffer, extents, valid


def extract_operation_work(structure):
    """One local fact per expression occurrence; numeric work is per invocation."""
    from tilelang import tvm
    t = tvm.tirx
    if structure.queries is None:
        raise ValueError('operation work requires the structure query inventory')
    index = structure.queries.index
    resolver = ExpressionResolver(index)
    uses = {(u.source, u.operand): u for u in index.uses}
    symbols = {s.variable: s.symbol_id for s in index.symbols}
    issuers = {b.occurrence: b for b in structure.issuers.bindings} if structure.issuers else {}
    operations, queries, roots = [], [], []
    sites = {}
    for site in structure.operation_sites:
        sites.setdefault(site.occurrence, []).append(site)

    def quantity(metric, value, basis='scalar_invocation', buffer=None, covered=(), unresolved=False):
        return LocalWorkQuantity(metric, 'bytes' if metric.endswith('_bytes') else
            'flops' if metric == 'flops' else 'elements' if metric.endswith('_elements') else 'operations', value,
            'unresolved' if unresolved or value is None else 'exact_numeric' if type(value) is int else 'exact_symbolic',
            basis, symbols.get(buffer.data) if buffer is not None else None,
            buffer.scope() if buffer is not None else None, covered)

    for node in walk_structure(structure.normalized_root):
        syntax = node.syntax
        if syntax is None or node.kind not in ('binding', 'store', 'evaluate'):
            continue
        if node.context.empty:
            for site in sites.get(node.occurrence, ()):
                operations.append(OperationFact(node.source, node.occurrence, site.expression_path,
                    context_reference(node.occurrence), None, 'inactive', 'inactive', site.name,
                    attributes=(('activation', 'inactive'),)))
            continue
        binding = issuers.get(node.occurrence)
        status = binding.status if binding is not None else 'unresolved_context'
        context = restore_expressions(node.context.expressions)
        protected = tuple(a.variable for a in node.context.axes)

        def emit(path, family, name, quantities=(), guards=(), diagnostics=(), attributes=()):
            operations.append(OperationFact(node.source, node.occurrence, path,
                context_reference(node.occurrence), binding.issuer_ref if binding else None,
                status, family, name, tuple(quantities), tuple(guards), tuple(dict.fromkeys(diagnostics)),
                tuple(attributes)))

        def query(path, diagnostics, operand='value'):
            use = uses[(node.source, operand)]
            request = ExpressionQuery(use.use_id, 'workload', node.occurrence, child_path=path,
                                      ws_scope=node.context.ws_scope)
            result = resolver.resolve(request, context, protected_coordinates=protected)
            queries.append(result)
            roots.append(use.use_id)
            if result.status not in ('constant', 'symbolic'):
                diagnostics.extend(result.reasons or ('workload_parameter_' + result.status,))
                return None
            value = result.value
            return int(value) if isinstance(value, t.IntImm) else str(value.value) if isinstance(value, t.StringImm) else value

        def region_arg(arg, issues, family):
            access = next((a for a in active_site.accesses if a.operand == f'arg:{arg}'), None)
            return _region(access, query, context, issues, family)

        def query_clear(issues):
            location = clear_location(active_site)
            if location is None:
                issues.append('clear_selector_schema_unavailable')
                return None
            return query(location.child_path, issues, location.operand)

        def reduction(call, path, guards):
            issues = []
            base = path[1:]  # The public query path is relative to statement value.
            if len(call.args) < 5:
                emit(path, 'reduction', 'reduce', diagnostics=('reduction_arguments_unavailable',), guards=guards)
                return

            src, shape, src_ok = region_arg(0, issues, 'reduction')
            dst, out_shape, dst_ok = region_arg(1, issues, 'reduction')
            kind = query(base + ('arg:2',), issues)
            axis = query(base + ('arg:3',), issues)
            clear = query_clear(issues)
            clear_known = type(clear) is int and clear in (0, 1)
            count, out_count = _formula('product', *shape), _formula('product', *out_shape)
            local = []
            basis, covered = 'collective_invocation', ('tile_region_elements',)
            for buf, n, metric, valid in ((src, count, 'read_bytes', src_ok), (dst, out_count, 'write_bytes', dst_ok)):
                if buf is not None:
                    lanes, width, _ = _dtype(buf.dtype)
                    local.append(quantity(metric, _formula('product', n, width, lanes), basis, buf, covered, not valid))
            if clear_known and clear == 0 and dst is not None:
                lanes, width, _ = _dtype(dst.dtype)
                local.append(quantity('read_bytes', _formula('product', out_count, width, lanes), basis, dst, covered, not dst_ok))
            elif not clear_known:
                issues.append('reduction_clear_unresolved')
                local.append(quantity('read_bytes', None, basis, dst, covered))
            valid_axis = type(axis) is int and 0 <= axis < len(shape)
            if not valid_axis:
                issues.append('reduction_axis_unavailable')
            output = _formula('product', *(n for i, n in enumerate(shape) if i != axis)) if valid_axis else None
            same_output = type(output) is int and type(out_count) is int and output == out_count
            if not same_output:
                issues.append('reduction_output_cardinality_unverified')
            supported = isinstance(kind, str) and kind in ('sum', 'max', 'min', 'abssum', 'absmax')
            if not supported:
                issues.append('reduction_kind_unavailable')
            combines = None
            if valid_axis and clear_known:
                length = shape[axis]
                combines = _formula('product', output, _formula('fresh_combines', length) if clear else length)
            scalar_dtype = all(buf is not None and _dtype(buf.dtype)[0] == 1 for buf in (src, dst))
            if not scalar_dtype:
                issues.append('reduction_vector_dtype_unavailable')
            valid = src_ok and dst_ok and valid_axis and same_output and supported and clear_known and scalar_dtype
            local.append(quantity('combine_count', combines, basis, covered=covered, unresolved=not valid))
            if isinstance(kind, str) and kind in ('abssum', 'absmax'):
                local.append(quantity('abs_count', count, basis, covered=covered, unresolved=not src_ok or not scalar_dtype))
            if isinstance(kind, str) and kind in ('sum', 'abssum') and src is not None and _dtype(src.dtype)[2]:
                local.append(quantity('flops', combines, basis, covered=covered, unresolved=not valid))
            emit(path, 'reduction', kind if isinstance(kind, str) else 'reduce', local, guards, issues,
                 attributes=(('axis', axis), ('clear', clear)))

        def tile_work(call, path, guards, family):
            issues, local = [], []
            base = path[1:]
            if family == 'gemm' and _op_name(call) not in ('tl.tileop.gemm', 'tl.tileop.wgmma_gemm'):
                emit(path, family, _op_name(call), guards=guards, diagnostics=('gemm_call_schema_unverified',))
                return
            if len(call.args) != (19 if family == 'gemm' else 2):
                emit(path, family, _op_name(call), guards=guards,
                     diagnostics=(family + '_arguments_unavailable',))
                return
            count = {'gemm': 3, 'copy': 2, 'fill': 1}[family]
            regions = [region_arg(i, issues, family) for i in range(count)]
            attrs = [('access_measure', 'declared_region_not_effective_or_physical'),
                     ('multiplicity', 'single_invocation')]
            covered = ('tile_region_elements',)

            def region_quantity(index, metric):
                buf, shape, valid = regions[index]
                value = _formula('product', *shape) if buf is not None else None
                if metric.endswith('_bytes') and buf is not None:
                    lanes, width, _ = _dtype(buf.dtype)
                    value = _formula('product', value, lanes, width)
                return quantity(metric, value, 'collective_invocation', buf, covered, not valid)

            if family == 'fill':
                local += [region_quantity(0, 'declared_write_elements'), region_quantity(0, 'declared_write_bytes')]
            elif family == 'copy':
                local += [region_quantity(0, 'declared_read_bytes'), region_quantity(1, 'declared_write_bytes')]
                # Geometry/mapping is not a prerequisite for declared byte counts.
                attrs.append(('effective_accesses', 'not_evaluated'))
            else:
                dims = tuple(query(base + (f'arg:{i}',), issues) for i in (5, 6, 7))
                dims_ok = all(_nonnegative_extent(n, context) for n in dims)
                if not dims_ok:
                    issues.append('gemm_dimensions_unverified')
                flags = tuple(query(base + (f'arg:{i}',), issues) for i in (3, 4)) + (query_clear(issues),)
                for name, value in zip(('transpose_a', 'transpose_b', 'clear'), flags):
                    attrs.append((name, value))
                    if not _boolean_selector(value, context):
                        issues.append('gemm_' + name + '_unresolved')
                attrs += list(zip(('m', 'n', 'k'), dims))
                buffers = [r[0] for r in regions]
                dtypes = [str(b.dtype) if b is not None else '' for b in buffers]
                attrs.append(('operand_dtypes', tuple(dtypes)))
                scalar_types = all(b is not None and _dtype(b.dtype)[0] == 1 for b in buffers)
                floating = scalar_types and all(s.startswith(('float', 'bfloat')) for s in dtypes)
                integer = scalar_types and all(s.startswith(('int', 'uint')) for s in dtypes)
                metric = 'flops' if floating else 'arithmetic_operation_count'
                if not floating and not integer:
                    issues.append('gemm_arithmetic_type_unclassified')
                local.append(quantity(metric, _formula('product', 2, *dims),
                    'collective_invocation', covered=('matrix_mnk',),
                    unresolved=not dims_ok or not (floating or integer)))
                local += [region_quantity(0, 'declared_read_bytes'), region_quantity(1, 'declared_read_bytes'),
                          region_quantity(2, 'declared_write_bytes')]
                c_read = region_quantity(2, 'declared_read_bytes')
                clear = flags[2]
                if _boolean_selector(clear, context):
                    value = (0 if clear else c_read.formula) if type(clear) is int else (
                        LocalWorkFormula('if_then_else', (clear, 0, c_read.formula)) if c_read.formula is not None else None)
                    unresolved = False if type(clear) is int and clear == 1 else c_read.availability == 'unresolved'
                else:
                    value, unresolved = None, True
                local.append(quantity('declared_read_bytes', value, c_read.basis, buffers[2], covered, unresolved))
                # Keep multi-CTA work group-sized; never divide it speculatively.
                annotations = getattr(call, 'annotations', None) or {}
                if 'use_2cta' in annotations:
                    mode = query(base + ('annotation/use_2cta',), issues)
                    attrs.append(('use_2cta', mode))
                    if type(mode) is not int or mode != 0:
                        issues.append('gemm_per_cta_apportionment_not_evaluated')
            emit(path, family, _op_name(call), local, guards, issues, attrs)

        def described_call(call, path, guards, desc):
            """Source-level logical counts, never guessed lowered instructions."""
            name, category, base = _op_name(call), desc.category, path[1:]
            issues, local = [], []
            attrs = [('multiplicity', 'single_invocation'), ('cost_binding', 'not_evaluated')]
            if desc.arities and len(call.args) not in desc.arities:
                emit(path, category, name, guards=guards, diagnostics=('call_schema_unavailable',))
                return
            if category in ('address', 'descriptor', 'control', 'synchronization'):
                # Metadata/event recognition does not establish execution semantics.
                attrs += [('arguments', tuple(str(a) for a in call.args)), ('execution_semantics', 'not_evaluated')]
            elif category == 'external':
                issues.append('external_implementation_unavailable')
                attrs.append(('callee', str(call.args[0]) if call.args else None))
            elif category in ('rng_init', 'rng_sample'):
                metric = 'rng_initialization_count' if category == 'rng_init' else 'random_sample_count'
                local.append(quantity(metric, 1, covered=('source_call',)))
                attrs += [('result_dtype', str(call.dtype)), ('arguments', tuple(str(a) for a in call.args)),
                          ('internal_arithmetic', 'not_expanded')]
            elif category in ('atomic_tile', 'atomic_scalar'):
                dest_index = 1 if category == 'atomic_tile' else 0
                dst, shape, valid = region_arg(dest_index, issues, 'atomic')
                basis = 'collective_invocation' if category == 'atomic_tile' else 'scalar_invocation'
                covered = ('tile_region_elements',) if category == 'atomic_tile' else ('scalar_atomic',)
                count = _formula('product', *shape) if category == 'atomic_tile' and dst is not None else 1
                width, lanes = None, None
                if dst is not None:
                    lanes, width, _ = _dtype(dst.dtype)
                # Scalar atomics update one typed element, not the pointer span.
                if category == 'atomic_scalar': count = lanes
                local.append(quantity('atomic_update_count', count, basis, dst, covered, not valid))
                for metric in ('declared_read_bytes', 'declared_write_bytes'):
                    local.append(quantity(metric, _formula('product', count, width, 1 if category == 'atomic_scalar' else lanes),
                        basis, dst, covered, not valid))
                if category == 'atomic_tile':
                    source = next((a for a in active_site.accesses if a.operand == 'arg:0'), None)
                    if source is not None and source.buffer is not None:
                        src, src_shape, src_valid = region_arg(0, issues, 'atomic')
                        src_lanes, src_width, _ = _dtype(src.dtype)
                        local.insert(0, quantity('declared_read_bytes', _formula('product', *src_shape, src_lanes, src_width),
                            basis, src, covered, not src_valid))
                attrs += [('access_measure', 'logical_read_modify_write_not_physical_traffic'),
                          ('returns_previous_value', name == 'tl.atomic_add_ret_elem_op'),
                          ('annotations', tuple((str(k), str(v)) for k, v in (getattr(call, 'annotations', None) or {}).items()))]
            elif category == 'scan':
                src, shape, src_ok = region_arg(0, issues, 'scan')
                dst, out_shape, dst_ok = region_arg(1, issues, 'scan')
                axis, reverse = (query(base + (f'arg:{i}',), issues) for i in (2, 3))
                attrs += [('axis', axis), ('reverse', reverse), ('algorithm', 'logical_inclusive_scan')]
                for buf, dims, valid, metric in ((src, shape, src_ok, 'declared_read_bytes'), (dst, out_shape, dst_ok, 'declared_write_bytes')):
                    if buf is not None:
                        lanes, width, _ = _dtype(buf.dtype)
                        local.append(quantity(metric, _formula('product', *dims, lanes, width), 'collective_invocation', buf,
                            ('tile_region_elements',), not valid))
                axis_ok = type(axis) is int and 0 <= axis < len(shape)
                combines = _formula('product', *(n for i, n in enumerate(shape) if i != axis),
                    _formula('fresh_combines', shape[axis])) if axis_ok else None
                same = len(shape) == len(out_shape) and all(
                    a is not None and b is not None and bool(tvm.ir.structural_equal(a, b)) for a, b in zip(shape, out_shape))
                valid = src_ok and dst_ok and axis_ok and same and src is not None and _dtype(src.dtype)[0] == 1
                if not valid: issues.append('scan_combination_count_unverified')
                local.append(quantity('combine_count', combines, 'collective_invocation', covered=('scan_axis',), unresolved=not valid))
                from .scan_cost import segmented_scan_adds
                length = shape[axis] if axis_ok else None
                if isinstance(length, t.IntImm):
                    length = int(length)
                additions = segmented_scan_adds(length, bool(reverse)) if type(reverse) in (int, bool) else None
                implementation = _formula('product', *(n for i, n in enumerate(shape) if i != axis),
                                          additions) if axis_ok and additions is not None else None
                local.append(quantity('implementation_add_count', implementation, 'collective_invocation',
                    covered=('scan_axis',), unresolved=not valid or implementation is None))
                attrs.append(('scan_cost_model', 'cuda_segmented_32_effective_adds'))
                if src is not None and _dtype(src.dtype)[2]:
                    local.append(quantity('flops', combines, 'collective_invocation', covered=('scan_axis',), unresolved=not valid))
            elif category == 'allreduce':
                # TVM MakeAllreduce requires a literal tuple size. Keep exactly
                # the same schema boundary as the structural operand decoder.
                size = int(call.args[0]) if call.args and isinstance(call.args[0], t.IntImm) else None
                if type(size) is not int or size <= 0 or len(call.args) < 2 + 2 * size:
                    emit(path, category, name, guards=guards, diagnostics=('allreduce_schema_unavailable',))
                    return
                axes = tuple(call.args[2 + 2 * size:])
                participants = 1
                for axis in axes:
                    if isinstance(axis, t.IntImm) and int(axis) == 0: continue
                    matches = [a for a in node.context.axes if a.variable.same_as(axis) and a.physical_tag and a.physical_tag.startswith('threadIdx.')]
                    if len(matches) != 1 or matches[0].numeric_extent is None:
                        participants = None
                        break
                    participants *= matches[0].numeric_extent
                # An intrinsic predicate supplies neutral values; an enclosing
                # thread-varying branch instead changes who reaches the call.
                for predicate in node.context.predicates:
                    if predicate.value is None:
                        participants = None
                        break
                    touched = []
                    t.stmt_functor.post_order_visit(predicate.value,
                        lambda e: touched.append(e) if isinstance(e, t.Var) else None)
                    if any(v.same_as(a) for v in touched for a in axes if isinstance(a, t.Var)):
                        participants = None
                        break
                reducer = active_site.reducer
                kinds = tuple(type(v).__name__ for v in getattr(reducer, 'result', ()))
                # Only primitive two-operand reducers have one combine per output.
                reducer_ok = len(kinds) == size and all(k in ('Add', 'Min', 'Max', 'Mul') for k in kinds)
                if reducer_ok:
                    reducer_ok = all((v.a.same_as(reducer.lhs[i]) and v.b.same_as(reducer.rhs[i])) or
                        (v.b.same_as(reducer.lhs[i]) and v.a.same_as(reducer.rhs[i])) for i, v in enumerate(reducer.result))
                if participants is None: issues.append('allreduce_participants_unresolved')
                if not reducer_ok: issues.append('allreduce_reducer_unavailable')
                combines = _formula('product', size, _formula('fresh_combines', participants))
                local.append(quantity('combine_count', combines, 'collective_group',
                    covered=('reduction_thread_axes', 'tuple_components'), unresolved=participants is None or not reducer_ok))
                for a in active_site.accesses:
                    issues.extend('allreduce_output_' + reason for reason in a.diagnostics)
                    lanes, width = (None, None) if a.buffer is None else _dtype(a.buffer.dtype)[:2]
                    local.append(quantity('declared_write_bytes', _formula('product', lanes, width),
                        'scalar_invocation', a.buffer, ('per_thread_result',),
                        a.buffer is None or bool(a.diagnostics)))
                attrs += [('tuple_size', size), ('participants_per_group', participants), ('reducer_kinds', kinds),
                          ('predicate', str(call.args[size + 1])), ('reduction_axes', tuple(str(a) for a in axes)),
                          ('combination_convention', 'full_group_with_identity_for_masked_values'), ('lowered_algorithm', 'not_evaluated')]
                # Publish a closed scalar reducer contract, not a tuple string
                # for the final binder to reinterpret.
                component_dtypes = tuple(str(v.dtype) for v in call.args[1:1+size])
                result_dtypes = tuple(str(v.dtype) for v in getattr(reducer, 'result', ()))
                homogeneous = (reducer_ok and len(set(kinds)) == 1 and
                               len(set(component_dtypes + result_dtypes)) == 1)
                if not homogeneous:
                    issues.append('allreduce_homogeneous_primitive_unavailable')
                reducer_name = {'Add': 'sum', 'Min': 'min', 'Max': 'max', 'Mul': 'product'}.get(kinds[0]) if homogeneous else None
                physical_axes = tuple(a for a in node.context.axes if a.physical_tag and
                                      a.physical_tag.startswith('threadIdx.'))
                group_axes = tuple(a for a in physical_axes if not any(
                    isinstance(v, t.Var) and v.same_as(a.variable) for v in axes))
                group_count = 1
                for a in group_axes:
                    if a.numeric_extent is None:
                        group_count = None
                        break
                    group_count *= a.numeric_extent
                membership = node.context.participants
                if membership is not None and membership.exact_membership:
                    bounds = dict(zip(membership.frame, membership.box.bounds))
                    group_count = 1
                    for a in physical_axes:
                        bound = bounds.get(a.physical_tag)
                        reduced = any(isinstance(v, t.Var) and v.same_as(a.variable) for v in axes)
                        if (bound is None or a.numeric_minimum is None or a.numeric_extent is None or
                                reduced and bound != (a.numeric_minimum, a.numeric_minimum + a.numeric_extent)):
                            group_count = None
                            break
                        if not reduced:
                            group_count *= bound[1] - bound[0]
                elif membership is None or not membership.all_threads:
                    group_count = None
                if group_count is None:
                    issues.append('allreduce_group_domain_unresolved')
                attrs += [('collective_group_count', group_count), ('reduction_extent', participants),
                          ('reducer', reducer_name), ('result_dtype', str(call.args[1].dtype))]
            emit(path, 'unknown' if category == 'external' else category, name, local, guards, issues, attrs)

        def scalar(expr, path, guards=()):
            if isinstance(expr, (t.IntImm, t.FloatImm, t.StringImm, t.Var)):
                return
            if isinstance(expr, t.BufferLoad):
                lanes, width, _ = _dtype(expr.dtype)
                emit(path, 'scalar', 'load', (quantity('read_bytes', _formula('product', lanes, width),
                     buffer=expr.buffer, covered=('vector_lanes',)),), guards)
                return  # Index arithmetic is not data work.
            if isinstance(expr, t.Call):
                name = _op_name(expr)
                if name in CALL_DESCRIPTIONS:
                    described_call(expr, path, guards, CALL_DESCRIPTIONS[name])
                    return
                family = TILE_FAMILIES.get(name, (None,))[0]
                if family == 'reduce':
                    reduction(expr, path, guards)
                    return
                if family in ('gemm', 'copy', 'fill'):
                    tile_work(expr, path, guards, family)
                    return
                if family:
                    emit(path, family, name, guards=guards, diagnostics=('operation_rule_pending',))
                    return
                if name in _SYNC_CALLS:
                    emit(path, 'control', name, guards=guards)
                    return
                if name in _LEAF_CALLS:
                    # Keep the identity already registered by structure/P1.
                    # Infinity constructors are values, not runtime arithmetic.
                    emit(path, 'value_reference', name, guards=guards)
                    return
                if name in ADDRESS_CALLS:
                    return
                if name == 'tirx.if_then_else' and len(expr.args) == 3:
                    emit(path, 'scalar', 'conditional', (quantity('operation_count', _dtype(expr.dtype)[0]),), guards)
                    return
                if name not in _SFU and name not in _CUDA_CALLS:
                    emit(path, 'unknown', name, guards=guards, diagnostics=('scalar_call_rule_unavailable',))
                    return
                op = _SFU.get(name, _CUDA_CALLS.get(name))
            else:
                op = {'Add': 'add', 'Sub': 'sub', 'Mul': 'mul', 'Div': 'div', 'FloorDiv': 'div',
                      'FloorMod': 'mod', 'Mod': 'mod', 'Min': 'min', 'Max': 'max',
                      'EQ': 'cmp', 'NE': 'cmp', 'LT': 'cmp', 'LE': 'cmp', 'GT': 'cmp', 'GE': 'cmp',
                      'And': 'logic', 'Or': 'logic', 'Not': 'logic', 'Cast': 'convert', 'Select': 'select'}.get(type(expr).__name__)
                if op is None:
                    emit(path, 'unknown', type(expr).__name__, guards=guards, diagnostics=('scalar_expression_rule_unavailable',))
                    return
            lanes, _, floating = _dtype(expr.dtype)
            amounts = [quantity('operation_count', lanes, covered=('vector_lanes',))]
            if floating and type(expr).__name__ in ('Add', 'Sub', 'Mul', 'Div'):
                amounts.append(quantity('flops', lanes, covered=('vector_lanes',)))
            emit(path, 'scalar', op, amounts, guards)

        for active_site in sites.get(node.occurrence, ()):
            if active_site.kind == 'store':
                buf = active_site.accesses[0].buffer
                lanes, width, _ = _dtype(active_site.expression.dtype)
                emit(active_site.expression_path, 'scalar', 'store', (quantity('write_bytes', _formula('product', lanes, width),
                     buffer=buf, covered=('vector_lanes',)),), active_site.guards)
            else:
                scalar(active_site.expression, active_site.expression_path, active_site.guards)
    return OperationWorkResult(tuple(operations), StructureQueryLog(index, tuple(dict.fromkeys(roots)), tuple(queries)),
                               structure.issues)


def operation_work_report(result):
    """Pure local-work projection; no inference or unconditional scope totals."""
    from collections import Counter
    diagnostics = Counter(code for o in result.operations for code in o.diagnostics)
    unresolved = sum(q.availability == 'unresolved' for o in result.operations for q in o.quantities)
    summary = dict(execution_status='completed', scope='per_invocation',
        count_basis='fact_entries_not_execution_multiplicity',
        coverage_status='limited' if diagnostics or unresolved else 'complete',
        operation_count=len(result.operations), quantity_count=sum(len(o.quantities) for o in result.operations),
        unresolved_quantity_count=unresolved, diagnostic_codes=dict(diagnostics),
        families=dict(Counter(o.family for o in result.operations)),
        context_statuses=dict(Counter(o.execution_status for o in result.operations)))
    def formula(value):
        if isinstance(value, LocalWorkFormula):
            return dict(operator=value.operator, operands=[formula(v) for v in value.operands])
        return value if value is None or type(value) in (int, float, bool, str) else str(value)
    return fact(dict(schema_version=1, stage='workload', scope='per_invocation', summary=summary,
        aggregation='not_run', dependencies='not_run', analysis='not_run',
        inherited_issues=[fact(i) for i in result.inherited_issues],
        queries=structure_query_report(result.queries),
        operations=[dict(source=o.source.node_id, occurrence=list(o.occurrence),
            expression_path=list(o.expression_path), context_ref=o.context_ref, issuer_ref=o.issuer_ref,
            execution_status=o.execution_status, family=o.family, name=o.name,
            attributes=dict(o.attributes),
            guards=[dict(kind=g.kind, operand=g.operand, path=list(g.path), polarity=g.polarity) for g in o.guards],
            diagnostics=list(o.diagnostics),
            quantities=[dict(metric=q.metric, unit=q.unit, formula=formula(q.formula),
                availability=q.availability, basis=q.basis, buffer_ref=q.buffer_ref,
                memory_scope=q.memory_scope, covered_dimensions=list(q.covered_dimensions)) for q in o.quantities])
            for o in result.operations]))
