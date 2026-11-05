"""Materialize structure-owned operands independently of workload and P3."""
from dataclasses import dataclass
from math import prod
import hashlib
import json
from .model_facts import Access
from .value_binding import number, storage


@dataclass(frozen=True)
class InstanceOperands:
    instance_id: str
    source_id: str
    actor: str
    dtype: str
    accesses: tuple
    compute_dtype: str = ''
    input_dtype: str = ''


def project_operands(execution, inputs):
    sources = {o.operation_id: o for o in execution.operations}
    rows = []
    for instance in inputs:
        # Access semantics belong to the current P1 placement, while
        # ``source_id`` is the immutable workload identity used by the final
        # work/operand join.  Normalization may change the former repeatedly.
        current_id = instance.current_operation_id or instance.source_id
        source = sources[current_id]
        site = source.site
        from .scoped_context import restore_expressions
        context = restore_expressions(source.context.context.expressions)
        accesses = tuple(row for a in site.accesses if (row := access_row(
            a, source.context.context.axes, dict(instance.bindings), context=context)) is not None)
        dtype = str(getattr(site.expression, 'dtype', ''))
        if not dtype or dtype == 'handle':
            dtype = accesses[0].dtype if accesses else 'float32'
        # A comparison produces a predicate but consumes numeric operands.
        # Preserve the operand type for throughput, separately from result type.
        compute_dtype = dtype
        if dtype == 'bool':
            operand = getattr(site.expression, 'a', None)
            if operand is not None:
                compute_dtype = str(operand.dtype)
        value = getattr(site.expression, 'value', None) if type(site.expression).__name__ == 'Cast' else None
        input_dtype = str(value.dtype) if value is not None else compute_dtype
        rows.append(InstanceOperands(instance.instance_id, instance.source_id,
            source.issuer.issuer_ref if source.issuer else 'issuer:unresolved', dtype, accesses, compute_dtype, input_dtype))
    return tuple(rows)


def access_row(access, axes, bindings, *, context=None):
    from tilelang import tvm
    t = tvm.tirx
    analyzer = tvm.arith.Analyzer()
    buf = access.buffer
    if buf is None:
        return None
    coordinates = [a for a in axes if a.execution in ('coherent_parameter', 'temporal')]
    # A representative CTA specializes work, not the launch-wide cache identity.
    protected = {a.variable for a in coordinates if a.execution == 'coherent_parameter' or a.variable not in bindings}
    substitutions = dict(context.vmap) if context is not None else {}
    substitutions.update({v: t.const(n, v.dtype) for v, n in bindings.items() if v not in protected})
    for variable in protected:
        substitutions.pop(variable, None)
    def simplify(value):
        if value is None or type(value) is int:
            return value
        for _ in range(len(substitutions) + 1):
            updated = analyzer.simplify(t.stmt_functor.substitute(value, substitutions))
            if tvm.ir.structural_equal(updated, value):
                return updated
            value = updated
        return value
    def numeric(value):
        return number(simplify(value), {})
    shape = tuple(numeric(n) for n in buf.shape)
    extents = tuple(numeric(n) for n in access.extents)
    offsets = tuple(simplify(v) for v in access.offsets)
    actual_strides = tuple(numeric(s) for s in access.strides) if access.strides else tuple(
        prod(shape[i + 1:]) if all(type(n) is int for n in shape[i + 1:]) else None for i in range(len(shape)))
    base = numeric(access.element_offset) if access.element_offset is not None else 0
    scope = storage(buf.scope())
    issues = list(access.diagnostics)
    projection, cache_identity, assumptions = None, None, []
    dtype = tvm.DataType(str(buf.dtype))
    width = dtype.bits * dtype.lanes / 8
    if scope == 'global':
        used, valid, physical_coefficients = [], True, {}
        geometry = all(type(n) is int and n > 0 for n in (*shape, *extents, *actual_strides))
        geometry = geometry and len(offsets) == len(extents) == len(shape) == len(actual_strides)
        if not geometry or type(base) is not int or base < 0:
            valid = False
            issues.append('cache_geometry_not_materialized')
        if geometry:
            # Padded and transposed layouts are allowed; physically aliasing
            # strides are not mistaken for independent logical dimensions.
            span = 1
            for stride, size in sorted(zip(actual_strides, shape)):
                if size > 1:
                    if stride < span:
                        valid = False
                        issues.append('cache_layout_not_proven_injective')
                    span += (size - 1) * stride
        variables = {a.variable: a for a in coordinates if a.variable in protected}
        constant = base if type(base) is int else 0
        for dimension, (offset, extent) in enumerate(zip(offsets, extents)):
            if not geometry:
                break
            free = set()
            if not isinstance(offset, int):
                t.stmt_functor.post_order_visit(offset, lambda n: free.add(n) if isinstance(n, t.Var) else None)
            if free - variables.keys() or len(free) > 1:
                valid = False
                issues.append('cache_coordinate_not_axis_projection')
                continue
            lo = hi = number(offset, {}) if not free else None
            if free:
                variable = next(iter(free))
                axis = variables[variable]
                zero = t.const(0, variable.dtype)
                origin = analyzer.simplify(t.stmt_functor.substitute(offset, {variable: zero}))
                coeff = analyzer.simplify(t.stmt_functor.substitute(offset, {variable: t.const(1, variable.dtype)}) - origin)
                coefficient, origin = number(coeff, {}), number(origin, {})
                affine = (type(coefficient) is int and type(origin) is int and
                          number(analyzer.simplify(offset - variable * coefficient - origin), {}) == 0)
                if not affine or coefficient < extent:
                    valid = False
                    issues.append('cache_coordinate_not_disjoint_affine')
                    continue
                axis_count, axis_minimum = numeric(axis.extent.value), numeric(axis.minimum.value)
                if type(axis_count) is not int or type(axis_minimum) is not int or axis_count <= 0:
                    valid = False
                    issues.append('cache_coordinate_domain_unresolved')
                    continue
                lo, hi = origin + coefficient * axis_minimum, origin + coefficient * (axis_minimum + axis_count - 1)
                ref = axis.physical_tag if axis.execution == 'coherent_parameter' else 'loop:' + axis.source.node_id
                if not ref:
                    valid = False
                    issues.append('cache_coordinate_identity_missing')
                    continue
                used.append(ref)
                physical_coefficients[ref] = physical_coefficients.get(ref, 0) + coefficient * actual_strides[dimension]
                constant += origin * actual_strides[dimension]
            elif type(lo) is int:
                constant += lo * actual_strides[dimension]
            if type(lo) is not int or type(hi) is not int or lo < 0 or hi + extent > shape[dimension]:
                valid = False
                issues.append('cache_coordinate_bounds_unproven')
        if valid:
            projection = tuple(sorted(set(used)))
            signature = (access.storage_ref or str(buf.name), constant * width,
                         sorted((k, v * width) for k, v in physical_coefficients.items()),
                         sorted((s * width, e) for s, e in zip(actual_strides, extents) if e > 1), width)
            cache_identity = 'view:' + hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:24]
            assumptions.extend(('cross_view_cache_reuse_not_modeled', 'cache_line_alignment_and_stride_gaps_not_modeled'))
        else:
            issues.append('cache_projection_not_materialized')
    return Access(access.storage_ref or str(buf.name), scope, access.mode, str(buf.dtype), shape,
                  tuple(str(v) for v in offsets), extents,
                  tuple(str(v) for v in actual_strides), projection,
                  width, tuple(dict.fromkeys(issues)), str(base), access.view_ref, cache_identity, tuple(assumptions))

