"""Pure tile-identity proof shared by frontend adapters; no value queries.

Coordinates are backend identities supplied by the caller. An accepted map
must identify disjoint tiles when a retained axis changes. Missing proof keeps
the transfer byte-only; it does not invalidate dependency or workload facts.
"""
from dataclasses import dataclass
import hashlib
import json


@dataclass(frozen=True)
class CacheAxis:
    reference: str
    variable: object
    minimum: int | None
    count: int | None


def project_cache_geometry(storage_ref, shape, extents, actual_strides, offsets,
                           base, width, axes, *, diagnostics=()):
    from tilelang import tvm
    t = tvm.tirx
    analyzer = tvm.arith.Analyzer()
    def numeric(value):
        if type(value) is int:
            return value
        return int(value) if isinstance(value, t.IntImm) else None
    issues, assumptions = list(diagnostics), []
    projection, cache_identity = None, None
    used, valid, physical_coefficients = [], True, {}
    geometry = bool(shape) and all(type(n) is int and n > 0 for n in (*shape, *extents, *actual_strides))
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
    variables = {a.variable: a for a in axes}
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
        lo = hi = numeric(offset) if not free else None
        if free:
            variable = next(iter(free))
            axis = variables[variable]
            zero = t.const(0, variable.dtype)
            origin = analyzer.simplify(t.stmt_functor.substitute(offset, {variable: zero}))
            coeff = analyzer.simplify(t.stmt_functor.substitute(offset, {variable: t.const(1, variable.dtype)}) - origin)
            coefficient, origin = numeric(coeff), numeric(origin)
            affine = (type(coefficient) is int and type(origin) is int and
                      numeric(analyzer.simplify(offset - variable * coefficient - origin)) == 0)
            if not affine or coefficient < extent:
                valid = False
                issues.append('cache_coordinate_not_disjoint_affine')
                continue
            axis_count, axis_minimum = axis.count, axis.minimum
            if type(axis_count) is not int or type(axis_minimum) is not int or axis_count <= 0:
                valid = False
                issues.append('cache_coordinate_domain_unresolved')
                continue
            lo, hi = origin + coefficient * axis_minimum, origin + coefficient * (axis_minimum + axis_count - 1)
            ref = axis.reference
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
        signature = (storage_ref, constant * width,
                     sorted((k, v * width) for k, v in physical_coefficients.items()),
                     sorted((s * width, e) for s, e in zip(actual_strides, extents) if e > 1), width)
        cache_identity = 'view:' + hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:24]
        assumptions.extend(('cross_view_cache_reuse_not_modeled', 'cache_line_alignment_and_stride_gaps_not_modeled'))
    else:
        issues.append('cache_projection_not_materialized')
    return projection, cache_identity, tuple(dict.fromkeys(issues)), tuple(assumptions)
