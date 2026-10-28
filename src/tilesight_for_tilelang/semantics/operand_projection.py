"""Materialize structure-owned operands independently of workload and P3."""
from dataclasses import dataclass
from math import prod
from .model_facts import Access
from .value_binding import number, storage


@dataclass(frozen=True)
class InstanceOperands:
    instance_id: str
    source_id: str
    actor: str
    dtype: str
    accesses: tuple


def project_operands(execution, inputs):
    sources = {o.operation_id: o for o in execution.operations}
    rows = []
    for instance in inputs:
        source = sources[instance.source_id]
        site = source.site
        accesses = tuple(row for a in site.accesses if (row := access_row(
            a, source.context.context.axes, dict(instance.bindings))) is not None)
        dtype = str(getattr(site.expression, 'dtype', ''))
        if not dtype or dtype == 'handle':
            dtype = accesses[0].dtype if accesses else 'float32'
        rows.append(InstanceOperands(instance.instance_id, instance.source_id,
            source.issuer.issuer_ref if source.issuer else 'issuer:unresolved', dtype, accesses))
    return tuple(rows)


def access_row(access, axes, bindings):
    from tilelang import tvm
    t = tvm.tirx
    analyzer = tvm.arith.Analyzer()
    buf = access.buffer
    if buf is None:
        return None
    shape = tuple(number(n, bindings) for n in buf.shape)
    extents = tuple(number(n, bindings) for n in access.extents)
    scope = storage(buf.scope())
    issues = list(access.diagnostics)
    projection = None
    # Projection names are coordinate identities, not substituted representative
    # CTA values. Initially support exact, disjoint affine tile projections.
    if scope == 'global' and all(type(n) is int and n > 0 for n in extents):
        used, valid = [], True
        if access.element_offset is not None and number(access.element_offset, bindings) != 0:
            valid = False
            issues.append('cache_view_base_offset_not_materialized')
        if access.strides:
            actual = tuple(number(s, bindings) for s in access.strides)
            compact = tuple(prod(shape[i + 1:]) if all(type(n) is int for n in shape[i + 1:]) else None
                            for i in range(len(shape)))
            if actual != compact or None in actual:
                valid = False
                issues.append('cache_noncompact_stride_not_materialized')
        coordinates = [a for a in axes if a.execution in ('coherent_parameter', 'temporal')]
        variables = {a.variable for a in coordinates}
        for dimension, (offset, extent) in enumerate(zip(access.offsets, extents)):
            free = set()
            if not isinstance(offset, int):
                t.stmt_functor.post_order_visit(offset, lambda n: free.add(n) if isinstance(n, t.Var) else None)
            if free - variables:
                valid = False
                continue
            remaining = offset
            for axis in coordinates:
                if axis.variable not in free:
                    continue
                if axis.execution != 'coherent_parameter':
                    valid = False  # needs an explicit final Loop ID mapping
                    continue
                coeff = analyzer.simplify(t.stmt_functor.substitute(offset, {axis.variable: t.IntImm(axis.variable.dtype, 1)}) -
                                         t.stmt_functor.substitute(offset, {axis.variable: t.IntImm(axis.variable.dtype, 0)}))
                if number(coeff, {}) != extent or len(free) != 1:
                    valid = False
                axis_count = number(axis.extent.value, {})
                axis_minimum = number(axis.minimum.value, {})
                if axis_count is None or axis_minimum != 0 or shape[dimension] is None or axis_count * extent > shape[dimension]:
                    valid = False
                remaining = analyzer.simplify(offset - axis.variable * extent)
                used.append(axis.physical_tag)
            if number(remaining, {}) != 0:
                valid = False
        if valid:
            projection = tuple(dict.fromkeys(used))
        else:
            issues.append('cache_projection_not_materialized')
    dtype = tvm.DataType(str(buf.dtype))
    return Access(access.storage_ref or str(buf.name), scope, access.mode, str(buf.dtype), shape,
                  tuple(str(v) for v in access.offsets), extents,
                  tuple(str(v) for v in access.strides), projection,
                  dtype.bits * dtype.lanes / 8, tuple(issues),
                  str(access.element_offset) if access.element_offset is not None else '0', access.view_ref)

