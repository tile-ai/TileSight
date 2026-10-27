"""Recognize checked affine/slot geometry in already queried access operands."""
from dataclasses import dataclass
from ..expressions import _safe_value
from ..scoped_context import restore_expressions
from .contracts import DependencyEndpoint, ProjectedAccess
from .relative import Affine, Modulo, IntervalMap, SymbolicRegion


@dataclass(frozen=True, eq=False)
class NativeAccessMap:
    """Keep activation, participant and native expression facts alongside geometry."""
    access: ProjectedAccess
    endpoint: DependencyEndpoint
    region: SymbolicRegion


class _Unrecognized(Exception):
    pass


def normalize_access(access, endpoint, index, *, coordinate_parser=None):
    """No re-query or substitution; caller owns the two-sided participation facts."""
    from tilelang import tvm
    t = tvm.tirx
    description = access.description
    symbols = {s.variable: s.symbol_id for s in index.symbols}
    context = restore_expressions(endpoint.node.context.expressions)

    def parse(value):
        if type(value) is int:
            return Affine(constant=value)
        if isinstance(value, t.IntImm):
            return Affine(constant=int(value))
        if isinstance(value, t.Var):
            if value not in symbols:
                raise _Unrecognized('coordinate_symbol_unregistered')
            return Affine(((symbols[value], 1),))
        if isinstance(value, t.Cast):
            # The complete expression has already passed finite-width safety.
            return parse(value.value)
        if isinstance(value, (t.Add, t.Sub, t.Mul, t.FloorMod)):
            left, right = parse(value.a), parse(value.b)
            if not isinstance(left, Affine) or not isinstance(right, Affine):
                raise _Unrecognized('nested_modular_expression_unresolved')
            if isinstance(value, (t.Add, t.Sub)):
                return left.add(right if isinstance(value, t.Add) else right.scale(-1))
            if isinstance(value, t.Mul):
                if not left.terms:
                    return right.scale(left.constant)
                if not right.terms:
                    return left.scale(right.constant)
                raise _Unrecognized('nonlinear_coordinate_unresolved')
            if right.terms or right.constant <= 0:
                raise _Unrecognized('slot_modulus_unresolved')
            if not left.terms:
                return Affine(constant=left.constant % right.constant)
            return Modulo(left, right.constant)
        raise _Unrecognized('coordinate_form_unresolved')

    def coordinate(field):
        if field.status not in ('constant', 'symbolic'):
            return None, field.reasons or ('coordinate_' + field.status,)
        value = field.value
        if type(value) is not int:
            dtype = tvm.DataType(str(getattr(value, 'dtype', 'handle')))
            if dtype.lanes != 1 or not str(dtype).startswith(('int', 'uint')):
                return None, ('coordinate_dtype_unresolved',)
            if not _safe_value(value, context):
                return None, ('coordinate_arithmetic_unverified',)
        try:
            if coordinate_parser is not None:
                return coordinate_parser(value, symbols)
            return parse(value), ()
        except _Unrecognized as error:
            return None, (str(error),)

    if description.form not in ('point', 'tile_region'):
        return NativeAccessMap(access, endpoint, SymbolicRegion(description.storage_ref,
            description.view_ref, (), (*description.diagnostics, 'region_form_unresolved')))
    if len(access.offsets) != len(access.extents):
        return NativeAccessMap(access, endpoint, SymbolicRegion(description.storage_ref,
            description.view_ref, (), (*description.diagnostics, 'region_rank_unresolved')))
    dimensions = []
    for offset, size in zip(access.offsets, access.extents):
        start, reasons = coordinate(offset)
        extent = size.value
        if (size.status == 'constant' and isinstance(extent, t.IntImm) and
                tvm.DataType(str(extent.dtype)).lanes == 1):
            extent = int(extent)
        if size.status != 'constant' or type(extent) is not int or extent < 0:
            extent = None
            reasons += size.reasons or ('region_extent_unresolved',)
        dimensions.append(IntervalMap(start, extent, reasons))
    frame, layout_reasons = _frame_basis(access, dimensions, context)
    return NativeAccessMap(access, endpoint, SymbolicRegion(description.storage_ref,
        description.view_ref, tuple(dimensions), description.diagnostics + layout_reasons, frame))


def _frame_basis(access, dimensions, context):
    """A conservative injectivity check, not physical view/address lowering."""
    from tilelang import tvm
    t = tvm.tirx
    description = access.description
    explicit = bool(description.strides)
    if description.layout not in ('compact', 'explicit_strides') or (
            description.layout == 'explicit_strides' and not explicit):
        return '', ('explicit_stride_mapping_unverified',)
    if not isinstance(description.element_offset, t.IntImm):
        return '', ('view_element_offset_unverified',)
    if not explicit and len(dimensions) <= 1:
        return 'compact_scalar_or_1d_constant_offset', ()
    shape = description.buffer.shape
    if len(shape) != len(dimensions) or any(not isinstance(n, t.IntImm) or int(n) <= 0 for n in shape):
        return '', ('compact_shape_mapping_unverified',)
    if explicit:
        strides = description.strides
        if len(strides) != len(shape) or any(not isinstance(s, t.IntImm) or int(s) <= 0 for s in strides):
            return '', ('explicit_stride_mapping_unverified',)
        # A sufficient injectivity check within this view, not a physical address
        # conversion. A step along each dimension must exceed the entire span
        # of the smaller-stride dimensions. Singleton dimensions add no span.
        span = 0
        for stride, size in sorted((int(s), int(n)) for s, n in zip(strides, shape) if int(n) > 1):
            if stride <= span:
                return '', ('explicit_stride_mapping_unverified',)
            span += (size - 1) * stride
    for field, dimension, size in zip(access.offsets, dimensions, shape):
        if dimension.start is None or dimension.extent is None:
            return '', ('compact_coordinate_domain_unverified',)
        value = field.value
        if type(value) is int:
            lo = hi = value
        else:
            bound = context.analyzer.const_int_bound(value)
            lo, hi = int(bound.min_value), int(bound.max_value)
        if lo < 0 or hi + dimension.extent > int(size):
            return '', ('compact_coordinate_domain_unverified',)
    return ('explicit_strides_in_bounds_separated_span_constant_offset' if explicit else
            'compact_in_bounds_literal_shape_constant_offset'), ()
