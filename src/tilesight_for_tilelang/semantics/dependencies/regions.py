"""Exact tile-region geometry using existing facts and expression context.

No statement traversal, writer search, register layout, or quantified solving.
Uninterpreted images stay local results, never whole-kernel admission failures.
"""

from dataclasses import replace
from math import prod

from ..contracts import EffectiveDomain, RegionRelation, TileRegion
from ..context import ExpressionContext
from ...errors import Refusal


def _tir():
    from tilelang import tvm
    return tvm, tvm.tirx


def _integer(value):
    _, t = _tir()
    if type(value) is int:
        return value
    if isinstance(value, t.IntImm):
        return int(value)
    if isinstance(value, str) and value.lstrip('-+').isdigit():
        return int(value)
    return None


def _expr(value, context):
    _, t = _tir()
    integer = _integer(value)
    if integer is not None:
        return t.IntImm('int64', integer)
    if not isinstance(value, t.PrimExpr):
        return None
    bound = t.stmt_functor.substitute(value, context.vmap)
    # Check before simplification, which can cancel a wrapped intermediate.
    return context.subst(value) if _safe(bound, context) else None


def _same(left, right):
    if left is right:
        return True
    if hasattr(left, 'same_as') and hasattr(right, 'same_as'):
        return bool(left.same_as(right))
    return False


def _bounds(expr, context):
    bound = context.analyzer.const_int_bound(expr)
    lo, hi = int(bound.min_value), int(bound.max_value)
    return None if lo <= -(2**63 - 1) or hi >= 2**63 - 1 else (lo, hi)


def _safe(expr, context):
    """Check every integer intermediate before algebraic set reasoning."""
    tvm, t = _tir()
    if isinstance(expr, t.IntImm):
        return True
    if isinstance(expr, t.Var):
        return tvm.DataType(str(expr.dtype)).lanes == 1 and str(expr.dtype).startswith(('int', 'uint'))
    if isinstance(expr, t.Call) and getattr(expr.op, 'name', '') in ('tir.shift_right', 'tirx.shift_right'):
        if len(expr.args) != 2 or not all(_safe(a, context) for a in expr.args):
            return False
        value, shift = (_bounds(a, context) for a in expr.args)
        dtype = tvm.DataType(str(expr.args[0].dtype))
        return (value is not None and shift is not None and dtype.lanes == 1 and
                str(dtype).startswith(('int', 'uint')) and 0 <= shift[0] <= shift[1] < dtype.bits)
    if isinstance(expr, t.Cast):
        if not _safe(expr.value, context):
            return False
        interval = _bounds(expr.value, context)
    elif isinstance(expr, (t.Add, t.Sub, t.Mul, t.FloorDiv, t.FloorMod, t.Min, t.Max)):
        if not _safe(expr.a, context) or not _safe(expr.b, context):
            return False
        a, b = _bounds(expr.a, context), _bounds(expr.b, context)
        if a is None or b is None:
            return False
        if isinstance(expr, t.Add):
            interval = (a[0] + b[0], a[1] + b[1])
        elif isinstance(expr, t.Sub):
            interval = (a[0] - b[1], a[1] - b[0])
        elif isinstance(expr, t.Mul):
            corners = [x * y for x in a for y in b]
            interval = (min(corners), max(corners))
        elif isinstance(expr, (t.FloorDiv, t.FloorMod)):
            if b[0] <= 0 <= b[1]:
                return False
            operand_type = tvm.DataType(str(expr.a.dtype))
            if str(operand_type).startswith('int') and b[0] <= -1 <= b[1]:
                minimum = -2**(operand_type.bits-1)
                if a[0] <= minimum <= a[1]:
                    return False
            if isinstance(expr, t.FloorDiv):
                corners = [x // y for x in a for y in b]
                interval = (min(corners), max(corners))
            else:
                interval = (0, b[1]-1) if b[0] > 0 else (b[0]+1, 0)
        else:
            interval = (min(a[0], b[0]), max(a[1], b[1]))
    else:
        return False
    dtype = tvm.DataType(str(expr.dtype))
    if dtype.lanes != 1 or not str(dtype).startswith(('int', 'uint')) or interval is None:
        return False
    lo, hi = (0, 2**dtype.bits - 1) if str(dtype).startswith('uint') else (-2**(dtype.bits-1), 2**(dtype.bits-1)-1)
    return lo <= interval[0] <= interval[1] <= hi


def _true(predicate, context):
    _, t = _tir()
    if predicate is True:
        return True
    if not isinstance(predicate, t.PrimExpr):
        return False
    predicate = t.stmt_functor.substitute(predicate, context.vmap)
    def safe_guard(node):
        if isinstance(node, (t.EQ, t.NE, t.LT, t.LE, t.GT, t.GE)):
            return _safe(node.a, context) and _safe(node.b, context)
        if isinstance(node, (t.And, t.Or)):
            return safe_guard(node.a) and safe_guard(node.b)
        if isinstance(node, t.Not):
            return safe_guard(node.a)
        return isinstance(node, (t.IntImm, t.Var)) and str(node.dtype) == 'bool'
    return safe_guard(predicate) and bool(context.analyzer.can_prove(predicate))


def _holds(predicate, context):
    return bool(predicate) if isinstance(predicate, bool) else bool(context.analyzer.can_prove(predicate))


def _contiguous_lane_image(start, extent, lanes, context):
    """Exact dense affine image of effective logical lanes, never a hull.

    The caller checks original finite-width evaluation before simplification.
    Returned lane IDs are only varying, nonbroadcast dimensions, so singleton
    and broadcast coordinates do not invent cross-dimension correlations.
    """
    tvm, t = _tir()
    if extent != 1:
        return None, None, (), 'indexed_image_not_rectangular'
    origin = context.analyzer.simplify(t.stmt_functor.substitute(start,
        {var:t.IntImm(var.dtype,begin) for _,var,begin,_ in lanes}))
    # Preserve exact unit-stride casts supported before affine flattening.
    # Substitute a valid effective origin, not an out-of-domain zero; never
    # discard a Cast or infer linearity solely from its destination dtype.
    if len(lanes)==1:
        index,var,begin,size=lanes[0]
        widened=t.Cast('int64',start)
        unit=t.Cast('int64',origin)+(t.Cast('int64',var)-t.IntImm('int64',begin))
        if _safe(widened,context) and _safe(unit,context) and _holds(widened==unit,context):
            return origin,size,(index,) if size>1 else (),''
    variables = [var for _,var,_,_ in lanes]
    coefficients = tvm.arith.detect_linear_equation(start,variables)
    if len(coefficients) != len(lanes)+1:
        return None, None, (), 'lane_image_not_affine'
    coefficients = tuple(context.analyzer.simplify(c) for c in coefficients)
    for coefficient in coefficients:
        found=[]
        t.stmt_functor.post_order_visit(coefficient,
            lambda node:found.append(node) if isinstance(node,t.Var) else None)
        if any(_same(v,w) for v in found for w in variables):
            return None, None, (), 'lane_coefficient_not_invariant'
    varying=[]
    for (index,var,begin,size),coefficient in zip(lanes,coefficients[:-1]):
        stride = _integer(coefficient)
        if stride is None or stride < 0:
            return None, None, (), 'lane_stride_not_nonnegative_constant'
        if stride and size > 1:
            varying.append((stride,size,index))
    width=1
    for stride,size,_ in sorted(varying):
        if stride != width:
            return None, None, (), 'lane_image_not_contiguous'
        width *= size
    return origin,width,tuple(index for _,_,index in varying),''


def normalize(access, context=None):
    """Consume effective ranges; never bind original declaration ranges here."""
    tvm, t = _tir()
    effective = context if isinstance(context, EffectiveDomain) else None
    ctx = effective.expression_context if effective else (context or ExpressionContext({}))
    storage, domain = access.storage, access.participation
    logical = storage.synthetic or storage.scope == 'register' or storage.scope.startswith('local.fragment')
    space = 'logical' if logical else 'physical'
    result = TileRegion(access, space)
    if effective and effective.empty:
        return replace(result, bounds=(), empty=True)
    if storage.scope in ('local', 'local.var') or access.proof == 'private_lane_value':
        return replace(result, reason='private_lane_coordinate_frame_not_interpreted')
    lanes = tuple(domain.lane_bindings)
    effective_lanes = []
    for var, _extent, _kind in lanes:
        if any(_same(var,previous) for previous,_,_ in effective_lanes):
            return replace(result, reason='duplicate_lane_coordinate')
        bounds = ctx.ranges.get(var)
        if bounds is None:
            return replace(result, reason='effective_lane_domain_missing')
        begin, size = _integer(bounds.min), _integer(bounds.extent)
        if begin is None or size is None or size < 0:
            return replace(result, reason='effective_lane_domain_not_rectangular')
        if size == 0:
            return replace(result, bounds=(), empty=True)
        effective_lanes.append((var, begin, size))
    guards = access.predicate_expressions + domain.predicate_expressions + (effective.predicates if effective else ())
    if ((access.predicate or domain.predicates) and not guards) or any(not _true(g, ctx) for g in guards):
        return replace(result, reason='guarded_image_not_an_unconditional_box')
    if domain.thread_selection is not None:
        return replace(result, reason='thread_selection_image_not_interpreted')
    extents = tuple(_integer(e) for e in access.extents)
    if any(e is None or e < 0 for e in extents):
        return replace(result, reason='region_extent_not_interpreted')
    origins = access.normalized_expressions
    if not origins:
        # Synthetic logical tiles have declared coordinates, not inferred
        # hardware register addresses. Symbolic printed indices are never parsed.
        origins = access.normalized_indices
    if len(origins) != len(extents) or len(origins) != len(storage.shape):
        return replace(result, reason='region_rank_mismatch')
    try:
        starts = tuple(_expr(x, ctx) for x in origins)
    except (ValueError, TypeError, OverflowError, Refusal) as error:
        return replace(result, reason='address_interpretation:' + type(error).__name__)
    if any(x is None or not _safe(x, ctx) for x in starts):
        return replace(result, reason='address_or_finite_width_not_interpreted')
    bounds, used = [], set()
    for start, extent in zip(starts, extents):
        variables = []
        t.stmt_functor.post_order_visit(start, lambda n: variables.append(n) if isinstance(n, t.Var) else None)
        present = [(i, var, begin, size) for i, (var, begin, size) in enumerate(effective_lanes)
                   if any(_same(var, candidate) for candidate in variables)]
        if present:
            origin,width,contributing,reason = _contiguous_lane_image(start,extent,present,ctx)
            if reason:
                return replace(result, reason=reason)
            if used.intersection(contributing):
                return replace(result, reason='correlated_lane_image')
            used.update(contributing)
            start,extent = origin,width
        # Bounds are mathematical coordinates after the original expression's
        # finite-width evaluation has been checked. Endpoints must also fit int64.
        interval = _bounds(start, ctx)
        if interval is None or interval[1] + extent >= 2**63 - 1:
            return replace(result, reason='coordinate_endpoint_not_bounded')
        lo = t.Cast('int64', start)
        bounds.append((ctx.analyzer.simplify(lo), ctx.analyzer.simplify(lo + extent)))
    return replace(result, bounds=tuple(bounds), empty=any(e == 0 for e in extents))


def _allocation(left, right):
    if left.data is not None and right.data is not None:
        return _same(left.data, right.data)
    return left.storage_id == right.storage_id


def _frame(left, right):
    a, b = left.access.storage, right.access.storage
    if left.space != right.space:
        return False
    def same_field(x, y):
        if isinstance(x, tuple) and isinstance(y, tuple):
            return len(x) == len(y) and all(same_field(a,b) for a,b in zip(x,y))
        if isinstance(x,(str,int,bool,type(None))) and type(x) is type(y):
            return x == y
        return _same(x,y)
    if not all(same_field(getattr(a,f),getattr(b,f)) for f in
               ('scope','shape','dtype','strides','element_offset','synthetic')):
        return False
    if a.declaration is not None or b.declaration is not None:
        return a.declaration is not None and b.declaration is not None and _same(a.declaration, b.declaration)
    # No opaque declaration: only equal declared metadata establishes a frame.
    return a.storage_id == b.storage_id


def _bytes(region, context):
    """Only exact contiguous physical boxes; no eager per-byte expansion."""
    if region.space != 'physical' or region.bounds is None:
        return None
    tvm, _ = _tir()
    storage = region.access.storage
    dtype_name = {'fp16': 'float16', 'fp32': 'float32', 'fp64': 'float64', 'bf16': 'bfloat16'}.get(storage.dtype, storage.dtype)
    try:
        dtype = tvm.DataType(dtype_name)
    except (ValueError, TypeError):
        return None
    if dtype.bits % 8 or dtype.lanes != 1:
        return None
    width = dtype.bits // 8
    shape = tuple(_integer(e) for e in storage.shape)
    offset = _integer(storage.element_offset)
    if offset is None or any(s is None or s < 0 for s in shape):
        return None
    strides = tuple(_integer(s) for s in storage.strides) if storage.strides else tuple(prod(shape[i+1:]) for i in range(len(shape)))
    if len(strides) != len(shape) or any(s is None or s <= 0 for s in strides):
        return None
    pairs = [(_integer(context.analyzer.simplify(a)), _integer(context.analyzer.simplify(b))) for a, b in region.bounds]
    if any(a is None or b is None for a, b in pairs):
        return None
    sizes = [b-a for a,b in pairs]
    if any(s < 0 for s in sizes):
        return None
    # Sorted varying axes must form one dense segment, including transposed
    # contiguous views. Unit axes contribute offsets but not segment gaps.
    running = 1
    for stride, size in sorted((stride, size) for stride, size in zip(strides, sizes) if size > 1):
        if stride != running:
            return None
        running *= size
    first = offset + sum(a*s for (a, _), s in zip(pairs, strides))
    return replace(region, space='bytes', bounds=((first*width, (first + prod(sizes))*width),))


def _geometry(left, right, context, used_bytes=False):
    a, b = left.bounds, right.bounds
    if len(a) != len(b):
        return RegionRelation('unresolved', reason='coordinate_rank_differs', used_bytes=used_bytes)
    empty_a = any(_holds(hi == lo, context) for lo, hi in a)
    empty_b = any(_holds(hi == lo, context) for lo, hi in b)
    if empty_a and empty_b:
        return RegionRelation('equal', left, used_bytes=used_bytes)
    if empty_a or empty_b or any(_holds(ah <= bl, context) or _holds(bh <= al, context)
                                 for (al, ah), (bl, bh) in zip(a,b)):
        return RegionRelation('disjoint', used_bytes=used_bytes)
    intersection = []
    for (al, ah), (bl, bh) in zip(a,b):
        lo = bl if _holds(al <= bl, context) else al if _holds(bl <= al, context) else None
        hi = ah if _holds(ah <= bh, context) else bh if _holds(bh <= ah, context) else None
        if lo is None or hi is None or not _holds(lo < hi, context):
            return RegionRelation('unresolved', reason='symbolic_endpoint_order', used_bytes=used_bytes)
        intersection.append((lo,hi))
    contains = all(_holds(al <= bl, context) and _holds(bh <= ah, context) for (al,ah),(bl,bh) in zip(a,b))
    within = all(_holds(bl <= al, context) and _holds(ah <= bh, context) for (al,ah),(bl,bh) in zip(a,b))
    kind = 'equal' if contains and within else 'contains' if contains else 'within' if within else 'overlap'
    return RegionRelation(kind, replace(left, bounds=tuple(intersection)), used_bytes=used_bytes)


def compare(left, right, context=None):
    """Compare complete coordinate images, not conditional version lifetimes."""
    ctx = context or ExpressionContext({})
    if left.empty and right.empty:
        return RegionRelation('equal', left)
    if left.empty or right.empty:
        return RegionRelation('disjoint')
    if not _allocation(left.access.storage, right.access.storage):
        return RegionRelation('disjoint', reason='different_allocations')
    if left.bounds is None or right.bounds is None:
        return RegionRelation('unresolved', reason=left.reason or right.reason or 'indexed_image')
    if _frame(left, right):
        return _geometry(left, right, ctx)
    if left.space == right.space == 'physical':
        a, b = _bytes(left, ctx), _bytes(right, ctx)
        if a is not None and b is not None:
            return _geometry(a, b, ctx, used_bytes=True)
    return RegionRelation('unresolved', reason='common_coordinate_frame_unavailable')


def subtract(region, cut, context=None):
    """Return (exact disjoint residual regions, reason), or (None, reason)."""
    ctx = context or ExpressionContext({})
    if region.empty:
        return (), ''
    relation = compare(region, cut, ctx)
    if relation.kind == 'unresolved' or relation.used_bytes:
        return None, relation.reason or 'byte_partition_not_projected_to_source_view'
    if relation.kind == 'disjoint':
        return (region,), ''
    if relation.kind in ('equal', 'within'):
        return (), ''
    core, pieces = list(region.bounds), []
    for axis, (lo, hi) in enumerate(relation.intersection.bounds):
        begin, end = core[axis]
        # Equality is the only reason to omit a slab. A nonnegative symbolic
        # width may be zero for some inputs and positive for others.
        if not _holds(begin == lo, ctx):
            piece = list(core)
            piece[axis] = (begin, lo)
            pieces.append(replace(region, bounds=tuple(piece)))
        if not _holds(hi == end, ctx):
            piece = list(core)
            piece[axis] = (hi, end)
            pieces.append(replace(region, bounds=tuple(piece)))
        core[axis] = (lo, hi)
    return tuple(pieces), ''
