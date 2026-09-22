"""Exact access images recognized from canonical expression/axis identities.

This is a geometry query, not a value evaluator or a dependency inference rule.
Unrecognized images remain the responsibility of the caller's existing proof.
"""

from itertools import product
from math import prod


def sparse_strip_rectangles(access, operation, query, domain, scope):
    """Bounded, exact shared-view strips; never fill holes or join time events."""
    if scope not in {"shared", "dynamic_shared"}:
        raise ValueError("sparse_access_scope_unsupported")
    roots, widths = access.index_root_ids, access.region_shape
    if len(roots) != len(widths) or not roots:
        raise ValueError("access_rank_mismatch")
    if any(type(w) is not int or w <= 0 for w in widths):
        raise ValueError("nonpositive_or_unknown_access_width")
    buffer = query.buffers[access.buffer_id]
    # The same logical view bounds used by the semantic buffer are mandatory;
    # unknown symbolic extents are not permission to use an unbounded image.
    if len(buffer.shape) != len(roots) or any(type(n) is not int or n <= 0 for n in buffer.shape):
        raise ValueError("sparse_access_buffer_bounds_unknown")
    guards = []
    if access.predicate_expr_id:
        guards.append((access.predicate_expr_id, operation.region_id, True))
    ancestors = query.ancestors[operation.region_id]
    for control in query.semantic.controls:
        if control.kind != "conditional_branch" or not control.condition_expr_id:
            continue
        side = True if control.true_region_id in ancestors else False if control.false_region_id in ancestors else None
        if side is not None:
            guards.append((control.condition_expr_id, control.region_id, side))
    relevant = set(query.values.bound_axis_ids((*roots, *(g[0] for g in guards))))
    for root, region in (*((r, operation.region_id) for r in roots),
                         *((r, region) for r, region, _ in guards)):
        relevant.update(set(query.evaluate(root, region).facts) & set(query.axes))
    thread_axes = {a.id for a in query.axes.values() if a.kind == "thread_binding"}
    needed_threads = relevant & thread_axes
    factors = []
    if needed_threads:
        if (domain is None or not needed_threads <= set(domain.axis_ids)
                or not domain.participating_coordinates):
            raise ValueError("sparse_access_actor_domain_missing")
        if len(set(domain.axis_ids)) != len(domain.axis_ids):
            raise ValueError("sparse_access_actor_coordinate_invalid")
        if len(domain.participating_coordinates) > 4096:
            raise ValueError("access_image_enumeration_limit")
        lanes = []
        for point in domain.participating_coordinates:
            if len(point) != len(domain.axis_ids):
                raise ValueError("sparse_access_actor_coordinate_invalid")
            bindings = dict(zip(domain.axis_ids, point))
            for aid, value in bindings.items():
                axis = query.axes.get(aid)
                low = None if axis is None else axis.source.details.get("axis_min")
                if (axis is None or axis.kind != "thread_binding" or type(low) is not int
                        or type(axis.extent) is not int or type(value) is not int
                        or not low <= value < low + axis.extent):
                    raise ValueError("sparse_access_actor_coordinate_invalid")
            lanes.append(bindings)
        factors.append(tuple(lanes))
    for aid in sorted(relevant - thread_axes - set(query.axis_values)):
        axis = query.axes[aid]
        low = axis.source.details.get("axis_min")
        if axis.kind not in {"parallel", "vectorized"}:
            raise ValueError("sparse_access_unbound_temporal_axis")
        if type(low) is not int or type(axis.extent) is not int or axis.extent <= 0:
            raise ValueError("unbound_access_axis")
        if axis.extent > 4096:
            raise ValueError("access_image_enumeration_limit")
        factors.append(tuple({aid: v} for v in range(low, low + axis.extent)))
    if prod(map(len, factors)) > 4096:
        raise ValueError("access_image_enumeration_limit")

    def exact_typed(root, region, at, *, boolean=False):
        pending, seen = [root], set()
        while pending:
            eid = pending.pop()
            if eid in seen:
                continue
            seen.add(eid)
            expr = at.expressions[eid]
            value = at.evaluate(eid, region).exact
            dtype = expr.dtype or ""
            signed = dtype.startswith("int")
            suffix = dtype[3:] if signed else dtype[4:] if dtype.startswith("uint") else ""
            if dtype == "bool" and boolean:
                valid = type(value) in (bool, int) and value in (0, 1)
            elif suffix.isdigit() and int(suffix) > 0 and type(value) is int:
                bits = int(suffix)
                valid = (-(1 << (bits - 1)) if signed else 0) <= value < (1 << (bits - int(signed)))
            else:
                valid = False
            if not valid:
                raise ValueError("sparse_access_value_unknown_or_overflow")
            if expr.access_leaf_id:
                leaf = at.accesses[expr.access_leaf_id]
                indices = tuple(at.evaluate(i, region) for i in leaf.index_root_ids)
                # Only the existing uniform actor-local finite-state contract
                # can hide a load's history. Arbitrary table lookups are not a
                # representative-lane proof of an address image.
                if at.finite_state is None or at.finite_state.read(leaf, indices) is None:
                    raise ValueError("sparse_access_load_address_unsupported")
                pending.extend(leaf.index_root_ids)
            # A finite-state definition's current value is authoritative. Its
            # original initializer is not the expression executed by this use.
            if (expr.definition_id and at.finite_state is not None
                    and at.finite_state.definition(expr.definition_id) is not None):
                continue
            pending.extend(at.values.children(eid))
        return at.evaluate(root, region).exact

    points = set()
    for choices in product(*factors):
        bindings = {aid: value for choice in choices for aid, value in choice.items()}
        at = query.at_axis_values(bindings)
        for root, region, expected in guards:
            if bool(exact_typed(root, region, at, boolean=True)) != expected:
                raise ValueError("sparse_access_guard_not_uniformly_active")
        point = tuple(exact_typed(root, operation.region_id, at) for root in roots)
        if any(x < 0 or x + w > n for x, w, n in zip(point, widths, buffer.shape)):
            raise ValueError("sparse_access_out_of_bounds")
        points.add(point)
    varying = [d for d in range(len(roots)) if len({p[d] for p in points}) > 1]
    if len(varying) != 1:
        raise ValueError("sparse_access_not_single_varying_dimension")
    dimension, = varying
    ordered = sorted(points)
    segments = []
    for point in ordered:
        low, high = point[dimension], point[dimension] + widths[dimension]
        if segments and low <= segments[-1][1]:
            segments[-1] = (segments[-1][0], max(segments[-1][1], high))
        else:
            segments.append((low, high))
    fixed = tuple((x, x + w) for x, w in zip(ordered[0], widths))
    return tuple(fixed[:dimension] + (segment,) + fixed[dimension + 1:] for segment in segments)


def aligned_divmod_rectangle(access, operation, query, domain, scope):
    """Prove a complete Cartesian image/projection of an aligned parallel axis.

For x in [L,U), L and U divisible by N>0, (x//N,x%N) covers
[L//N,U//N) x [0,N). Other dimensions must be fixed. Neither a bounding
box nor the first thread is sufficient evidence for this result.
"""
    if scope not in {"global", "shared", "dynamic_shared", "fragment"}:
        return None
    if len(access.index_root_ids) != len(access.region_shape):
        return None
    if any(type(w) is not int or w <= 0 for w in access.region_shape):
        return None
    thread_axes = {a.id for a in query.axes.values() if a.kind == "thread_binding"}
    roots = access.index_root_ids
    # A representative lane binding must not turn a thread-varying address
    # into an apparently fixed dimension (including private storage).
    if query.values.bound_axis_ids(roots) & thread_axes:
        return None

    def integer_range_fits(expr, low, high):
        dtype = expr.dtype or ""
        signed = dtype.startswith("int")
        suffix = dtype[3:] if signed else dtype[4:] if dtype.startswith("uint") else ""
        if not suffix.isdigit():
            return False
        bits = int(suffix)
        if bits <= 0:
            return False
        lower = -(1 << (bits - 1)) if signed else 0
        upper = (1 << (bits - int(signed))) - 1
        return lower <= low <= high <= upper

    def exact_integer_offset(root):
        # The value resolver uses mathematical integers. A constant subtree
        # must itself fit its declared types before it proves an IR translation;
        # cancellation after an overflowing multiply is not sufficient.
        pending, seen = [root], set()
        while pending:
            eid = pending.pop()
            if eid in seen:
                continue
            seen.add(eid)
            expr = query.expressions[eid]
            value = query.evaluate(eid, operation.region_id).exact
            if type(value) is not int or not integer_range_fits(expr, value, value):
                return None
            pending.extend(query.values.children(eid))
        return query.evaluate(root, operation.region_id).exact

    def parse(root, seen=frozenset()):
        """Return (axis ID, divisor, quotient/remainder, offset, low, high)."""
        if root in seen:
            return None
        seen = seen | {root}
        expr = query.expressions[root]
        if expr.definition_id:
            if query.finite_state is not None and query.finite_state.definition(expr.definition_id) is not None:
                return None
            child, = query.values.children(root)
            return parse(child, seen)
        op = expr.opcode.removeprefix("tirx.").removeprefix("tir.")
        args = expr.operand_ids
        if op == "add" and len(args) == 2:
            for variable, constant in (args, args[::-1]):
                offset = exact_integer_offset(constant)
                part = parse(variable, seen) if type(offset) is int else None
                if part is not None:
                    axis, n, kind, old, low, high = part
                    if integer_range_fits(expr, low + offset, high + offset):
                        return axis, n, kind, old + offset, low + offset, high + offset
            return None
        if op == "sub" and len(args) == 2:
            offset = exact_integer_offset(args[1])
            part = parse(args[0], seen) if type(offset) is int else None
            if part is not None:
                axis, n, kind, old, low, high = part
                if integer_range_fits(expr, low - offset, high - offset):
                    return axis, n, kind, old - offset, low - offset, high - offset
            return None
        if op not in {"floordiv", "floormod"} or len(args) != 2:
            return None
        numerator = query.expressions[args[0]]
        axis_id = numerator.source.details.get("bound_axis_fact_id")
        axis = query.axes.get(axis_id)
        n = query.evaluate(args[1], operation.region_id).exact
        if (
            not numerator.opcode.startswith("var:")
            or numerator.definition_id is not None
            or axis is None or axis.kind != "parallel"
            or axis_id in query.axis_values
            or type(n) is not int or n <= 0
        ):
            return None
        low, extent = axis.source.details.get("axis_min"), axis.extent
        if type(low) is not int or type(extent) is not int or low < 0 or extent <= 0:
            return None
        end = low + extent
        if low % n or end % n or not integer_range_fits(numerator, low, end - 1):
            return None
        a, b = (low // n, end // n - 1) if op == "floordiv" else (0, n - 1)
        if not integer_range_fits(expr, a, b):
            return None
        return axis_id, n, op, 0, a, b

    intervals, parts = [], []
    for root, width in zip(roots, access.region_shape):
        part = parse(root) if width == 1 else None
        if part is not None:
            parts.append(part)
            intervals.append((part[4], part[5] + 1))
        else:
            value = exact_integer_offset(root)
            if type(value) is not int:
                return None
            intervals.append((value, value + width))
    if len(parts) != 1 and (
        len(parts) != 2 or parts[0][:2] != parts[1][:2]
        or {p[2] for p in parts} != {"floordiv", "floormod"}
    ):
        return None

    # Do not enlarge a masked fused axis to its enclosing loop extent. All
    # enclosing guards and the access predicate must hold for the whole image.
    guards = []
    if access.predicate_expr_id:
        guards.append((access.predicate_expr_id, operation.region_id, True))
    ancestors = query.ancestors[operation.region_id]
    for control in query.semantic.controls:
        if control.kind != "conditional_branch" or not control.condition_expr_id:
            continue
        side = True if control.true_region_id in ancestors else False if control.false_region_id in ancestors else None
        if side is not None:
            guards.append((control.condition_expr_id, control.region_id, side))
    for root, region, expected in guards:
        axes = query.values.bound_axis_ids((root,)) & thread_axes
        if axes:
            if domain is None or not axes <= set(domain.axis_ids) or not domain.participating_coordinates:
                return None
            queries = (query.at_axis_values(dict(zip(domain.axis_ids, c))) for c in domain.participating_coordinates)
        else:
            queries = (query,)
        for guarded_query in queries:
            truth = guarded_query.evaluate(root, region).exact
            if truth is None or bool(truth) != expected:
                return None
    return tuple(intervals)
