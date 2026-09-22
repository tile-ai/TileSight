"""Exact access images recognized from canonical expression/axis identities.

This is a geometry query, not a value evaluator or a dependency inference rule.
Unrecognized images remain the responsibility of the caller's existing proof.
"""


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
