"""Consume scoped coordinate facts, not a second control-flow interpreter."""
from itertools import product

from ..errors import Refusal
from .contracts import CtaDispatch
from .dispatch import SWIZZLE_ATTRIBUTE, swizzle_gap, swizzle_coordinates


TAGS = tuple("blockIdx." + axis for axis in "xyz")


def select_dispatch(visited, launch_axes):
    """Use already-interpreted occurrences and domains to select one mapper."""
    from tilelang import tvm
    t = tvm.tirx
    active = [n for n in visited if not n.domain.empty and n.interpretation_status == "interpreted"]
    selected = [n for n in active if n.cta_swizzle is not None]
    if not selected:
        return None, ()
    if len(selected) != 1:
        return None, ("cta_swizzle_multiple_scopes_not_consumed",)
    node = selected[0]
    scope = node.source.path
    gaps = []
    def within(path):
        return path[:len(scope)] == scope
    def parent(path):
        return len(path) < len(scope) and scope[:len(path)] == path
    # A loop-local or selected thread/CTA mapper is not a launch mapper.
    if any(not axis.physical_tag for axis in node.domain.axes) or node.domain.selections:
        gaps.append("cta_swizzle_loop_scope_not_consumed")
    for axis in node.domain.axes:
        bounds = node.domain.expression_context.ranges.get(axis.variable)
        try:
            actual = (node.domain.expression_context.const(bounds.min, "dispatch domain"),
                      node.domain.expression_context.const(bounds.extent, "dispatch domain")) if bounds is not None else None
        except Refusal:
            actual = None
        if actual != (axis.start, axis.extent):
            gaps.append("cta_swizzle_selected_participants_not_consumed")
    for outer in active:
        if parent(outer.source.path) and outer.kind == "branch":
            try:
                outer.domain.expression_context.const(outer.syntax.attribute("condition"), "dispatch branch")
            except Refusal:
                gaps.append("cta_swizzle_conditional_scope_not_consumed")
    cta_vars = [a.variable for tag, a in launch_axes.items() if tag in TAGS]

    def expressions(value):
        if isinstance(value, t.PrimExpr):
            yield value
        elif isinstance(value, (tuple, list)) or type(value).__name__ == "Array":
            for item in value:
                yield from expressions(item)
        elif isinstance(value, t.Buffer):
            yield from expressions(tuple(value.shape) + tuple(value.strides) + (value.elem_offset,))

    for other in active:
        if within(other.source.path) or other.syntax is None:
            continue
        # Inspect only each node's own facts, never recursively walk its body.
        for key, value in other.syntax.attributes:
            if key not in ("value", "condition", "predicate", "indices", "min", "extent",
                           "iter_values", "alloc_buffers", "buffer"):
                continue
            for expr in expressions(value):
                found = []
                try:
                    resolved = other.domain.expression_context.symbolic(expr)
                except Refusal:
                    gaps.append("cta_swizzle_outer_coordinate_use_not_interpreted:" + other.source.node_id)
                    resolved = expr
                for expression in (expr, resolved):
                    t.stmt_functor.post_order_visit(expression, lambda item: found.append(item)
                        if isinstance(item, t.Var) and any(item.same_as(v) for v in cta_vars) else None)
                if found:
                    gaps.append("cta_swizzle_mixed_coordinate_scope:" + other.source.node_id)
    return node.cta_swizzle, tuple(dict.fromkeys(gaps))


def project_dispatch(spec, capture, walker, grid):
    """Original logical XYZ is shared by work grouping and normalized mapper."""
    axes = sorted(walker.grid, key=lambda entry: TAGS.index(walker.grid_tags[entry[0]]))
    by_tag = {walker.grid_tags[var]: (name, extent) for var, name, extent in axes}
    physical = tuple(by_tag.get(tag, (None, 1))[1] for tag in TAGS)
    try:
        device = tuple(walker.env.const(n, "device dispatch grid") for n in capture.device.grid)
    except Refusal:
        device = None
    gap = swizzle_gap(spec, physical)
    if device != physical:
        gap = "cta_swizzle_planned_device_grid_mismatch"
    if capture.device.cluster is None or capture.device.cluster_launch is None:
        gap = "cta_swizzle_cluster_facts_not_captured"
    elif capture.device.cluster_launch or capture.device.cluster != (1, 1, 1):
        gap = "cta_swizzle_cluster_mapping_not_consumed"
    if gap:
        raise Refusal("SOURCE_PROJECTION_INCOMPLETE", gap)
    logical = tuple(swizzle_coordinates(spec, physical))
    names = tuple(reversed(grid))  # Official KernelBuilder.work_axes order.
    rows = []
    for xyz in logical:
        coordinates = {}
        for tag, (name, _extent) in by_tag.items():
            coord = xyz[TAGS.index(tag)]
            if name in walker.splits:
                hi, lo, factor = walker.splits[name]
                coordinates[lo], coordinates[hi] = coord % factor, coord // factor
            else:
                coordinates[name] = coord
        rows.append(tuple(coordinates[name] for name in names))
    order = tuple(rows)
    expected = set(product(*(range(grid[name]) for name in names)))
    if len(order) != len(expected) or set(order) != expected:
        raise Refusal("SOURCE_PROJECTION_INCOMPLETE", "cta_swizzle_normalized_grid_not_bijective")
    fact = CtaDispatch(spec, physical, tuple((tag, name) for tag, (name, _) in by_tag.items()),
                       names, tuple(sorted(walker.splits.items())), order)
    # _Walker.work_units consumes values in its own sorted original-axis order.
    work_coordinates = tuple(tuple(xyz[TAGS.index(walker.grid_tags[var])] for var, _, _ in axes)
                             for xyz in logical)
    return fact, work_coordinates
