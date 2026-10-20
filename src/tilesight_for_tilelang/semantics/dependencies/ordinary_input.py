"""Whole-tile ordinary transfers from already aggregated vocabulary products.

Products of one synchronous store in a perfect element nest are lifted as an
ordered group. Original work and source events stay intact.
"""
from dataclasses import replace

from ..contracts import AggregateProduct, OrdinaryInterpretation
from .domains import domain_gaps
from .participants import summarize_participants
from .participation import ELEMENT_KINDS, measure_domain
from .regions import _integer, _same, normalize


def _variables(value):
    from tilelang import tvm
    found = []
    if not isinstance(value, tvm.tirx.PrimExpr):
        return found
    tvm.tirx.stmt_functor.post_order_visit(value,
        lambda v: found.append(v) if isinstance(v, tvm.tirx.Var) else None)
    return found


def _element_axis(node):
    if node.kind != 'loop' or len(node.children) != 1:
        return None
    return next((a for a in node.children[0][1].domain.axes
                 if a.source == node.source and a.execution in ELEMENT_KINDS), None)


def _ordinary_basis(product, event, consumed, *, store_group=False):
    if (product.actor is not None or product.ring or product.window or product.barrier
            or event.effects or not product.accesses):
        return False
    call = event.call
    if store_group:
        return (bool(consumed) and event.kind == 'store' and call is None and
                ((product.kind in ('load', 'store') and product.engine == 'ldst') or
                 (product.kind == 'elementwise' and product.engine in (None, 'cuda'))))
    if product.kind in ('load', 'store', 'move'):
        # A plain tile copy outside compiler-managed async stages, or an
        # explicitly synchronous scalar-derived transfer. No device guess.
        return (product.engine in (None, 'ldst') and not consumed and
                not any(a.pipeline_schedule for a in event.owning_loops) and
                ((call is not None and call.name == 'tl.tileop.copy' and not call.annotations)
                 or (call is None and product.engine == 'ldst')))
    if product.kind == 'reduce':
        return (product.engine in (None, 'cuda') and not consumed and call is not None
                and call.name == 'tl.tileop.reduce' and not call.annotations)
    if product.kind == 'elementwise':
        return (product.engine in (None, 'cuda') and
                ((consumed and event.kind == 'store') or
                 (call is not None and call.name == 'tl.tileop.fill' and not call.annotations)))
    return False


def aggregate_leaf(leaf, outer, consumed, event, *, store_group=False):
    """Return a transfer-only clone with exact images; never change work units."""
    if len(leaf.products) != 1 or leaf.gaps or domain_gaps(leaf.domain):
        return None, 'ordinary_product_or_domain_not_interpreted'
    product, = leaf.products
    if not _ordinary_basis(product, event, consumed, store_group=store_group):
        return None, 'ordinary_completion_basis_not_interpreted'
    axes = tuple(a for a in leaf.domain.axes if a.execution in ELEMENT_KINDS)
    if (len(axes) != len(consumed) or any(
            a.source != b.source or not _same(a.variable, b.variable)
            for a, b in zip(axes, consumed))):
        return None, 'aggregate_element_ownership_not_exact'
    for axis in leaf.domain.axes:
        bounds = leaf.domain.expression_context.ranges.get(axis.variable)
        if bounds is None:
            return None, 'aggregate_axis_range_missing'
        if axis.execution == 'thread' or axis.execution in ELEMENT_KINDS:
            if (_integer(bounds.min), _integer(bounds.extent)) != (axis.start, axis.extent):
                return None, 'aggregate_partial_participant_or_element_domain'
    accesses = []
    for access in product.accesses:
        from tilelang import tvm
        lanes = access.participation.lane_bindings
        coordinates = access.participation.lane_coordinates
        context = leaf.domain.expression_context.fork()
        normalized = []
        for original, lane, start, count in coordinates:
            if not any(_same(original, a.variable) and (start, count) == (a.start, a.extent)
                       for a in consumed):
                return None, 'aggregate_lane_coordinate_not_bound'
            context.bind_range(lane, tvm.ir.Range.from_min_extent(0, count))
            normalized.append((lane, count))
        if any(not (any(_same(var, a.variable) and count == a.extent for a in consumed) or
                    any(_same(var, lane) and count == size for lane, size in normalized))
               for var, count, _ in lanes):
            return None, 'aggregate_lane_identity_not_bound'
        physical = access.participation.physical_binding
        thread = next((a for a in leaf.domain.axes if a.execution == 'thread'
                       and _same(a.variable, physical)), None)
        if (access.participation.thread_selection is not None or
                (physical is not None and (thread is None or
                 access.participation.physical_threads != (thread.start, thread.start + thread.extent)))):
            return None, 'aggregate_physical_address_not_interpreted'
        region = normalize(access, replace(leaf.domain, expression_context=context))
        if region.bounds is None or region.empty:
            return None, 'aggregate_access_image:' + (region.reason or 'empty')
        starts = tuple(lo for lo, _ in region.bounds)
        extents = tuple(_integer(leaf.domain.expression_context.analyzer.simplify(hi-lo))
                        for lo, hi in region.bounds)
        if any(n is None or n <= 0 for n in extents):
            return None, 'aggregate_extent_not_constant'
        forbidden = tuple(a.variable for a in leaf.domain.axes
                          if a.execution == 'thread' or a.execution in ELEMENT_KINDS) + tuple(
                              lane for lane, _ in normalized)
        if any(_same(v, var) for value in starts for v in _variables(value) for var in forbidden):
            return None, 'aggregate_image_still_participant_dependent'
        participation = replace(access.participation, logical_lanes=(), lane_bindings=(), lane_coordinates=())
        accesses.append(replace(access, participation=participation,
            normalized_expressions=starts, normalized_indices=tuple(map(str, starts)),
            extents=extents, participant_semantics='collective_tile'))
    clone = replace(product, accesses=tuple(accesses))
    return replace(leaf, kind='aggregate_tile', domain=outer.domain, children=(),
                   products=(clone,), measure=measure_domain(outer.domain),
                   aggregate_basis='synchronous_tile'), ''


def interpret_ordinary(source):
    records, reasons = [], list(source.reasons)

    def convert(node):
        axis = _element_axis(node)
        if axis is not None:
            axes, leaf = [], node
            while (current := _element_axis(leaf)) is not None:
                if leaf.gaps or domain_gaps(leaf.domain):
                    reason = 'aggregate_element_scope_has_uninterpreted_semantics'
                    reasons.extend(leaf.gaps + domain_gaps(leaf.domain))
                    reasons.append(node.source.node_id + ':' + reason)
                    return replace(node, gaps=node.gaps + leaf.gaps + (reason,))
                axes.append(current)
                leaf = leaf.children[0][1]
            if leaf.children or not leaf.products:
                reason = 'aggregate_element_nest_is_not_single_product'
                reasons.append(node.source.node_id + ':' + reason)
                return replace(node, gaps=node.gaps + (reason,))
            outer, consumed = node, tuple(axes)
        elif node.products:
            leaf, outer, consumed = node, node, ()
        else:
            return replace(node, children=tuple((role, convert(child)) for role, child in node.children))
        group = len(leaf.products) > 1
        projected, staged = [], []
        event_ids = set()
        for product in leaf.products:
            event = source.event_for(leaf.source, product)
            if event is None:
                result, reason = None, 'aggregate_source_event_not_bound'
            else:
                event_ids.add(event.event_id)
                key = source.products[id(product)]
                result, reason = aggregate_leaf(
                    replace(leaf, products=(product,), product_keys=(key,)),
                    outer, consumed, event, store_group=group)
                if result is not None:
                    staged.append(AggregateProduct(key, leaf.source, consumed, product))
            if result is None:
                reasons.append(leaf.source.node_id + ':' + reason)
                return replace(node, gaps=node.gaps + (reason,))
            projected.append(result)
        # One source expression's vocabulary order, never a same-source join.
        keys = tuple(record.key for record in staged)
        inventory = tuple(sorted(key for key in source.originals if key[0] in event_ids))
        if (len(event_ids) != 1 or keys != inventory
                or tuple(k[1] for k in keys) != tuple(range(len(keys)))):
            reason = 'aggregate_product_group_identity_not_exact'
            reasons.append(leaf.source.node_id + ':' + reason)
            return replace(node, gaps=node.gaps + (reason,))
        records.extend(staged)
        if not group:
            return projected[0]
        return replace(node, kind='sequence', domain=outer.domain, products=(),
                       product_keys=(), aggregate_basis='',
                       children=tuple((f'product:{key[1]}', child)
                                      for key, child in zip(keys, projected)),
                       measure=measure_domain(outer.domain))

    root = convert(source.root)
    return OrdinaryInterpretation(summarize_participants(root), tuple(records),
                                  tuple(dict.fromkeys(reasons)))
