"""Whole-tile ordinary transfers from already aggregated vocabulary products.

Only a single product in a perfect element nest is lifted. The original tree,
product and access facts stay intact; async completion is not interpreted here.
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


def _ordinary_basis(product, event, consumed):
    if (product.actor is not None or product.ring or product.window or product.barrier
            or event.effects or not product.accesses):
        return False
    call = event.call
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


def aggregate_leaf(leaf, outer, consumed, event):
    """Return a transfer-only clone with exact images; never change work units."""
    if len(leaf.products) != 1 or leaf.gaps or domain_gaps(leaf.domain):
        return None, 'ordinary_product_or_domain_not_interpreted'
    product, = leaf.products
    if not _ordinary_basis(product, event, consumed):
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
        lanes = access.participation.lane_bindings
        if any(not any(_same(var, a.variable) and count == a.extent
                       for a in consumed) for var, count, _ in lanes):
            return None, 'aggregate_lane_identity_not_bound'
        physical = access.participation.physical_binding
        thread = next((a for a in leaf.domain.axes if a.execution == 'thread'
                       and _same(a.variable, physical)), None)
        if (access.participation.thread_selection is not None or
                (physical is not None and (thread is None or
                 access.participation.physical_threads != (thread.start, thread.start + thread.extent)))):
            return None, 'aggregate_physical_address_not_interpreted'
        region = normalize(access, leaf.domain)
        if region.bounds is None or region.empty:
            return None, 'aggregate_access_image:' + (region.reason or 'empty')
        starts = tuple(lo for lo, _ in region.bounds)
        extents = tuple(_integer(leaf.domain.expression_context.analyzer.simplify(hi-lo))
                        for lo, hi in region.bounds)
        if any(n is None or n <= 0 for n in extents):
            return None, 'aggregate_extent_not_constant'
        forbidden = tuple(a.variable for a in leaf.domain.axes
                          if a.execution == 'thread' or a.execution in ELEMENT_KINDS)
        if any(_same(v, var) for value in starts for v in _variables(value) for var in forbidden):
            return None, 'aggregate_image_still_participant_dependent'
        participation = replace(access.participation, logical_lanes=(), lane_bindings=())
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
            if leaf.children or len(leaf.products) != 1:
                reason = 'aggregate_element_nest_is_not_single_product'
                reasons.append(node.source.node_id + ':' + reason)
                return replace(node, gaps=node.gaps + (reason,))
            outer, consumed = node, tuple(axes)
        elif node.products:
            leaf, outer, consumed = node, node, ()
        else:
            return replace(node, children=tuple((role, convert(child)) for role, child in node.children))
        event = source.event_for(leaf.source, leaf.products[0]) if len(leaf.products) == 1 else None
        if event is None:
            result, reason = None, 'aggregate_source_event_not_bound'
        else:
            result, reason = aggregate_leaf(leaf, outer, consumed, event)
        if result is None:
            reasons.append(leaf.source.node_id + ':' + reason)
            return replace(node, gaps=node.gaps + (reason,))
        product, = leaf.products
        records.append(AggregateProduct(source.products[id(product)], leaf.source, consumed, product))
        return result

    root = convert(source.root)
    return OrdinaryInterpretation(summarize_participants(root), tuple(records),
                                  tuple(dict.fromkeys(reasons)))
