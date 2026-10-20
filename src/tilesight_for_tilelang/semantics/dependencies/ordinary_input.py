"""Whole-tile ordinary transfers from already aggregated vocabulary products.

Products retain their source invocation identities. Structured element bodies
may be grouped by statement only when their source lanes commute.
"""
from dataclasses import dataclass, replace

from ..contracts import AggregateProduct, OrdinaryInterpretation
from .domains import domain_gaps, for_access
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
    if event.kind == 'binding':
        # A value definition may load data and compute a fresh value. It is
        # not a source store or an implicit asynchronous/synchronizing action.
        return (bool(consumed) and call is None and
                ((product.kind == 'load' and product.engine == 'ldst') or
                 (product.kind == 'elementwise' and product.engine in (None, 'cuda'))))
    if store_group or event.kind == 'store' and consumed:
        return (bool(consumed) and event.kind == 'store' and call is None and
                ((product.kind in ('load', 'store', 'move') and product.engine == 'ldst') or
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


def _role_scope(domain):
    """Compare execution ownership without the element axes being eliminated."""
    from .evaluation_scope import scope_for
    scope = scope_for(domain)
    elements = tuple(a.variable for a in scope.axes if a.execution in ELEMENT_KINDS)
    return replace(scope,
        axes=tuple(a for a in scope.axes if a.execution not in ELEMENT_KINDS),
        ranges=tuple(r for r in scope.ranges if not any(_same(r[0], v) for v in elements)))


def _role_participation(domain, participation):
    """An exact contiguous physical role, not merely an equal thread count."""
    from .evaluation_scope import _expression_equal, scope_for
    threads = [a for a in domain.axes if a.execution == 'thread']
    thread = next((a for a in threads if a.physical_tag == 'threadIdx.x'), None)
    if (domain.empty or domain_gaps(domain) or thread is None or
            participation.thread_selection is not None or
            not _same(thread.variable, participation.physical_binding)):
        return False
    for axis in threads:
        bounds = domain.expression_context.ranges.get(axis.variable)
        if bounds is None:
            return False
        start, count = _integer(bounds.min), _integer(bounds.extent)
        if (start is None or count is None or count <= 0 or
                not axis.start <= start < start + count <= axis.start + axis.extent):
            return False
        if axis is thread:
            if participation.physical_threads != (start, start + count):
                return False
        elif (axis.physical_tag not in ('threadIdx.y', 'threadIdx.z') or
              (axis.start, axis.extent, start, count) != (0, 1, 0, 1)):
            return False
    # Ignore only literal true predicates, using the existing scope convention.
    recorded = scope_for(replace(domain, predicates=participation.predicate_expressions)).predicates
    expected = scope_for(domain).predicates
    return len(recorded) == len(expected) and all(
        _expression_equal(a, b) for a, b in zip(recorded, expected))


def aggregate_leaf(leaf, outer, consumed, event, *, store_group=False, role_domain=None):
    """Return a transfer-only clone with exact images; never change work units."""
    if len(leaf.products) != 1 or leaf.gaps or domain_gaps(leaf.domain):
        return None, 'ordinary_product_or_domain_not_interpreted'
    product, = leaf.products
    if not _ordinary_basis(product, event, consumed, store_group=store_group):
        return None, 'ordinary_completion_basis_not_interpreted'
    if role_domain is not None:
        if (leaf.domain.empty or outer.domain.empty or outer.gaps or domain_gaps(outer.domain) or
                _role_scope(leaf.domain) != _role_scope(role_domain) or
                _role_scope(outer.domain) != _role_scope(role_domain) or
                not _role_participation(role_domain, event.participation)):
            return None, 'aggregate_role_domain_not_exact'
    axes = tuple(a for a in leaf.domain.axes if a.execution in ELEMENT_KINDS)
    if (len(axes) != len(consumed) or any(
            a.source != b.source or not _same(a.variable, b.variable)
            for a, b in zip(axes, consumed))):
        return None, 'aggregate_element_ownership_not_exact'
    for axis in leaf.domain.axes:
        bounds = leaf.domain.expression_context.ranges.get(axis.variable)
        if bounds is None:
            return None, 'aggregate_axis_range_missing'
        if ((axis.execution == 'thread' and role_domain is None)
                or axis.execution in ELEMENT_KINDS):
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
        # A lazy expression may issue a load for a strict lane prefix. Its
        # validated predicate, not an arbitrary smaller count, owns this image.
        access_domain = for_access(replace(leaf.domain, expression_context=context), access)
        if domain_gaps(access_domain) or access_domain.empty:
            return None, 'aggregate_access_activation_not_interpreted'
        context = access_domain.expression_context
        def lane_bound(var, count):
            owned = (any(_same(var, a.variable) for a in consumed) or
                     any(_same(var, lane) for lane, _ in normalized))
            bounds = context.ranges.get(var)
            return (owned and bounds is not None and _integer(bounds.min) == 0
                    and _integer(bounds.extent) == count)
        if any(not lane_bound(var, count)
               for var, count, _ in lanes):
            return None, 'aggregate_lane_identity_not_bound'
        physical = access.participation.physical_binding
        thread = next((a for a in leaf.domain.axes if a.execution == 'thread'
                       and _same(a.variable, physical)), None)
        if role_domain is not None and not _role_participation(access_domain, access.participation):
            return None, 'aggregate_role_access_not_exact'
        if role_domain is None and (access.participation.thread_selection is not None or
                (physical is not None and (thread is None or
                 access.participation.physical_threads != (thread.start, thread.start + thread.extent)))):
            return None, 'aggregate_physical_address_not_interpreted'
        region = normalize(access, access_domain)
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
        # The exact image above already includes pure lane predicates. Keeping
        # their now-eliminated variables would make the transfer unreadable to
        # ordinary dependence analysis. Preserve all source/work facts; only
        # this transfer-only clone discharges those image-owned predicates.
        def remaining_guards(predicates):
            kept = []
            for predicate in predicates:
                variables = _variables(predicate)
                eliminated = [v for v in variables if any(_same(v, a) for a in forbidden)]
                if eliminated:
                    if len(eliminated) != len(variables):
                        return None
                else:
                    kept.append(predicate)
            return tuple(kept)
        guards = remaining_guards(access.predicate_expressions)
        participant_guards = remaining_guards(access.participation.predicate_expressions)
        if guards is None or participant_guards is None:
            return None, 'aggregate_guard_still_participant_dependent'
        participation = replace(access.participation, logical_lanes=(), lane_bindings=(), lane_coordinates=(),
            predicates=tuple(map(str, participant_guards)), predicate_expressions=participant_guards,
            guard_facts=())
        accesses.append(replace(access, participation=participation,
            normalized_expressions=starts, normalized_indices=tuple(map(str, starts)),
            extents=extents, participant_semantics='collective_tile',
            predicate=' and '.join(map(str, guards)) or None, predicate_expressions=guards))
    clone = replace(product, accesses=tuple(accesses))
    return replace(leaf, kind='aggregate_tile', domain=outer.domain, children=(),
                   products=(clone,), measure=measure_domain(outer.domain),
                   aggregate_basis='synchronous_tile'), ''


@dataclass(frozen=True)
class AggregatedSource:
    root: object
    products: tuple
    gaps: tuple


def _aggregate_source(source, *, elements_only=False):
    records, reasons = [], list(source.reasons)

    def products(leaf, outer, consumed):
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
                    outer, consumed, event, store_group=group,
                    role_domain=outer.domain if elements_only else None)
                if result is not None:
                    staged.append(AggregateProduct(key, leaf.source, consumed, product))
            if result is None:
                return leaf, (), (leaf.source.node_id + ':' + reason,)
            projected.append(result)
        # One source expression's vocabulary order, never a same-source join.
        keys = tuple(record.key for record in staged)
        inventory = tuple(sorted(key for key in source.originals if key[0] in event_ids))
        if (len(event_ids) != 1 or keys != inventory
                or tuple(k[1] for k in keys) != tuple(range(len(keys)))):
            reason = 'aggregate_product_group_identity_not_exact'
            return leaf, (), (leaf.source.node_id + ':' + reason,)
        if not group:
            return projected[0], tuple(staged), ()
        return replace(leaf, kind='sequence', domain=outer.domain, products=(),
                       product_keys=(), aggregate_basis='',
                       children=tuple((f'product:{key[1]}', child)
                                      for key, child in zip(keys, projected)),
                       measure=measure_domain(outer.domain)), tuple(staged), ()

    def element_region(outer):
        from .element_interchange import interchange_gaps
        from ..recursive_program import _consumable_branch
        staged, failures, leaves = [], [], []
        event_map = {e.event_id: e for values in source.events.values() for e in values}

        def visit(node, axes=()):
            if node.domain.empty and node.interpretation_status == 'empty':
                # Selection was already interpreted; no vocabulary work was
                # emitted for this occurrence. Keep its inactive subtree.
                return node
            local = node.gaps + domain_gaps(node.domain)
            failures.extend(local)
            if node.interpretation_status != 'interpreted':
                failures.append('aggregate_element_node_not_interpreted:' + node.source.node_id)
            if any(event_map[eid].effects for eid in node.event_ids if eid in event_map):
                failures.append('aggregate_element_effect_not_interchanged:' + node.source.node_id)
            axis = _element_axis(node)
            if axis is not None:
                axes = axes + (axis,)
            elif node.kind in ('loop', 'selector'):
                failures.append('aggregate_element_nested_temporal_or_selector:' + node.source.node_id)
                return node
            elif node.kind == 'branch':
                if not _consumable_branch(node):
                    failures.append('aggregate_element_activation_not_consumed:' + node.source.node_id)
                    return node
            elif node.kind not in ('sequence', 'binding', 'block', 'block_realize',
                                    'attribute', 'identity', 'store', 'evaluate'):
                failures.append('aggregate_element_structure_not_consumed:' + node.kind)
                return node
            if node.products:
                if node.children and node.kind != 'binding':
                    failures.append('aggregate_element_product_has_children:' + node.source.node_id)
                    return node
                result, consumed, gaps = products(node, outer, axes)
                staged.extend(consumed)
                failures.extend(gaps)
                leaves.append((node, axes))
                if node.children:
                    # A lexical definition executes before its body. Its
                    # source event still owns only its own product group.
                    children = tuple((role, visit(child, axes)) for role, child in node.children)
                    return replace(node, kind='sequence', domain=outer.domain,
                        products=(), product_keys=(), event_ids=(), aggregate_basis='',
                        children=(('definition', result), *children),
                        measure=measure_domain(outer.domain))
                return result
            children = tuple((role, visit(child, axes)) for role, child in node.children)
            return replace(node, kind='sequence' if axis is not None else node.kind,
                domain=outer.domain, children=children, measure=measure_domain(outer.domain))

        projected = visit(outer)
        # Each genuine source invocation must occur once. A duplicated tree
        # reference must not double its products or silently share accounting.
        keys = [record.key for record in staged]
        if len(keys) != len(set(keys)):
            failures.append('aggregate_product_invocation_repeated')
        if len(leaves) > 1:
            failures.extend(interchange_gaps(leaves))
        if not leaves:
            failures.append('aggregate_element_region_has_no_products')
        if failures:
            failures = tuple(dict.fromkeys(failures))
            reasons.extend(failures)
            return replace(outer, gaps=outer.gaps + failures)
        records.extend(staged)
        return projected

    def convert(node):
        if _element_axis(node) is not None:
            return element_region(node)
        if node.products and not elements_only:
            projected, staged, gaps = products(node, node, ())
            reasons.extend(gaps)
            if gaps:
                return replace(node, gaps=node.gaps + gaps)
            records.extend(staged)
            return projected
        return replace(node, children=tuple((role, convert(child)) for role, child in node.children))

    root = convert(source.root)
    return AggregatedSource(root, tuple(records), tuple(dict.fromkeys(reasons)))


def aggregate_element_work(source):
    """Consume only element axes; tile/synchronization obligations remain intact.

    Uses the same aggregation logic as ordinary transfers, with exact role
    ownership. This does not certify whole-kernel dependence or completion.
    """
    return _aggregate_source(source, elements_only=True)


def interpret_ordinary(source):
    aggregated = _aggregate_source(source)
    return OrdinaryInterpretation(summarize_participants(aggregated.root),
                                  aggregated.products, aggregated.gaps)
