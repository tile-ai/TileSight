"""P3-B collective value facts and independent sibling operand effects.

Consumes operation-owned P1 facts. It neither walks statements nor schedules
unordered operands, and does not evaluate a collective's numerical result.
"""
from dataclasses import dataclass
from itertools import product

from ....call_descriptions import CALL_DESCRIPTIONS
from ....contracts import ExpressionQuery
from ....expression_query import ExpressionResolver
from ....operations import COLLECTIVES, _SYNC_CALLS, pure_value_call
from ....scoped_context import restore_expressions
from ...conditions.simplify import simplify
from .participants import integer


def _allocation_storages(execution):
    log = execution.selected.queries
    allocated = {d.target_view.data for d in log.index.definitions
                 if d.kind == 'allocation' and d.target_view is not None} if log else set()
    return {a.storage_ref for op in execution.operations for a in op.site.accesses
            if a.buffer is not None and a.buffer.data in allocated and a.storage_ref is not None}


@dataclass(frozen=True)
class _Effects:
    reads: frozenset = frozenset()
    writes: frozenset = frozenset()
    writers: frozenset = frozenset()
    ordered: bool = False


def operand_conflicts(execution, operations, children, roots):
    """Return writer findings only for noncommuting sibling subtrees.

Different pointer symbols alone are not a no-alias proof. This deliberately
uses declared allocation identities and does not disambiguate subregions of
the same allocation. All value and memory effects remain owned by the caller.
    """
    allocations = _allocation_storages(execution)
    summaries, findings = {}, set()

    def independent(a, b):
        return a is not None and b is not None and a != b and a in allocations and b in allocations

    def compare(ids):
        for n, left in enumerate(ids):
            a = summaries[left]
            for right in ids[n + 1:]:
                b = summaries[right]
                if not a.writers and not b.writers:
                    continue
                conflict = a.ordered or b.ordered
                conflict |= any(not independent(x, y) for x in a.writes for y in b.reads | b.writes)
                conflict |= any(not independent(x, y) for x in b.writes for y in a.reads | a.writes)
                if conflict:
                    findings.update((identity, 'unordered_operand_side_effects')
                                    for identity in a.writers | b.writers)

    def visit(identity):
        if identity in summaries:
            return
        item = operations[identity]; site = item.endpoint.operation.site
        descendants = children.get(identity, ())
        for child in descendants:
            visit(child)
        compare(descendants)
        desc = CALL_DESCRIPTIONS.get(site.name)
        ordered = (site.name in _SYNC_CALLS or site.name in COLLECTIVES or
            site.kind == 'call' and not (pure_value_call(site.name) or
                desc is not None and desc.category in ('address', 'atomic_scalar', 'atomic_tile')))
        # Unknown call annotations may specify ordering that this local memory
        # comparison does not interpret (including a stronger atomic order).
        ordered |= bool(getattr(site.expression, 'annotations', {}))
        reads = {use.region.storage for use in item.reads}
        writes = {use.region.storage for use in item.writes}
        writers = {identity} if item.writes else set()
        for child in descendants:
            effect = summaries[child]
            reads.update(effect.reads); writes.update(effect.writes); writers.update(effect.writers)
            ordered |= effect.ordered
        summaries[identity] = _Effects(frozenset(reads), frozenset(writes), frozenset(writers), ordered)

    for root in roots:
        visit(root)
    compare(tuple(roots))
    return tuple(sorted(findings))


def _warp_masks(item):
    """Actual issuing lanes, grouped by physical CUDA warp identity."""
    domain = item.domain
    if domain.box is None or not domain.definite or not item.source_definite:
        return None
    axes = {a.physical_tag: a for a in item.endpoint.operation.context.context.axes if a.execution == 'thread'}
    if 'threadIdx.x' not in axes or not set(domain.frame) <= {'threadIdx.x', 'threadIdx.y', 'threadIdx.z'}:
        return None
    bounds = dict(zip(domain.frame, domain.box.bounds))
    sizes = {name: axes[name].numeric_extent if name in axes else 1
             for name in ('threadIdx.x', 'threadIdx.y', 'threadIdx.z')}
    if any(n is None or n <= 0 for n in sizes.values()):
        return None
    ranges = [range(*bounds.get(name, (0, 1))) for name in ('threadIdx.x', 'threadIdx.y', 'threadIdx.z')]
    masks = {}
    for x, y, z in product(*ranges):
        linear = x + sizes['threadIdx.x'] * (y + sizes['threadIdx.y'] * z)
        warp, lane = divmod(linear, 32)
        masks[warp] = masks.get(warp, 0) | 1 << lane
    return tuple(sorted(masks.items())) or None


def describe_collective(execution, item, operations=None, children=None):
    """Describe a lane exchange from original operand positions.

The existing expression-value/scalar-definition edges carry the value into and
out of this tile-level collective endpoint. A successful record requires each
named lane to be represented by the issuing operation, never just one lane.
    """
    site = item.endpoint.operation.site
    if site.name not in COLLECTIVES:
        return None
    tvm_names = {'tirx.tvm_warp_shuffle', 'tirx.tvm_warp_shuffle_up', 'tirx.tvm_warp_shuffle_down'}
    arity = 5 if site.name in tvm_names else 4
    args = tuple(getattr(site.expression, 'args', ()))
    record = dict(endpoint=item.endpoint.endpoint_id, name=site.name, status='pending', reason='',
        participants=item.domain, controls=(), mask=None, width=None, selector=None,
        selector_bounds=None, warp_size=32, warp_masks=(),
        input_position=(site.use_id, site.expression_path + ('arg:1',)),
        input_endpoints=(), result_endpoint=item.endpoint.endpoint_id,
        completion_scope='participating lanes; no CTA barrier or memory fence')
    if len(args) != arity or site.name == 'tirx.tvm_warp_shuffle_xor':
        record['reason'] = 'collective_call_contract_unresolved'
        return record
    log = execution.selected.queries
    if log is None or site.use_id is None:
        record['reason'] = 'collective_operand_query_unavailable'
        return record
    from tilelang import tvm
    t = tvm.tirx
    resolver = ExpressionResolver(log.index)
    node = item.endpoint.operation.context
    context = restore_expressions(node.context.expressions)
    bindings = {b.variable: t.IntImm(str(b.variable.dtype), b.actual_value)
                for b in item.endpoint.instance.bindings if b.actual_value is not None}
    controls, values = [], {}
    for position, name in ((0, 'mask'), (2, 'selector'), (3, 'width'), *((((4, 'warp_size'),) if arity == 5 else ()))):
        query = resolver.resolve(ExpressionQuery(site.use_id, 'region-segments', site.occurrence,
            child_path=site.expression_path[1:] + (f'arg:{position}',)), context,
            protected_coordinates=tuple(a.variable for a in node.context.axes))
        value = simplify(query.value, context.analyzer, bindings)
        values[name] = value
        controls.append(dict(name=name, query=query, expression=str(value)))
    record['controls'] = tuple(controls)
    mask, width = integer(values.get('mask')), integer(values.get('width'))
    warp_size = integer(values.get('warp_size')) if arity == 5 else 32
    record.update(mask=mask, width=width, warp_size=warp_size, selector=str(values.get('selector')))
    if mask is None or not 0 < mask <= 0xffffffff or width not in (1, 2, 4, 8, 16, 32) or warp_size != 32:
        record['reason'] = 'collective_mask_or_width_unresolved'
        return record
    selector = values.get('selector')
    bound = context.analyzer.const_int_bound(selector) if isinstance(selector, t.PrimExpr) else None
    lo, hi = (integer(selector),) * 2 if integer(selector) is not None else (
        (int(bound.min_value), int(bound.max_value)) if bound is not None else (None, None))
    record['selector_bounds'] = (lo, hi)
    direct = site.name == 'tl.shfl_sync'
    if lo is None or hi is None or lo < 0 or (not direct and hi >= width):
        record['reason'] = 'collective_selector_range_unresolved'
        return record
    masks = _warp_masks(item)
    record['warp_masks'] = masks or ()
    if masks is None or any(active != mask for _, active in masks):
        record['reason'] = 'collective_participant_lanes_unresolved'
        return record
    # Direct CUDA shuffle wraps within width. Bound the residue inventory even
    # when the original selector interval is large. Other variants do not wrap.
    selectors = (tuple(range(width)) if hi - lo + 1 >= width else
                 tuple(sorted({n % width for n in range(lo, hi + 1)}))) if direct else range(lo, hi + 1)
    record['selector_residues'] = tuple(selectors) if direct else ()
    record['selector_residue_interpretation'] = 'conservative_interval_candidates' if direct else 'not_applicable'
    # Each possible source lane must be present in the participant mask.
    for lane in range(32):
        if not (mask >> lane) & 1:
            continue
        base = lane // width * width
        for select in selectors:
            if site.name.endswith(('_up_sync', '_shuffle_up')):
                source = lane - select if lane - select >= base else lane
            elif site.name.endswith(('_down_sync', '_shuffle_down')):
                source = lane + select if lane + select < base + width else lane
            elif site.name.endswith('_xor_sync'):
                source = lane ^ select
            else:
                source = base + select
            if not (mask >> source) & 1:
                record['reason'] = 'collective_source_lane_unavailable'
                return record
    if operations is not None:
        prefix = site.expression_path + ('arg:1',)
        # The statement's expression graph already selects this expanded
        # instance. Source/path equality alone would mix distinct serial
        # iterations and cap16 representatives of the same source call.
        producers, pending = [], list((children or {}).get(item.endpoint.endpoint_id, ()))
        visited = set()
        while pending:
            identity = pending.pop()
            if identity in visited:
                continue
            visited.add(identity)
            op = operations[identity]
            if op.endpoint.operation.site.expression_path[:len(prefix)] != prefix:
                continue
            producers.append(op)
            pending.extend((children or {}).get(identity, ()))
        producers.sort(key=lambda op: op.endpoint.endpoint_id)
        record['input_endpoints'] = tuple(op.endpoint.endpoint_id for op in producers)
        if not producers and not isinstance(args[1], (t.IntImm, t.FloatImm)):
            record['reason'] = 'collective_input_source_unresolved'
            return record
        if any(_warp_masks(op) != masks for op in producers):
            record['reason'] = 'collective_input_lane_coverage_unresolved'
            return record
    else:
        record['reason'] = 'collective_input_source_unresolved'
        return record
    record.update(status='interpreted', reason='')
    return record
