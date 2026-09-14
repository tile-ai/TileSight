"""Bounded source-address proof for independent CTA placement.

This proves memory isolation in the model's semantic buffer identity space,
not runtime pointer non-aliasing or a latency/scheduling result. Only address
and predicate relevant serial coordinates are enumerated, never sync events.
"""

from dataclasses import asdict, dataclass
from itertools import product
from math import prod
from types import SimpleNamespace

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.source.synchronization import ActorThreadDomain
from tilesight_for_tilelang.model.graph.access_frontier import _prove_disjoint_rectangles
from tilesight_for_tilelang.model.graph.access_relations import AccessUseIndex
from tilesight_for_tilelang.model.graph.pipeline_data import _rectangular_intervals
from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex
from tilesight_for_tilelang.model.values.resolver import WorkloadValueResolver


@dataclass(frozen=True)
class CTAMemoryIndependenceProof:
    status: str
    source_digest: str
    cta_domain_digest: str
    context_digest: str
    footprint_digest: str
    evidence_ids: tuple[str, ...]
    access_projection_counts: tuple[tuple[str, str, int], ...]
    statistics: tuple[tuple[str, int], ...]
    reason: str = ""
    scope: str = (
        "all explicit source CTAs; global write/write and write/read isolation "
        "under semantic buffer identity, not runtime pointer non-aliasing; "
        "no atomic collaboration, cluster, scheduling or latency claim"
    )

    def to_payload(self):
        return {"schema": "source-cta-memory-independence/v1", **asdict(self)}


class _AddressQuery(WorkloadValueResolver):
    """Query-local memoization of successful exact shared-resolver results.

    Bound coordinates and state never share a memo. Unknown/cyclic results are
    deliberately not cached: their diagnostic can depend on the active stack.
    """

    def __init__(self, resolver):
        self.__dict__.update(resolver.__dict__)
        self._address_memo = {}

    def at_axis_values(self, values):
        result = super().at_axis_values(values)
        result._address_memo = {}
        return result

    def evaluate(self, expression_id, region_id, stack=frozenset()):
        key = (expression_id, region_id)
        if key in stack:
            return super().evaluate(expression_id, region_id, stack)
        if key in self._address_memo:
            return self._address_memo[key]
        value = super().evaluate(expression_id, region_id, stack)
        if value.reason is None and value.exact is not None:
            self._address_memo[key] = value
        return value


def _axis_range(axis):
    start = axis.source.details.get("axis_min")
    if type(start) is not int or type(axis.extent) is not int or axis.extent < 0:
        raise ValueError("cta_memory_unknown_axis_domain:" + axis.id)
    return range(start, start + axis.extent)


def _truth(query, expression, region):
    value = query.evaluate(expression, region)
    if type(value.exact) not in (bool, int):
        raise ValueError("cta_memory_unknown_predicate:" + expression)
    return bool(value.exact)


def prove_cta_memory_independence(
    source, *, cta_coordinates, resolver=None,
    max_projection_points=1_000_000, max_rectangle_pairs=4096,
):
    """Prove placement independence for a complete explicit CTA domain.

    ``cta_coordinates`` contains one tuple of ``(block_axis_id, value)`` pairs
    per real CTA (e.g. flattened execution-partition member_coordinates). The
    source launch/domain is checked independently, so representatives or
    duplicate/omitted CTAs cannot acquire a complete proof. Unproved geometry
    and unsupported facts return ``status='unresolved'``, never a safe default.
    """
    semantic = source.bundle.semantic
    index = SourceSemanticIndex(semantic)
    query = _AddressQuery(resolver or index.quantity_resolver or WorkloadValueResolver(semantic))
    source_digest = content_digest(semantic)
    context_digest = content_digest((query.parameters, query.tensors))
    coordinates = tuple(tuple(sorted(c)) for c in cta_coordinates)
    domain_digest = content_digest(tuple(sorted(coordinates)))
    evidence, counts, footprints = set(), [], {}
    points = 0
    pair_budget = [max_rectangle_pairs]

    def result(status, reason=""):
        return CTAMemoryIndependenceProof(
            status, source_digest, domain_digest, context_digest,
            content_digest(tuple(sorted((key, tuple(sorted(value))) for key, value in footprints.items()))),
            tuple(sorted(evidence)), tuple(counts),
            (("cta_count", len(coordinates)), ("projection_points", points),
             ("unique_rectangles", len(footprints)),
             ("rectangle_pair_checks", max_rectangle_pairs - pair_budget[0])), reason,
        )

    try:
        if max_projection_points < 0 or max_rectangle_pairs < 0:
            raise ValueError("cta_memory_invalid_budget")
        if semantic.coverage_state != "complete":
            raise ValueError("cta_memory_incomplete_source_coverage")
        if query.semantic is not semantic and content_digest(query.semantic) != source_digest:
            raise ValueError("cta_memory_resolver_source_mismatch")
        if query.axis_values or query.finite_state is not None:
            raise ValueError("cta_memory_requires_unbound_context")
        if semantic.launch is None or semantic.launch.cluster not in (None, (1, 1, 1)):
            raise ValueError("cta_memory_cluster_unsupported")
        axes = tuple(a for a in semantic.axes if a.kind == "block_binding")
        ranges = tuple(_axis_range(a) for a in axes)
        size = prod(len(r) for r in ranges)
        if size > max_projection_points:
            raise ValueError("cta_memory_domain_budget")
        expected = {tuple(sorted(zip((a.id for a in axes), c))) for c in product(*ranges)}
        if len(coordinates) != len(set(coordinates)) or set(coordinates) != expected:
            raise ValueError("cta_memory_incomplete_explicit_domain")
        if any(type(v) is not int for c in coordinates for _, v in c):
            raise ValueError("cta_memory_noninteger_coordinates")
        if any(type(v) is not int or v <= 0 for v in semantic.launch.grid) or prod(semantic.launch.grid) != size:
            raise ValueError("cta_memory_launch_domain_mismatch")
        bound_dimensions = {}
        for axis in axes:
            if axis.binding_tag not in {"blockIdx.x", "blockIdx.y", "blockIdx.z"}:
                raise ValueError("cta_memory_unknown_block_binding:" + axis.id)
            dimension = "xyz".index(axis.binding_tag[-1])
            if dimension in bound_dimensions:
                raise ValueError("cta_memory_duplicate_block_binding")
            bound_dimensions[dimension] = axis.extent
        if any(bound_dimensions.get(i, 1) != extent for i, extent in enumerate(semantic.launch.grid)):
            raise ValueError("cta_memory_launch_dimension_mismatch")
        evidence.add(semantic.launch.id)
        evidence.update(a.id for a in axes)
        buffers = {b.id: b for b in semantic.buffers}
        global_accesses = tuple(a for a in semantic.accesses if buffers[a.buffer_id].scope == "global")
        if any(a.access_kind in {"atomic", "unknown"} for a in global_accesses):
            raise ValueError("cta_memory_atomic_or_unknown_access")
        if any(buffers[a.buffer_id].scope == "unknown" for a in semantic.accesses):
            raise ValueError("cta_memory_unknown_storage_scope")
        written = {a.buffer_id for a in global_accesses if a.access_kind in {"write", "read_write"}}
        uses = AccessUseIndex(semantic)
        thread_axes = tuple(a for a in semantic.axes if a.kind == "thread_binding")
        thread_ids = {a.id for a in thread_axes}
        thread_ranges = tuple(_axis_range(a) for a in thread_axes)
        if prod(len(r) for r in thread_ranges) > 4096:
            raise ValueError("cta_memory_thread_domain_budget")
        if any(not r for r in thread_ranges):
            raise ValueError("cta_memory_empty_thread_domain")

        for access in global_accesses:
            if access.buffer_id not in written:
                continue  # Read-only buffer identities cannot cause a conflict.
            owners = uses.uses(access.id)
            if not owners:
                raise ValueError("cta_memory_unowned_access:" + access.id)
            if any(type(w) is not int or w <= 0 for w in access.region_shape):
                raise ValueError("cta_memory_unknown_access_shape:" + access.id)
            for owner in owners:
                operation = SimpleNamespace(id=owner.owner_fact_id, region_id=owner.region_id)
                conditions = list(index.branch_conditions[owner.region_id])
                if access.predicate_expr_id:
                    conditions.append((access.predicate_expr_id, True))
                pure_thread, remaining = [], []
                for expression, expected_side in conditions:
                    dependencies = set(query.evaluate(expression, owner.region_id).facts) & set(index.axes)
                    dependencies.update(index.values.bound_axis_ids((expression,)))
                    if dependencies & thread_ids:
                        if not dependencies <= thread_ids:
                            raise ValueError("cta_memory_mixed_thread_predicate:" + expression)
                        pure_thread.append((expression, expected_side))
                    else:
                        remaining.append((expression, expected_side))
                lanes = tuple(c for c in product(*thread_ranges) if all(
                    _truth(query.at_axis_values(dict(zip((a.id for a in thread_axes), c))), expression, owner.region_id) == side
                    for expression, side in pure_thread
                ))
                if not lanes:
                    counts.append((access.id, owner.owner_fact_id, 0))
                    continue
                domain = ActorThreadDomain(owner.owner_fact_id, tuple(a.id for a in thread_axes), lanes, tuple(e for e, _ in pure_thread))
                lane = dict(zip(domain.axis_ids, lanes[0]))
                first_query = query.at_axis_values(lane)
                relevant = set()
                for expression in (*access.index_root_ids, *(e for e, _ in remaining)):
                    value = first_query.evaluate(expression, owner.region_id)
                    relevant.update(value.facts)
                    evidence.update(value.facts)
                    relevant.update(index.values.bound_axis_ids((expression,)))
                enclosing = tuple(index.axes[a] for a in access.enclosing_axis_ids)
                # Even address-irrelevant enclosing loops must be proved finite
                # and nonempty. A zero-trip loop contributes no footprint.
                if any(not _axis_range(a) for a in enclosing):
                    counts.append((access.id, owner.owner_fact_id, 0))
                    continue
                serial = tuple(a for a in semantic.axes if a.id in relevant and a.kind in {"serial", "unrolled", "reduction"})
                if any(a.id not in access.enclosing_axis_ids for a in serial):
                    raise ValueError("cta_memory_nonenclosing_serial_dependency:" + access.id)
                serial_ranges = tuple(_axis_range(a) for a in serial)
                if points + len(coordinates) * prod(len(r) for r in serial_ranges) > max_projection_points:
                    raise ValueError("cta_memory_projection_budget")
                emitted = 0
                evidence.update((access.id, access.buffer_id, owner.owner_fact_id, owner.region_id))
                evidence.update(e for e, _ in conditions)
                cache = {}
                for cta in coordinates:
                    for iteration in product(*serial_ranges):
                        points += 1
                        bound = query.at_axis_values({**dict(cta), **lane, **dict(zip((a.id for a in serial), iteration))})
                        if not all(_truth(bound, expression, owner.region_id) == side for expression, side in remaining):
                            continue
                        intervals = _rectangular_intervals(access, operation, bound, domain, cache, "global")
                        shape = buffers[access.buffer_id].shape
                        if len(shape) != len(intervals) or any(type(w) is not int or not 0 <= lo < hi <= w for (lo, hi), w in zip(intervals, shape)):
                            raise ValueError("cta_memory_unknown_or_out_of_bounds_buffer_extent:" + access.id)
                        key = (access.buffer_id, intervals)
                        footprints.setdefault(key, set()).add((cta, access.access_kind, access.id))
                        emitted += 1
                counts.append((access.id, owner.owner_fact_id, emitted))

        by_buffer = {}
        for (buffer_id, rectangle), members in footprints.items():
            writers = {cta for cta, kind, _ in members if kind in {"write", "read_write"}}
            all_ctas = {cta for cta, _, _ in members}
            if writers and len(all_ctas) > 1:
                raise ValueError("cta_memory_cross_cta_equal_rectangle_conflict:" + buffer_id)
            by_buffer.setdefault(buffer_id, []).append(rectangle)
        for rectangles in by_buffer.values():
            reason = _prove_disjoint_rectangles(rectangles, pair_budget)
            if reason:
                raise ValueError("cta_memory_" + reason)
        return result("complete")
    except ValueError as exc:
        return result("unresolved", str(exc))
