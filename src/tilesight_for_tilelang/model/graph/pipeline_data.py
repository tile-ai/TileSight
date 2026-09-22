"""Finite source access instances and happens-before checks for a pipeline.

Buffer identity, actor-local state and bound indices determine conflicts. No
application name, instruction trace or latency is used to invent a dependency.
"""

from collections import defaultdict
from graphlib import TopologicalSorter
from itertools import pairwise, product
from math import prod

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.source.access import (
    PipelineAccessInstance,
    SourcePipelineDataProof,
)
from tilesight_for_tilelang.model.graph.access_frontier import (
    EndpointReachability,
    prove_access_frontier,
)
from tilesight_for_tilelang.model.graph.ordered_async import (
    OrderedAsyncAccessIndex,
    build_ordered_async_relations,
)
from tilesight_for_tilelang.model.queries.access_effects import instance_access_kind
from tilesight_for_tilelang.model.queries.access_images import (
    aligned_divmod_rectangle,
    sparse_strip_rectangles,
)
from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex
from tilesight_for_tilelang.model.values.resolver import WorkloadValueResolver


def _rectangular_intervals(access, operation, query, domain, cache, scope):
    """Prove a dense Cartesian image, not merely an interval bounding box.

    Enumerate only index-relevant spatial axes. A thread role can have a
    constant tile selector without its first lane representing all addresses.
    Sparse/correlated images are outside this initial rectangle proof.
    """
    if len(access.index_root_ids) != len(access.region_shape):
        raise ValueError("access_rank_mismatch")
    fused = aligned_divmod_rectangle(access, operation, query, domain, scope)
    if fused is not None:
        return fused
    intervals, dimension_factors = [], []
    for expression, width in zip(access.index_root_ids, access.region_shape):
        if type(width) is not int or width <= 0:
            raise ValueError("nonpositive_or_unknown_access_width")
        first = query.evaluate(expression, operation.region_id)
        relevant = set(first.facts) & set(query.axes)
        thread_axes = set(() if domain is None else domain.axis_ids)
        key = (
            expression,
            operation.region_id,
            width,
            first.exact,
            tuple(
                sorted((a, v) for a, v in query.axis_values.items() if a in relevant)
            ),
            None if domain is None else domain.actor_id,
        )
        if key in cache:
            interval, varying = cache[key]
            intervals.append(interval)
            dimension_factors.append(varying)
            continue
        factors = []
        if relevant & thread_axes:
            factors.append(
                (
                    "actor_lane",
                    tuple(
                        dict(zip(domain.axis_ids, c))
                        for c in domain.participating_coordinates
                    ),
                )
            )
        for axis_id in sorted(relevant - thread_axes - set(query.axis_values)):
            axis = query.axes[axis_id]
            start = axis.source.details.get("axis_min")
            if (
                type(start) is not int
                or type(axis.extent) is not int
                or axis.extent <= 0
            ):
                raise ValueError("unbound_access_axis")
            factors.append(
                (
                    axis_id,
                    tuple({axis_id: v} for v in range(start, start + axis.extent)),
                )
            )
        if prod(len(values) for _, values in factors) > 4096:
            raise ValueError("access_image_enumeration_limit")
        samples = {}
        for choices in product(*(range(len(values)) for _, values in factors)):
            bindings = {
                a: v
                for choice, (_, values) in zip(choices, factors)
                for a, v in values[choice].items()
            }
            value = query.at_axis_values(bindings).evaluate(
                expression, operation.region_id
            )
            if type(value.exact) is not int:
                raise ValueError("access_index_not_concrete")
            samples[choices] = value.exact
        starts = sorted(set(samples.values()))
        if any(b > a + width for a, b in pairwise(starts)):
            raise ValueError("sparse_access_image")
        varying = set()
        for dimension, (factor, _) in enumerate(factors):
            groups = defaultdict(set)
            for choices, value in samples.items():
                groups[choices[:dimension] + choices[dimension + 1 :]].add(value)
            if any(len(values) > 1 for values in groups.values()):
                varying.add(factor)
        interval = (starts[0], starts[-1] + width)
        cache[key] = (interval, frozenset(varying))
        intervals.append(interval)
        dimension_factors.append(varying)
    if any(
        a & b
        for i, a in enumerate(dimension_factors)
        for b in dimension_factors[i + 1 :]
    ):
        raise ValueError("correlated_multidimensional_access_image")
    if scope in {"local", "register"} and any(
        "actor_lane" in a for a in dimension_factors
    ):
        raise ValueError("per_thread_private_address_versions_required")
    return tuple(intervals)


def _access_rectangles(access, operation, query, domain, cache, scope):
    """Shared exact geometry for synchronization and source data versions."""
    try:
        return (_rectangular_intervals(access, operation, query, domain, cache, scope),)
    except ValueError as exc:
        if str(exc) != "sparse_access_image":
            raise
    return sparse_strip_rectangles(access, operation, query, domain, scope)


def _overlap(a, b):
    if a.interval_pieces or b.interval_pieces:
        raise ValueError("sparse_access_requires_frontier")
    return len(a.intervals) == len(b.intervals) and all(
        x < v and u < y for (x, y), (u, v) in zip(a.intervals, b.intervals)
    )


def _covers(a, b):
    if a.interval_pieces or b.interval_pieces:
        raise ValueError("sparse_access_requires_frontier")
    return len(a.intervals) == len(b.intervals) and all(
        x <= u and v <= y for (x, y), (u, v) in zip(a.intervals, b.intervals)
    )


def _event_reachability(projection):
    """Bit-set transitive closure over endpoints; issue is not completion."""
    predecessors = {}
    for node in projection.instances:
        predecessors[node.id + ".start"] = set()
        predecessors[node.id + ".done"] = {node.id + ".start"}
    for edge in projection.edges:
        predecessors[edge.target_id + ".start"].add(
            edge.source_id + "." + edge.source_endpoint
        )
    order = tuple(TopologicalSorter(predecessors).static_order())
    positions = {name: i for i, name in enumerate(order)}
    ancestors = {}
    for name in order:
        mask = 0
        for predecessor in predecessors[name]:
            mask |= ancestors[predecessor] | (1 << positions[predecessor])
        ancestors[name] = mask

    def precedes(a, b):
        return bool(ancestors[b + ".start"] & (1 << positions[a + ".done"]))

    return precedes


def _prove_dense_access_pairs(result, buffers, precedes):
    """Small geometry fallback; access order never becomes global phase HB."""
    by_buffer = defaultdict(list)
    for access in result:
        by_buffer[access.buffer_id].append(access)
    reads, unresolved = [], []
    private = {"fragment", "scalar_state", "local", "register"}
    read_kinds = {"read", "read_write", "atomic"}
    write_kinds = {"write", "read_write", "atomic"}
    for bid, accesses in by_buffer.items():

        def same_state(a, b, scope=buffers[bid].scope):
            return (
                scope not in private
                or a.actor_id == b.actor_id
                or "actor:generic" in {a.actor_id, b.actor_id}
            )

        writes = [a for a in accesses if a.access_kind in write_kinds]
        for read in (a for a in accesses if a.access_kind in read_kinds):
            candidates = [
                w
                for w in writes
                if w.instance_id != read.instance_id
                and same_state(w, read)
                and _overlap(w, read)
                and precedes(w, read)
            ]
            covering = [w for w in candidates if _covers(w, read)]
            # Retain partially overwritten predecessors: an old whole-tile
            # initialization plus a new slice are both data-version sources.
            latest = [
                w
                for w in candidates
                if not any(
                    w.instance_id != other.instance_id
                    and _covers(other, w)
                    and precedes(w, other)
                    for other in candidates
                )
            ]
            if not covering and not read.entry_version:
                unresolved.append(
                    f"read_version_unresolved:{read.instance_id}:{read.access_id}"
                )
            versions = {w.instance_id for w in latest}
            if not covering:
                versions.add("external_entry" if read.entry_version else "unresolved")
            reads.append((read.instance_id, read.access_id, tuple(sorted(versions))))
        for i, a in enumerate(accesses):
            for b in accesses[i + 1 :]:
                if (
                    a.instance_id == b.instance_id
                    or not same_state(a, b)
                    or (
                        a.access_kind not in write_kinds
                        and b.access_kind not in write_kinds
                    )
                    or not _overlap(a, b)
                ):
                    continue
                if not (precedes(a, b) or precedes(b, a)):
                    unresolved.append(
                        f"unordered_access_conflict:{a.instance_id}:{a.access_id}:"
                        f"{b.instance_id}:{b.access_id}"
                    )
    return tuple(reads), tuple(unresolved)


def prove_source_pipeline_data(source_dag, synchronization, projection, coverage):
    """Check actual access instances, including same-phase cross-iteration use.

    A complete result requires ordered conflicts and a covering entry/previous
    write for every read. It does not add stronger static completion edges.
    """
    semantic = source_dag.bundle.semantic
    if (
        projection.semantic_digest != content_digest(semantic)
        or projection.schedule_digest != content_digest(source_dag.graph)
        or projection.synchronization_digest != content_digest(synchronization)
        or synchronization.semantic_digest != projection.semantic_digest
        or synchronization.bound_schedule_digest != projection.schedule_digest
    ):
        raise ValueError("access proof source identity mismatch")
    index = SourceSemanticIndex(semantic)
    operations = {o.id: o for o in semantic.operations}
    buffers = {b.id: b for b in semantic.buffers}
    domains = {d.actor_id: d for d in synchronization.actor_domains}
    resolver = (
        index.quantity_resolver or WorkloadValueResolver(semantic)
    ).at_axis_values(dict(synchronization.cta_coordinates))
    from tilesight_for_tilelang.model.values.finite_state import finite_state_queries

    state_query = finite_state_queries(resolver, synchronization)
    result = []
    unresolved = []
    interval_cache = {}
    for instance in projection.instances:
        operation = operations.get(instance.source_fact_id)
        if operation is None or not instance.workload_owner:
            continue
        coordinates = dict(instance.iteration_coordinates)
        domain = domains.get(instance.actor_id)
        if domain:
            coordinates.update(
                zip(domain.axis_ids, domain.participating_coordinates[0])
            )
        query = state_query(instance.id, resolver.at_axis_values(coordinates))
        for aid in operation.access_ids:
            access = index.accesses[aid]
            buffer = buffers[access.buffer_id]
            if buffer.scope == "barrier":
                continue
            try:
                access_kind = instance_access_kind(access, operation, query)
                rectangles = _access_rectangles(
                    access, operation, query, domain, interval_cache, buffer.scope
                )
            except ValueError as exc:
                unresolved.append(
                    f"access_interval_unresolved:{instance.id}:{aid}:{exc}"
                )
            else:
                result.append(
                    PipelineAccessInstance(
                        instance.id,
                        instance.source_phase_id,
                        aid,
                        access.buffer_id,
                        instance.actor_id,
                        access_kind,
                        rectangles[0] if len(rectangles) == 1 else (),
                        buffer.scope == "global" and buffer.role == "input",
                        interval_pieces=rectangles if len(rectangles) > 1 else (),
                    )
                )
    relations, reads = (), []
    try:
        reachability = EndpointReachability(projection)
        relations = build_ordered_async_relations(
            semantic,
            synchronization,
            projection,
            result,
            issue_precedes=reachability.issue_precedes,
        )
        ordered = OrderedAsyncAccessIndex(relations)
        by_buffer = defaultdict(list)
        for access in result:
            by_buffer[access.buffer_id].append(access)
        # Partition by actual storage identity, not operation/application family.
        # A small unsupported buffer does not force all large exact rectangles
        # back into dense comparisons. Bound even the dense read-version work.
        dense_budget = 20_000_000
        for accesses in by_buffer.values():
            dense_work = len(accesses) ** 2 * (
                1
                + sum(
                    a.access_kind in {"write", "read_write", "atomic"} for a in accesses
                )
            )
            frontier = prove_access_frontier(
                projection,
                accesses,
                buffers,
                access_precedes=ordered.precedes,
                reachability=reachability,
            )
            if frontier.applicable:
                reads.extend(frontier.read_versions)
                unresolved.extend(frontier.unresolved)
            elif (
                len(accesses) <= 256
                and not any(a.interval_pieces for a in accesses)
                and dense_work <= dense_budget
                and "budget" not in frontier.reason
            ):

                def access_precedes(before, after):
                    return reachability.precedes(
                        before.instance_id, after.instance_id
                    ) or ordered.precedes(before, after)

                versions, conflicts = _prove_dense_access_pairs(
                    accesses, buffers, access_precedes
                )
                dense_budget -= dense_work
                reads.extend(versions)
                unresolved.extend(conflicts)
            else:
                unresolved.append(f"access_frontier_unsupported:{frontier.reason}")
    except ValueError as exc:
        unresolved.append(f"access_order_unresolved:{exc}")
    phase_dispositions = {c.phase_id: c.disposition for c in coverage}
    dispositions = []
    for edge in source_dag.graph.dependencies:
        source = phase_dispositions[edge.source_phase_id]
        target = phase_dispositions[edge.target_phase_id]
        if source in {"zero_trip_body", "constant_inactive", "contextual_inactive"} or target in {
            "zero_trip_body",
            "constant_inactive",
            "contextual_inactive",
        }:
            reason = "inactive_instance_requirement"
        elif "requires_zero_work_metadata" in {source, target}:
            reason = "bound_metadata_query_requirement"
        else:
            reason = "checked_by_actual_access_instances"
        dispositions.append((edge.id, reason))
    return SourcePipelineDataProof(
        tuple(result),
        tuple(reads),
        tuple(dispositions),
        tuple(sorted(set(unresolved))),
        "incomplete" if unresolved else "complete",
        content_digest(projection),
        ordered_async_relations=relations,
    )
