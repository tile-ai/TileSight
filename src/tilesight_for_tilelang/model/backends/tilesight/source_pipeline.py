"""Endpoint-preserving source pipeline bridge to the pinned official scheduler.

No cost arithmetic lives here. Callers supply Timing from the cost boundary (or
explicitly labelled synthetic Timing in contract tests). Finite scheduling uses
the official helper, not an adapter copy of its numerical algorithm.
"""

import itertools
from collections import defaultdict
from graphlib import CycleError, TopologicalSorter
from types import SimpleNamespace

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.results.finite_pipeline import (
    FinitePipelineSchedule,
)
from tilesight_for_tilelang.model.backends.tilesight.capabilities import (
    EXPECTED_TILESIGHT_REVISION,
)


def assemble_finite_source_pipeline_dag(loaded, projection, timings):
    """Assemble actual finite instances without requiring a periodic proof.

    Coordinates (including nested axes) remain source identities. One real
    workload belongs to each owner instance; synchronization endpoints are zero.
    """
    scheduler = loaded.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    ids = {n.id for n in projection.instances}
    if len(ids) != len(projection.instances):
        raise ValueError("finite pipeline instance IDs must be unique")
    for edge in projection.edges:
        if edge.source_id not in ids or edge.target_id not in ids:
            raise ValueError(
                "finite pipeline dependency references an unknown instance"
            )
        if edge.source_endpoint not in {"start", "done"}:
            raise ValueError("unsupported finite pipeline source endpoint")
    required = {n.id for n in projection.instances if n.workload_owner}
    if set(timings) != required:
        raise ValueError("pipeline Timing keys must equal all workload instances")
    phases = []
    for node in projection.instances:
        timing = timings.get(node.id)
        phases.append(
            scheduler.Phase(
                node.id,
                0.0 if timing is None else timing.latency,
                ()
                if timing is None
                else tuple(
                    scheduler.ResourceUse(r.resource, r.service_time, r.offset)
                    for r in timing.resources
                    if r.service_time > 0
                ),
            )
        )
    if not phases:
        phases.append(scheduler.Phase("__source_zero_work_completion__", 0.0))
    return scheduler.PeriodicDAG(
        tuple(phases),
        tuple(
            scheduler.Dependency(
                e.source_id,
                e.target_id,
                0,
                0.0 if e.source_endpoint == "start" else None,
                e.reason,
            )
            for e in projection.edges
        ),
    )


def assemble_source_pipeline_dags(loaded, projection, periodic, timings):
    """Share finite Work/Timing conversion with the existing periodic bridge."""
    scheduler = loaded.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    if periodic.projection_digest != content_digest(projection):
        raise ValueError("backend periodic projection identity mismatch")
    finite = assemble_finite_source_pipeline_dag(loaded, projection, timings)
    by_id = {p.name: p for p in finite.phases}
    folded = tuple(
        scheduler.Phase(
            n.id,
            by_id[n.representative_instance_id].latency,
            by_id[n.representative_instance_id].resources,
        )
        for n in periodic.nodes
    )
    by_folded = {p.name: p for p in folded}
    for instance, node, _ in periodic.instance_mapping:
        if (by_id[instance].latency, by_id[instance].resources) != (
            by_folded[node].latency,
            by_folded[node].resources,
        ):
            raise ValueError("nonuniform_cost_in_periodic_instance_class")
    template = scheduler.PeriodicDAG(
        folded,
        tuple(
            scheduler.Dependency(
                e.source_id,
                e.target_id,
                e.iteration_distance,
                0.0 if e.source_endpoint == "start" else None,
                e.reason,
            )
            for e in periodic.edges
        ),
    )
    return finite, template


def finite_source_resource_orders(finite_dag):
    """Project a stable source-topological candidate onto every resource.

    Ready nodes use phase declaration order as the deterministic tie breaker.
    This chooses one legal candidate; it performs no periodic or optimal search.
    All source dependencies remain in the DAG with their original endpoints.
    """
    rank = {p.name: i for i, p in enumerate(finite_dag.phases)}
    if len(rank) != len(finite_dag.phases):
        raise ValueError("finite pipeline phase names must be unique")
    if finite_dag.token_buffers or any(p.iteration_offset for p in finite_dag.phases):
        raise ValueError(
            "finite pipeline requires actual instances, not periodic tokens or offsets"
        )
    predecessors = {name: set() for name in rank}
    users = defaultdict(set)
    for phase in finite_dag.phases:
        for use in phase.resources:
            users[use.resource].add(phase.name)
    for edge in finite_dag.dependencies:
        if edge.iteration_distance != 0:
            raise ValueError("finite pipeline must use actual distance-zero instances")
        if edge.source not in rank or edge.target not in rank:
            raise ValueError(
                "finite pipeline dependency references an unknown instance"
            )
        predecessors[edge.target].add(edge.source)
    sorter = TopologicalSorter(predecessors)
    try:
        sorter.prepare()
    except CycleError as exc:
        raise ValueError(
            "finite source dependencies have no acyclic resource candidate"
        ) from exc
    order, ties = [], []
    while sorter.is_active():
        ready = tuple(sorted(sorter.get_ready(), key=rank.__getitem__))
        if len(ready) > 1:
            ties.append(ready)
        order.extend(ready)
        sorter.done(*ready)
    orders = tuple(
        (resource, tuple(name for name in order if name in names))
        for resource, names in sorted(users.items())
    )
    return orders, tuple(ties)


def extend_periodic_resource_orders(finite_dag, template_dag, periodic, witness):
    """Crop, reconnect and insert boundary-only users without inventing causality.

    The extension chooses resource order, not data dependency. The complete
    finite source edges stay unchanged. A contradictory order is rejected.
    """
    template_map = {p.name: p for p in template_dag.phases}
    mapping = {
        instance: (node, window) for instance, node, window in periodic.instance_mapping
    }
    users = defaultdict(set)
    for phase in finite_dag.phases:
        for use in phase.resources:
            users[use.resource].add(phase.name)
    predecessors = {p.name: set() for p in finite_dag.phases}
    for edge in finite_dag.dependencies:
        if edge.iteration_distance != 0:
            raise ValueError("finite pipeline must use actual distance-zero instances")
        predecessors[edge.target].add(edge.source)
    inserted = []
    for resource, actual_users in sorted(users.items()):
        rank = {
            name: i for i, name in enumerate(witness.resource_orders.get(resource, ()))
        }
        expected = {
            p.name
            for p in template_dag.phases
            if any(u.resource == resource for u in p.resources)
        }
        if set(rank) != expected or len(rank) != len(
            witness.resource_orders.get(resource, ())
        ):
            raise ValueError("periodic witness does not cover all resource users")
        repeated = []
        for instance in actual_users:
            if instance not in mapping:
                inserted.append((resource, instance))
                continue
            node, window = mapping[instance]
            if node not in rank:
                raise ValueError("finite resource use differs from periodic template")
            repeated.append(
                ((window - template_map[node].iteration_offset, rank[node]), instance)
            )
        ordered = [name for _, name in sorted(repeated)]
        # Adjacent *surviving* users: no gaps left by finite window clipping.
        for before, after in itertools.pairwise(ordered):
            predecessors[after].add(before)
    sorter = TopologicalSorter(predecessors)
    try:
        sorter.prepare()
    except CycleError as exc:
        raise ValueError(
            "periodic witness has no acyclic finite resource extension"
        ) from exc
    order, ties = [], []
    while sorter.is_active():
        ready = tuple(sorted(sorter.get_ready()))
        if len(ready) > 1:
            ties.append(ready)
        order.extend(ready)
        sorter.done(*ready)
    orders = tuple(
        (resource, tuple(name for name in order if name in names))
        for resource, names in sorted(users.items())
    )
    if any(
        len(names) != len(users[resource]) or set(names) != users[resource]
        for resource, names in orders
    ):
        raise ValueError("finite resource order lost or duplicated a user")
    return orders, tuple(sorted(inserted)), tuple(ties)


def schedule_finite_source_pipeline(
    loaded, finite_dag, template_dag, periodic, witness, completion_anchors=(),
    *, ordered_async_relations=(),
):
    """Query full finite completion and explicit zero-work completion joins.

    An anchor is (label, actual instance IDs). Its meaning is provided by source
    analysis; this bridge does not claim that an arbitrary node is iteration 0.
    """
    if loaded.revision != EXPECTED_TILESIGHT_REVISION:
        raise ValueError("finite helper requires the pinned TileSight contract")
    orders, inserted, ties = extend_periodic_resource_orders(
        finite_dag, template_dag, periodic, witness
    )
    finite_witness = SimpleNamespace(resource_orders=dict(orders), ii=witness.ii)
    return _schedule_finite_dag(
        loaded, finite_dag, finite_witness, orders, inserted, ties, completion_anchors,
        ordered_async_relations=ordered_async_relations,
    )


def schedule_finite_source_order_candidate(
    loaded, finite_dag, completion_anchors=(), *, ordered_async_relations=(),
):
    """Evaluate one finite source-order candidate using the pinned official helper.

    No II is supplied and no search completeness or optimality is claimed.
    Source dependencies and chosen resource orders fully determine this result.
    """
    if loaded.revision != EXPECTED_TILESIGHT_REVISION:
        raise ValueError("finite helper requires the pinned TileSight contract")
    orders, ties = finite_source_resource_orders(finite_dag)
    return _schedule_finite_dag(
        loaded,
        finite_dag,
        SimpleNamespace(resource_orders=dict(orders)),
        orders,
        (),
        ties,
        completion_anchors,
        scope="finite source-order candidate; II not provided; search_complete=false",
        ordered_async_relations=ordered_async_relations,
    )


def validate_ordered_async_resource_orders(finite_dag, orders, relations):
    """Consume access-only obligations in the final official Tensor order.

    No source completion edge or timing is added. Different warpgroups may
    interleave freely as long as each proved accumulator chain retains order.
    """
    if not relations:
        return None
    from tilesight_for_tilelang.model.graph.ordered_async import OrderedAsyncAccessIndex

    OrderedAsyncAccessIndex(relations)  # Reject malformed, cyclic or multiply owned chains.
    phases = {phase.name: phase for phase in finite_dag.phases}
    resource_orders = dict(orders)
    tensor_order = tuple(resource_orders.get("tensor", ()))
    tensor_users = {
        phase.name for phase in finite_dag.phases
        if any(use.resource == "tensor" and use.service_time > 0 for use in phase.resources)
    }
    if len(tensor_order) != len(tensor_users) or set(tensor_order) != tensor_users:
        raise ValueError("ordered async contract requires complete Tensor resource order")
    rank = {name: i for i, name in enumerate(tensor_order)}
    checks = []
    for relation in relations:
        before, after = relation.source_instance_id, relation.target_instance_id
        if (before not in rank or after not in rank
                or phases[before].iteration_offset or phases[after].iteration_offset):
            raise ValueError("ordered async access lacks a finite Tensor resource binding")
        if rank[before] >= rank[after]:
            raise ValueError("finite Tensor resource order reverses ordered async access")
        checks.append((before, relation.source_access_id, after, relation.target_access_id,
                       "tensor", rank[before], rank[after]))
    return {
        "status": "consumed",
        "relations_digest": content_digest(tuple(relations)),
        "resource_orders_digest": content_digest(tuple(orders)),
        "checked_count": len(checks),
        "checked_relations_digest": content_digest(tuple(checks)),
        "resource": "tensor",
        "scope": "registered access order only; no completion-to-issue edge or cost added",
    }


def _schedule_finite_dag(
    loaded,
    finite_dag,
    finite_witness,
    orders,
    inserted,
    ties,
    completion_anchors,
    *,
    scope=None,
    ordered_async_relations=(),
):
    """Common official finite query and zero-work completion joins."""
    scheduler = loaded.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    native = loaded.modules["tilesight.tilesight_new_api.native_executor"]
    consumption = validate_ordered_async_resource_orders(
        finite_dag, orders, ordered_async_relations)
    phases = list(finite_dag.phases)
    if (len(phases) == 1 and phases[0].name == "__source_zero_work_completion__"
            and phases[0].latency == 0 and not phases[0].resources):
        scope = (scope or "finite source candidate") + "; empty proved source represented by zero-work completion boundary"
    if not phases:
        if finite_dag.dependencies or finite_dag.token_buffers or completion_anchors:
            raise ValueError("empty finite pipeline has nonempty constraints")
        # A proved empty source has no active work or synchronization. This
        # explicit zero-work boundary is not a semantic operation.
        phases.append(scheduler.Phase("__source_zero_work_completion__", 0.0))
        scope = (scope or "finite source candidate") + "; empty proved source represented by zero-work completion boundary"
    edges = list(finite_dag.dependencies)
    known = {p.name for p in phases}
    anchors = []
    for label, instances in completion_anchors:
        if not instances or not set(instances) <= known or label in known:
            raise ValueError("invalid finite completion anchor")
        phases.append(scheduler.Phase(label, 0.0))
        edges.extend(scheduler.Dependency(instance, label) for instance in instances)
        known.add(label)
        anchors.append(label)
    dag = scheduler.PeriodicDAG(tuple(phases), tuple(edges))
    result = native._finite_periodic_boundary(dag, 1, finite_witness, phases[0].name)
    times = tuple(
        (
            anchor,
            native._finite_periodic_boundary(dag, 1, finite_witness, anchor).warmup_s,
        )
        for anchor in anchors
    )
    return FinitePipelineSchedule(
        result.makespan_s,
        times,
        orders,
        inserted,
        ties,
        result.event_count,
        result.constraint_count,
        ordered_async_consumption=consumption,
        **({} if scope is None else {"scope": scope}),
    )
