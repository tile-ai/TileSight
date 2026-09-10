"""Endpoint-preserving source pipeline bridge to the pinned official scheduler.

No cost arithmetic lives here. Callers supply Timing from the cost boundary (or
explicitly labelled synthetic Timing in contract tests). Finite scheduling uses
the official helper, not an adapter copy of its numerical algorithm.
"""

import itertools
from collections import defaultdict
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from types import SimpleNamespace

from ...contracts import content_digest
from .capabilities import EXPECTED_TILESIGHT_REVISION


@dataclass(frozen=True)
class FinitePipelineSchedule:
    makespan_s: float
    anchor_times_s: tuple[tuple[str, float], ...]
    resource_orders: tuple[tuple[str, tuple[str, ...]], ...]
    inserted_boundary_resource_users: tuple[tuple[str, str], ...]
    tie_choices: tuple[tuple[str, ...], ...]
    event_count: int
    constraint_count: int
    scope: str = "constructive finite extension of a searched periodic witness"


def assemble_source_pipeline_dags(loaded, projection, periodic, timings):
    """One real workload per instance; synthetic sync endpoints remain zero."""
    scheduler = loaded.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    if periodic.projection_digest != content_digest(projection):
        raise ValueError("backend periodic projection identity mismatch")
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
    by_id = {p.name: p for p in phases}
    finite = scheduler.PeriodicDAG(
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
    loaded, finite_dag, template_dag, periodic, witness, completion_anchors=()
):
    """Query full finite completion and explicit zero-work completion joins.

    An anchor is (label, actual instance IDs). Its meaning is provided by source
    analysis; this bridge does not claim that an arbitrary node is iteration 0.
    """
    if loaded.revision != EXPECTED_TILESIGHT_REVISION:
        raise ValueError("finite helper requires the pinned TileSight contract")
    scheduler = loaded.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    native = loaded.modules["tilesight.tilesight_new_api.native_executor"]
    orders, inserted, ties = extend_periodic_resource_orders(
        finite_dag, template_dag, periodic, witness
    )
    finite_witness = SimpleNamespace(resource_orders=dict(orders), ii=witness.ii)
    phases = list(finite_dag.phases)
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
    )
