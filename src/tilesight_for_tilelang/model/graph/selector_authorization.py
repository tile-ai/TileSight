"""Finite authorization of the narrow two-actor static selector projection.

This is a proof gate, not a scheduler or cost model. It never repairs missing
dependencies, manufactures accesses, or treats a complete sync plan as data HB.
"""
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.model.graph.periodic_grouping import (
    assess_selector_groups, joint_selector_candidates,
)
from tilesight_for_tilelang.model.graph.partition import infer_warp_specialized_partitions
from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex


def authorize_joint_selectors(source, *, parameter_bindings=None,
                              buffer_shape_overrides=None, scalar_buffer_values=None):
    from tilesight_for_tilelang.model.graph.synchronization import (
        build_source_synchronization_plan, periodic_source_context_digest,
    )
    from tilesight_for_tilelang.model.graph.pipeline import (
        project_source_event_phases, complete_source_phase_instances,
    )
    from tilesight_for_tilelang.model.graph.pipeline_data import prove_source_pipeline_data

    semantic = source.bundle.semantic
    grouping = assess_selector_groups(semantic)
    if grouping.rejected:
        raise ValueError("selector_authorization_rejected:" + repr(grouping.rejected))
    if not grouping.groups:
        return None
    pairs = joint_selector_candidates(semantic, grouping)
    if {g.loop_id for pair in pairs for g in pair} != {g.loop_id for g in grouping.groups}:
        raise ValueError("selector_joint_partner_unproved")
    expected = {tuple(g.loop_id for g in pair) for pair in pairs}
    actual = {a.semantic_loop_ids for a in source.graph.periodic_annotations
              if len(a.semantic_loop_ids) > 1}
    if expected != actual:
        raise ValueError("selector_joint_annotation_mismatch")
    index = SourceSemanticIndex(semantic)
    block_axes = {a.id for a in semantic.axes if a.kind == "block_binding"}
    if any(index.values.bound_axis_ids((c.condition_expr_id,)) & block_axes
           for c in semantic.controls if c.condition_expr_id):
        raise ValueError("selector_nonuniform_cta_condition")
    sync = build_source_synchronization_plan(source, parameter_bindings=parameter_bindings,
                                             scalar_buffer_values=scalar_buffer_values)
    if not sync.finite_expansion_complete or sync.synchronization_status != "complete" or sync.unresolved:
        raise ValueError("selector_finite_synchronization_unproved:" + repr(sync.unresolved))
    projection, coverage = complete_source_phase_instances(
        source, sync, project_source_event_phases(source, sync))
    data = prove_source_pipeline_data(source, sync, projection, coverage)
    if data.status != "complete" or data.unresolved:
        raise ValueError("selector_finite_data_unproved:" + repr(data.unresolved))
    events = {e.event_id: e for e in sync.events}
    instances = {i.id: i for i in projection.instances}
    roles = {p.actor_key: p.role for p in infer_warp_specialized_partitions(semantic)}
    all_links = []
    for pair in pairs:
        producer = next(g for g in pair if roles[g.actor_key] == "producer")
        consumer = next(g for g in pair if roles[g.actor_key] == "consumer")
        groups = {g.actor_key: g for g in pair}
        p = producer.members[0]
        stages, iterations = p.stages, p.periodic_iterations
        axes = {g.actor_key: index.loops[g.loop_id].axis_id for g in pair}
        families = set.intersection(*({bid for proof in g.members
                                      for bid in proof.slot_family_buffer_ids} for g in pair))

        def coordinate(item):
            group = groups.get(item.actor_id)
            if group is None:
                raise ValueError("selector_unrelated_actor_in_generation")
            bindings = dict(item.iteration_coordinates)
            value = bindings.get(axes[item.actor_id])
            if type(value) is not int or not 0 <= value < iterations:
                raise ValueError("selector_iteration_coordinate_unproved")
            slot = (group.initial + value) % stages
            if bindings.get(group.members[0].candidate_axis_id) != slot:
                raise ValueError("selector_slot_coordinate_unproved")
            return value

        published, reused, bootstrapped = set(), set(), set()
        completion_events = set()
        for generation in sync.generations:
            waiters = [events[e] for e in generation.waiting_event_ids
                       if events[e].actor_id in groups]
            if not waiters:
                continue  # A final release need not have an out-of-range successor.
            predecessors = [events[e] for e in (*generation.arrival_event_ids,
                                                 *generation.async_completion_event_ids)]
            for wait in waiters:
                target = coordinate(wait)
                if generation.slot != (producer.initial + target) % stages:
                    raise ValueError("selector_barrier_slot_mismatch")
                if generation.bootstrap_source_ids:
                    if (wait.actor_id != producer.actor_key or target >= stages or predecessors):
                        raise ValueError("selector_bootstrap_window_mismatch")
                    bootstrapped.add(target)
                    continue
                if not predecessors:
                    raise ValueError("selector_generation_predecessor_missing")
                for before in predecessors:
                    origin = coordinate(before)
                    if before.actor_id == producer.actor_key and wait.actor_id == consumer.actor_key:
                        if origin != target:
                            raise ValueError("selector_publish_iteration_mismatch")
                        published.add(target)
                        completion_events.update(generation.async_completion_event_ids)
                    elif before.actor_id == consumer.actor_key and wait.actor_id == producer.actor_key:
                        if origin + stages != target:
                            raise ValueError("selector_reuse_iteration_mismatch")
                        reused.add(target)
                    else:
                        raise ValueError("selector_generation_actor_mismatch")
        if (published != set(range(iterations))
                or reused != set(range(stages, iterations))
                or bootstrapped != set(range(min(stages, iterations)))):
            raise ValueError("selector_finite_slot_coverage_missing")

        links = set()
        read_rounds = {bid: set() for bid in families}
        for read_id, access_id, versions in data.read_versions:
            access = index.accesses[access_id]
            if access.buffer_id not in families:
                continue
            read = instances[read_id]
            if read.actor_id != consumer.actor_key:
                raise ValueError("selector_shared_read_actor_mismatch")
            iteration = coordinate(read)
            read_rounds[access.buffer_id].add(iteration)
            if not versions:
                raise ValueError("selector_shared_read_version_missing")
            for write_id in versions:
                write = instances.get(write_id)
                if write is None or write.actor_id != producer.actor_key or coordinate(write) != iteration:
                    raise ValueError("selector_shared_version_iteration_mismatch")
                if not completion_events.intersection(write.source_event_ids):
                    raise ValueError("selector_shared_write_publication_missing")
                edge = (write.source_phase_id, read.source_phase_id)
                if not any((d.source_phase_id, d.target_phase_id) == edge
                           and d.kind == "read_after_write" and d.iteration_distance == 0
                           for d in source.graph.dependencies):
                    raise ValueError("selector_static_raw_edge_missing")
                if not any(access.buffer_id in b.semantic_buffer_ids
                           and edge[0] in b.producer_phase_ids and edge[1] in b.consumer_phase_ids
                           and b.capacity in (None, stages) for b in source.graph.pipeline_buffers):
                    raise ValueError("selector_static_reuse_token_missing")
                links.add((access.buffer_id, *edge))
        if any(rounds != set(range(iterations)) for rounds in read_rounds.values()):
            raise ValueError("selector_shared_iteration_coverage_missing")
        all_links.extend(sorted(links))
    return {
        "source_context_digest": periodic_source_context_digest(source, parameter_bindings,
            buffer_shape_overrides, scalar_buffer_values),
        "synchronization_digest": content_digest(sync), "data_proof_digest": content_digest(data),
        "projection_digest": content_digest(projection), "static_links": tuple(all_links),
        "finite_instance_count": len(projection.instances), "generation_count": len(sync.generations),
    }
