"""Projection gate tests; finite interpreter/data proof tested independently.

Stub only the preceding proof chain here, so counterexamples isolate which
finite witness facts the static authorization actually consumes. Real unmocked
public CPU profiles are recorded separately in the validation artifacts.
"""
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from tests.test_cache_projection_contracts import _real_gemm_bundle
from tilesight_for_tilelang.model.analysis import SourceDAG, assess_source_dag, assess_periodic_readiness
from tilesight_for_tilelang.model.graph.periodic_grouping import assess_selector_groups
from tilesight_for_tilelang.model.graph import selector_authorization as gate


def witness(monkeypatch):
    from tilesight_for_tilelang.model.graph import synchronization, pipeline, pipeline_data
    bundle = _real_gemm_bundle()
    source = SourceDAG(bundle, assess_source_dag(bundle), assess_periodic_readiness(bundle), None, None)
    producer, consumer = assess_selector_groups(bundle.semantic).groups
    loops = {l.id:l for l in bundle.semantic.loops}
    count, stages = producer.members[0].periodic_iterations, producer.members[0].stages
    events, instances, generations, versions = [], [], [], []
    def event(name, group, i):
        value = NS(event_id=name, actor_id=group.actor_key,
            iteration_coordinates=((loops[group.loop_id].axis_id,i), (group.members[0].candidate_axis_id,i%stages)))
        events.append(value)
        return value
    def generation(i, arrivals=(), completions=(), waits=(), bootstrap=()):
        generations.append(NS(slot=i%stages, arrival_event_ids=tuple(arrivals),
            async_completion_event_ids=tuple(completions), waiting_event_ids=tuple(waits),
            bootstrap_source_ids=tuple(bootstrap)))
    buffers = bundle.resolved_schedule.pipeline_buffers
    accesses = {a.id:a for a in bundle.semantic.accesses}
    for i in range(count):
        completion = []
        read = event(f"read:{i}",consumer,i)
        instances.append(NS(id=read.event_id, actor_id=read.actor_id,
            iteration_coordinates=read.iteration_coordinates, source_event_ids=(),
            source_phase_id=buffers[0].consumer_phase_ids[0]))
        for j, buffer in enumerate(buffers):
            write = event(f"write:{j}:{i}",producer,i)
            done = write.event_id + ".completion"
            events.append(NS(**{**vars(write), "event_id":done}))
            completion.append(done)
            instances.append(NS(id=write.event_id, actor_id=write.actor_id,
                iteration_coordinates=write.iteration_coordinates, source_event_ids=(done,),
                source_phase_id=buffer.producer_phase_ids[0]))
            aid = next(aid for aid in buffer.evidence_ids if aid in accesses and accesses[aid].access_kind == "read")
            versions.append((read.event_id,aid,(write.event_id,)))
        generation(i, completions=completion, waits=(read.event_id,))
        wait = event(f"reusewait:{i}",producer,i)
        if i < stages:
            generation(i, waits=(wait.event_id,), bootstrap=("init",))
        else:
            arrival = event(f"free:{i-stages}",consumer,i-stages)
            generation(i, arrivals=(arrival.event_id,), waits=(wait.event_id,))
    sync = NS(finite_expansion_complete=True, synchronization_status="complete", unresolved=(),
              events=events, generations=generations)
    projection = NS(instances=instances)
    data = NS(status="complete", unresolved=(), read_versions=versions)
    monkeypatch.setattr(synchronization,"build_source_synchronization_plan",lambda *a,**k:sync)
    monkeypatch.setattr(pipeline,"project_source_event_phases",lambda *a:projection)
    monkeypatch.setattr(pipeline,"complete_source_phase_instances",lambda *a:(projection,()))
    monkeypatch.setattr(pipeline_data,"prove_source_pipeline_data",lambda *a:data)
    monkeypatch.setattr(gate,"content_digest",lambda x:"isolated-gate-test")
    return source, sync, data


def test_every_finite_round_and_tail_is_authorized(monkeypatch):
    source, _, _ = witness(monkeypatch)
    result = gate.authorize_joint_selectors(source)
    assert len(result["static_links"]) == 2


@pytest.mark.parametrize("failure,reason", [
    ("sync", "finite_synchronization"), ("data", "finite_data"),
    ("slot", "barrier_slot"), ("bootstrap", "predecessor_missing"),
    ("reuse", "reuse_iteration"), ("publish", "publish_iteration"),
    ("raw", "static_raw"), ("token", "static_reuse_token"),
    ("version", "shared_version_iteration"),
])
def test_incomplete_or_incompatible_witness_never_authorizes_static_success(monkeypatch, failure, reason):
    source, sync, data = witness(monkeypatch)
    if failure == "sync": sync.synchronization_status = "incomplete"
    elif failure == "data": data.status = "incomplete"
    elif failure == "slot": sync.generations[0].slot = 2
    elif failure == "bootstrap": sync.generations[1].bootstrap_source_ids = ()
    elif failure in {"reuse", "publish"}:
        event = next(e for e in sync.events if e.event_id == ("free:0" if failure == "reuse" else "write:0:0.completion"))
        # Whole-stage shift preserves the slot but not the iteration relation.
        event.iteration_coordinates = ((event.iteration_coordinates[0][0],3),event.iteration_coordinates[1])
    elif failure == "version":
        rid,aid,_ = data.read_versions[0]
        data.read_versions[0] = (rid,aid,("external_entry",))
    else:
        graph = source.graph
        graph = replace(graph, dependencies=tuple(d for d in graph.dependencies if d.kind != "read_after_write")) if failure == "raw" else replace(graph,pipeline_buffers=())
        source = replace(source,bundle=replace(source.bundle,resolved_schedule=graph))
    with pytest.raises(ValueError, match=reason):
        gate.authorize_joint_selectors(source)
