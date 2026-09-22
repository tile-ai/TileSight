"""One source prefix, one Work owner, independent role continuations."""

from dataclasses import replace

import pytest

from tests.test_source_synchronization import ProtocolFixture
from tilesight_for_tilelang.contracts.schema import ResolvedPhase, SemanticAxisFact
from tilesight_for_tilelang.model.graph.actor_execution import generic_prelude_regions
from tilesight_for_tilelang.model.graph.partition import infer_warp_specialized_partitions
from tilesight_for_tilelang.model.graph.pipeline import complete_source_phase_instances, project_source_event_phases
from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan


def prefix_source(*, transfer=False, wait_in_prefix=False, parity=0, loops=None):
    """Typed semantic fixture; names deliberately carry no protocol meaning."""
    f = ProtocolFixture()
    if transfer:
        f.barrier(384)
        f.append(0, "a", "tl.tileop.tma_copy", operation=True)
        f.append(0, "b", "tirx.ptx_arrive_barrier", ("handle",))
        if wait_in_prefix:
            f.append(0, "c", "tl.mbarrier_wait_parity", ("handle", f.literal(0)))
        for actor in (1, 2):
            f.append(actor, "wait" + str(actor), "tl.mbarrier_wait_parity", ("handle", f.literal(parity)))
        names = ("a", "b", "c") if wait_in_prefix else ("a", "b")
    else:
        f.append(0, "a", None, operation=True)
        f.append(0, "b", None, operation=True)
        names = ("a", "b")
    ids = tuple("r:" + n for n in names)
    f.regions = [replace(r, parent_id="threads") if r.id in ids else
                 replace(r, child_ids=tuple(c for c in r.child_ids if c not in ids))
                 if r.id == "side0" else
                 replace(r, child_ids=(*ids, *r.child_ids)) if r.id == "threads" else r
                 for r in f.regions]
    source = f.source_dag()
    source.graph = replace(source.graph, phases=tuple(
        ResolvedPhase("phase:" + n, "actor:generic", ("r:" + n,), candidate_action_ids=("action:" + n,))
        for n in names) + source.graph.phases)
    if loops is not None:
        sem = source.bundle.semantic
        region = next(r for r in sem.regions if r.id == "r:b")
        axes, wrappers = [], []
        for i, count in enumerate(loops):
            rid = "repeat" + str(i)
            axis = SemanticAxisFact(rid, rid, replace(region.source, details={"axis_min": 0}),
                                    region.occurrence_ids, rid, count, "serial")
            axes.append(axis)
            wrappers.append(replace(region, id=rid, stable_id=rid, kind="loop", operation_id=None,
                parent_id="threads" if i == 0 else "repeat" + str(i - 1), loop_axis_id=rid,
                child_ids=("r:b" if i + 1 == len(loops) else "repeat" + str(i + 1),)))
        source.bundle.semantic = replace(sem, axes=(*sem.axes, *axes), regions=tuple(
            replace(r, parent_id=wrappers[-1].id) if r.id == "r:b" else
            replace(r, child_ids=tuple(wrappers[0].id if c == "r:b" else c for c in r.child_ids))
            if r.id == "threads" else r for r in sem.regions) + tuple(wrappers))
    return source


def projected(source):
    sync = build_source_synchronization_plan(source)
    assert sync.synchronization_status == "complete", sync.unresolved
    projection, coverage = complete_source_phase_instances(source, sync, project_source_event_phases(source, sync))
    return sync, projection, coverage


def test_independent_control_roots_and_async_completion_are_preserved():
    source = prefix_source(transfer=True)
    sem = source.bundle.semantic
    roots = tuple(p.region_id for p in infer_warp_specialized_partitions(sem))
    assert generic_prelude_regions(sem, source.graph, roots) == ("r:a", "r:b")
    sync, projection, _ = projected(source)
    prefix = [a for a in sync.actions if a.actor_id == "actor:generic"]
    assert [a.source_fact_id for a in prefix] == ["a", "b"]
    assert any(prefix[0].id + ".completion" in g.async_completion_event_ids for g in sync.generations)
    assert all(g.status == "complete" for g in sync.generations)
    # Actor starts inherit issue(b), not completion(a), and not each other's end.
    for actor in {a.actor_id for a in sync.actions} - {"actor:generic"}:
        first = next(a for a in sync.actions if a.actor_id == actor)
        links = [e for e in sync.constraints if e.target_event_id == first.id + ".issue"
                 and e.reason == "actor_local_advance"]
        assert [e.source_event_id for e in links] == [prefix[-1].id + ".issue"]
    assert len([p for p in projection.instances if p.source_fact_id == "a" and p.workload_owner]) == 1
    assert not any(p.workload_owner for p in projection.instances if p.source_fact_id == "b")


@pytest.mark.parametrize("loops,count", [((3,), 3), ((2, 3), 6), ((0,), 0)])
def test_nested_prefix_counts_and_synchronous_frontier(loops, count):
    source = prefix_source(loops=loops)
    sync, projection, coverage = projected(source)
    assert len([p for p in projection.instances if p.source_fact_id == "a" and p.workload_owner]) == 1
    body = [p for p in projection.instances if p.source_fact_id == "b" and p.workload_owner]
    assert len(body) == count
    assert all(len(p.iteration_coordinates) == len(loops) for p in body)
    assert len({p.iteration_coordinates for p in body}) == count
    if count == 0:
        assert next(c for c in coverage if c.phase_id == "phase:b").disposition == "zero_trip_body"
    prefix = [a for a in sync.actions if a.actor_id == "actor:generic"]
    for actor in {a.actor_id for a in sync.actions} - {"actor:generic"}:
        first = next(a for a in sync.actions if a.actor_id == actor)
        assert any(e.source_event_id == prefix[-1].id + ".completion"
                   and e.target_event_id == first.id + ".issue" for e in sync.constraints)


@pytest.mark.parametrize("wait_in_prefix,parity", [(True, 1), (False, 1)])
def test_barrier_cut_must_not_reset_wait_generation(wait_in_prefix, parity):
    sync = build_source_synchronization_plan(prefix_source(transfer=True, wait_in_prefix=wait_in_prefix, parity=parity))
    assert sync.synchronization_status != "complete"
    assert any("generic_prelude_barrier_generation_cut_unsupported" in r for r in sync.unresolved)


def test_selector_does_not_move_postlude_or_skip_outer_loop():
    source = prefix_source(loops=(2,))
    sem = source.bundle.semantic
    roots = tuple(p.region_id for p in infer_warp_specialized_partitions(sem))
    assert generic_prelude_regions(sem, source.graph, roots) == ("r:a", "repeat0")
    moved = replace(sem, regions=tuple(replace(r, child_ids=tuple(c for c in r.child_ids if c != "repeat0") + ("repeat0",))
                                     if r.id == "threads" else r for r in sem.regions))
    assert generic_prelude_regions(moved, source.graph, roots) == ("r:a",)
    moved = replace(sem, axes=tuple(replace(a, kind="serial", binding_tag=None) if a.id == "lane_axis" else a for a in sem.axes))
    assert generic_prelude_regions(moved, source.graph, roots) == ()


@pytest.mark.parametrize("outer", [0, 2])
def test_real_tir_prefix_time_axes_keep_unique_work_occurrences(outer):
    pytest.importorskip("tilelang")
    from tvm import tirx
    from tilesight_for_tilelang.model.analysis import build_source_dag
    from tilesight_for_tilelang.model.values.analysis import prepare_source_values
    from tilesight_for_tilelang.model.work.cta_census import count_source_cta_work
    from tilesight_for_tilelang.model.work.source import project_source_work

    scratch = tirx.decl_buffer((32,), "float32", name="scratch", scope="shared")
    output = tirx.decl_buffer((32,), "float32", name="output")
    prefix_output = tirx.decl_buffer((64,), "float32", name="prefix_output")
    tx, bx, i, j = (tirx.Var(n, "int32") for n in ("tx", "bx", "i", "j"))
    body = tirx.SeqStmt([
        tirx.For(i, 0, outer, tirx.ForKind.SERIAL,
            tirx.For(j, 0, 3, tirx.ForKind.SERIAL,
                tirx.BufferStore(prefix_output, tirx.Cast("float32", i + j), [tx]))),
        tirx.IfThenElse(tx < 32, tirx.BufferStore(scratch, tirx.const(1, "float32"), [tx]),
            tirx.BufferStore(output, scratch[tx - 32], [tx - 32])),
    ])
    for axis, extent, tag in ((tx, 64, "threadIdx.x"), (bx, 1, "blockIdx.x")):
        body = tirx.For(axis, 0, extent, tirx.ForKind.THREAD_BINDING, body,
            thread_binding=tirx.IterVar(None, axis, tirx.IterVar.ThreadIndex, tag))
    prim = tirx.PrimFunc([output.data, prefix_output.data], body,
                        buffer_map={b.data: b for b in (output, prefix_output)})
    source, bindings, _ = prepare_source_values(build_source_dag(prim, kernel_id="arbitrary-prefix"), {})
    sync, projection, _ = projected(source)
    generic = {p.id for p in source.graph.phases if p.actor_id == "actor:generic"}
    instances = [p for p in projection.instances if p.workload_owner and p.source_phase_id in generic]
    assert len(instances) == outer * 3
    assert all(len(p.iteration_coordinates) == 2 for p in instances)
    work = project_source_work(source, parameter_bindings=bindings,
        finite_region_axis_ids=tuple(a.id for a in source.bundle.semantic.axes if a.kind == "serial"),
        lift_periodic_axes=False)
    census = count_source_cta_work(source, work=work)
    assert census.status == "complete", census.unresolved
    counts = dict(census.ctas[0].phase_counts)
    assert all(counts[p.source_phase_id] == outer * 3 for p in instances)
    prefix_bytes = sum(counts[p.phase_id] * op.access.value.write_bytes
                       for p in work.phases if p.phase_id in generic for op in p.operations)
    assert prefix_bytes == outer * 3 * 64 * 4
    assert census.ctas[0].logical_write_bytes == sum(
        counts[p.phase_id] * op.access.value.write_bytes for p in work.phases for op in p.operations)
    # The existing Work projection uses full-CTA multiplicity in the two branch
    # leaves. Its participant-count gap is recorded separately; this change must
    # prove the prefix count, not silently change pre-existing Work quantities.


def test_control_ancestor_is_not_stripped_and_roots_are_disjoint():
    source = prefix_source()
    semantic = source.bundle.semantic
    roots = tuple(p.region_id for p in infer_warp_specialized_partitions(semantic))
    threads = next(r for r in semantic.regions if r.id == "threads")
    wrapped = replace(semantic, regions=tuple(replace(r, control_id=semantic.controls[0].id)
                                              if r.id == threads.id else r for r in semantic.regions))
    assert generic_prelude_regions(wrapped, source.graph, roots) == ()


def test_barrier_cut_rejects_later_arrival_to_the_prefix_slot():
    from tilesight_for_tilelang.model.graph.synchronization import _Builder
    source = prefix_source(transfer=True)
    sync = build_source_synchronization_plan(source)
    prefix = tuple(a for a in sync.actions if a.actor_id == "actor:generic")
    builder = _Builder(source, None, 100000)
    builder.actions = list(sync.actions)
    arrival = prefix[-1]
    builder.actions.append(replace(arrival, actor_id="another", id="later-arrival"))
    with pytest.raises(ValueError, match="generic_prelude_barrier_generation_cut_unsupported"):
        builder.validate_prelude_barrier_cut(prefix)


@pytest.mark.parametrize("wrapped", [False, True])
def test_metadata_control_is_not_work_even_inside_selected_prefix(wrapped):
    source = prefix_source(transfer=True)
    sem = source.bundle.semantic
    controls = tuple(replace(c, kind="token", control_identity="tl.set_max_nreg") if c.id == "b" else c
                     for c in sem.controls)
    # Use ordinary work instead of TMA: this case tests metadata, not a missing arrival.
    operations = tuple(replace(o, call_identity=None, primitive_payload=None) if o.id == "a" else o
                       for o in sem.operations)
    controls = tuple(c for c in controls if not c.id.startswith("wait"))
    regions = tuple(replace(r, control_id=None) if r.id.startswith("r:wait") else r for r in sem.regions)
    if wrapped:
        parent = next(r for r in regions if r.id == "threads")
        wrapper = replace(parent, id="prefix", stable_id="prefix", parent_id="threads", loop_axis_id=None,
                          kind="sequence", child_ids=("r:a", "r:b"))
        regions = tuple(replace(r, parent_id="prefix") if r.id in {"r:a", "r:b"} else
                        replace(r, child_ids=("prefix", *[c for c in r.child_ids if c not in {"r:a", "r:b"}]))
                        if r.id == "threads" else r for r in regions) + (wrapper,)
    source.bundle.semantic = replace(sem, controls=controls, operations=operations, regions=regions)
    source.graph = replace(source.graph, phases=tuple(p for p in source.graph.phases if not p.id.startswith("phase:wait")))
    sync, projection, coverage = projected(source)
    assert not any(a.source_fact_id == "b" for a in sync.actions)
    assert next(c for c in coverage if c.phase_id == "phase:b").disposition == "requires_zero_work_metadata"
    assert not any(p.source_fact_id == "b" for p in projection.instances)
