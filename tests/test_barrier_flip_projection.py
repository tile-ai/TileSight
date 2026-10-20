"""Full multi-consumer memory handoffs through official Program/analyze."""
import pytest
from copy import copy
from dataclasses import replace
pytest.importorskip("tilelang")

from conftest import example_request, needs_tilesight
from tilesight_for_tilelang import backend
from tilesight_for_tilelang.entry import resolve
from tilesight_for_tilelang.capture import capture
from tilesight_for_tilelang.translate import translate
from tilesight_for_tilelang.emit import emit_program
from tilesight_for_tilelang.semantics import protocols
from tilesight_for_tilelang.semantics.emission import pipelines, emitted_payload

pytestmark = needs_tilesight


@pytest.fixture(scope="module")
def source():
    request = example_request("gqa")
    source = resolve(request)
    captured = capture(source.prim_func, target_arch=request.target_arch,
                       pass_configs=dict(source.pass_configs))
    return captured, request


@pytest.fixture(scope="module")
def projected(source):
    captured, request = source
    neutral = translate(captured, request.bindings)
    ts = backend.load()
    from tilesight_for_tilelang.semantics.dependencies import barrier_projection as bp
    indices = []
    project = bp.project_barriers
    def observe(index):
        indices.append(index)
        return project(index)
    def forbidden(*args):
        pytest.fail("GQA used superseded memory-channel interpretation")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(protocols, "copy_channels", forbidden)
        patch.setattr(protocols, "verify_channels", forbidden)
        patch.setattr(bp, "project_barriers", observe)
        emitted = emit_program(neutral, ts.sight, residency=1,
                               mechanisms=captured.device.mechanisms)
    return neutral, emitted, ts, indices[0]


def test_flip_migration_is_atomic_and_source_owned(projected):
    _, emitted, ts, _ = projected
    result = emitted.protocol.barrier_projection
    assert result.status == "recursive_consumed", result.gaps
    assert len(result.flips) == 2
    assert len(result.structural_coverage) == 3
    for flip in result.flips:
        pipeline = next(p for launch, scope, p in pipelines(emitted.program, ts.sight)
                        if (launch, scope) == (flip.launch, flip.scope))
        assert all(s.buffer != flip.buffer for s in pipeline.buffer_slots)
        actor = next(a for a in pipeline.actors if a.name == flip.actor)
        assert not actor.sequence and actor.resource is None
        sync, = actor.ops
        assert sync.op_id == flip.operation and sync.timing is None
        assert not sync.reads and not sync.writes and sync.latency_extra_s in (0, None)
        assert all(d not in pipeline.dependencies for d in flip.replaced_dependencies)
        readers = {op.op_id for op in pipeline.ops if flip.buffer in op.reads}
        assert len(readers) == 2
        assert {d.source.op_id for d in pipeline.dependencies
                if d.target.op_id == flip.operation and d.source.kind == "done"
                and d.target.kind == "start" and d.distance == 0} == readers
        origin = next(s for s in emitted.sources if s.operation == flip.operation)
        assert origin.origin == "source_barrier_flip" and origin.source_nodes
    assert len(emitted_payload(emitted)["protocol"]["barrier_projection"]["retained_flips"]) == 2
    assert all(c.rule not in ("matched_free_slot_lifetime", "matched_ready_buffer_flow")
               for c in emitted.protocol.coverage)


def test_v_free_preserves_two_consumers_and_finite_prefix(projected):
    _, emitted, _, _ = projected
    result = emitted.protocol.barrier_projection
    assert result.status == "recursive_consumed", result.gaps
    flip = next(f for f in result.flips if f.buffer == "Vs")
    incoming = [r for r in result.relations if r.target.operation == flip.operation]
    issue = [r for r in incoming if r.source.event == "start"]
    done = [r for r in incoming if r.source.event == "done"]
    assert len(issue) == len(done) == 2
    assert all(r.distance == -1 for r in issue)
    assert all(r.distance == 0 for r in done)
    outgoing, = [r for r in result.relations if r.source.operation == flip.operation]
    assert outgoing.source.event == "done" and outgoing.distance == 2
    for n in (2, 3, 64):
        reached = {(i, i+r.distance+outgoing.distance) for r in issue for i in range(n)
                   if 0 <= i+r.distance < n and 0 <= i+r.distance+outgoing.distance < n}
        assert (0, 1) not in reached
        assert reached == {(i, i+1) for i in range(1, n-1)}
    # Actual complete source domains, including unobserved terminal releases,
    # were required to install the full PV.done -> flip relation above.
    assert any(h.handoff.outgoing and h.handoff.outgoing[0].endpoint.operation == flip.operation
               for h in result.handoffs)


def test_official_scheduler_consumes_complete_migration(projected):
    _, emitted, ts, _ = projected
    assert emitted.protocol.barrier_projection.status == "recursive_consumed"
    from tilesight.modeling.program.periodic_diagnostics import capture_periodic_dags, check_witness
    with capture_periodic_dags() as dags:
        result = backend.analyze(ts, emitted.program, backend.arch(ts))
    assert result.launch("main").kernel_body_s > 0
    assert dags
    overlaps = []
    for dag, envelope in dags:
        chosen = envelope.best
        assert check_witness(dag, chosen.phase_starts, chosen.ii)["feasible"]
        flip_ids = {f.operation for f in emitted.protocol.barrier_projection.flips}
        assert not any(d.source == d.target and d.source in flip_ids
                       for d in dag.dependencies)
        intervals = [(use.resource, chosen.phase_starts[phase.name]+use.offset,
                      use.service_time)
                     for phase in dag.phases for use in phase.resources]
        overlaps.extend(min(a+na, b+nb+shift)-max(a, b+shift)
                        for ra, a, na in intervals if ra == "tensor"
                        for rb, b, nb in intervals if rb == "cuda"
                        for shift in (-chosen.ii, 0, chosen.ii))
    assert max(overlaps, default=0) > 0, "GQA lost tensor/CUDA overlap"
    print("GQA barrier flip kernel_body_us=%.6f" %
          (result.launch("main").kernel_body_s * 1e6))


@pytest.mark.parametrize("reference", ["slot", "resource"])
def test_unowned_flip_reference_prevents_partial_migration(projected, reference):
    from tilesight_for_tilelang.semantics.dependencies import barrier_projection as bp
    _, emitted, ts, original = projected
    index = copy(original)
    index.pipeline = dict(original.pipeline)
    flip = emitted.protocol.barrier_projection.flips[0]
    key = flip.launch, flip.scope
    pipeline = index.pipeline[key]
    slot = next(s for s in pipeline.buffer_slots if s.buffer == flip.buffer)
    if reference == "slot":
        buffer = next(b for b in pipeline.buffers if b.name == flip.buffer)
        pipeline = replace(pipeline,
            buffers=pipeline.buffers+(replace(buffer, name="unowned_storage"),),
            buffer_slots=pipeline.buffer_slots+(replace(slot, buffer="unowned_storage"),))
    else:
        pipeline = replace(pipeline, resource_orders=(
            ts.sight.ResourceOrder("tensor", ((flip.operation, 0),)),))
    index.pipeline[key] = pipeline
    result, _ = bp.project_barriers(index)
    assert result.status == "unresolved"
    assert result.gaps == ("barrier_flip_has_unowned_reference",)
    assert not result.relations and not result.removed_slots and not result.flips


def test_public_actor_rejects_foreign_flip_sequence(projected):
    from tilesight.modeling.program.contract import ContractError
    _, emitted, _, index = projected
    flip = emitted.protocol.barrier_projection.flips[0]
    pipeline = index.pipeline[flip.launch, flip.scope]
    actor = next(a for a in pipeline.actors if a.name != flip.actor)
    with pytest.raises(ContractError, match="is not an op of this actor"):
        replace(actor, sequence=actor.sequence+((flip.operation, 0),))


@pytest.mark.parametrize("iterations", [2, 3, 5])
def test_real_short_and_odd_gqa_loops(source, iterations, monkeypatch):
    captured, request = source
    neutral = translate(captured, dict(request.bindings, seq_len_kv=128*iterations))
    ts = backend.load()
    def forbidden(*args):
        pytest.fail("short GQA used superseded memory-channel interpretation")
    monkeypatch.setattr(protocols, "copy_channels", forbidden)
    monkeypatch.setattr(protocols, "verify_channels", forbidden)
    emitted = emit_program(neutral, ts.sight, residency=1,
                           mechanisms=captured.device.mechanisms)
    projection = emitted.protocol.barrier_projection
    assert projection.status == "recursive_consumed", projection.gaps
    assert len(projection.flips) == 2
    for flip in projection.flips:
        done = [r for r in projection.relations if r.target.operation == flip.operation
                and r.source.event == "done" and r.distance == 0]
        assert len(done) == 2  # Includes actual drain, even without a later wait.
        outgoing = [r for r in projection.relations if r.source.operation == flip.operation]
        assert all(r.distance == 2 for r in outgoing)
        assert bool(outgoing) == (iterations > 2)
    result = backend.analyze(ts, emitted.program, backend.arch(ts))
    assert result.launch("main").kernel_body_s > 0


def test_real_missing_drain_does_not_invent_terminal_flip(source, projected):
    from types import SimpleNamespace
    from tilelang import tvm
    from test_protocols import source_statement
    from tilesight_for_tilelang.semantics.dependencies import barrier_projection as bp
    from tilesight_for_tilelang.semantics.dependencies.barrier_input import interpret_barriers
    captured, request = source
    _, _, ts, index = projected
    projector = bp._Projector(index, interpret_barriers(index.neutral.queue_interpretation))
    projector.collect_arrival_witnesses()
    drain = next(w for w in projector.arrivals.values()
                 if w.source_axis is None and all(m.offset == 63 for m in w.occurrences))
    statement = source_statement(SimpleNamespace(capture=captured), index.events[drain.event_id])
    t = tvm.tirx
    def remove(node):
        if node.same_as(statement):
            return t.Evaluate(0)
    changed = replace(captured, planned=captured.planned.with_body(
        t.stmt_functor.ir_transform(captured.planned.body, None, remove)))
    neutral = translate(changed, request.bindings)
    emitted = emit_program(neutral, ts.sight, residency=1,
                           mechanisms=captured.device.mechanisms)
    result = emitted.protocol.barrier_projection
    assert result.status == "unresolved"
    assert result.gaps and not result.flips and not result.removed_slots
    assert not result.relations
