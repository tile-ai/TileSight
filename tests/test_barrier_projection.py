"""Actual Program consumption of source barrier generations."""
from dataclasses import replace

import pytest
pytest.importorskip("tilelang")
from conftest import example_request, needs_tilesight
from tilesight_for_tilelang import backend
from tilesight_for_tilelang.entry import resolve
from tilesight_for_tilelang.capture import capture
from tilesight_for_tilelang.translate import translate
from tilesight_for_tilelang.emit import emit_program
from tilesight_for_tilelang.semantics import protocols
from tilesight_for_tilelang.semantics.emission import pipelines, emitted_payload


@pytest.fixture(scope="module")
def gemm():
    req = example_request("gemm")
    source = resolve(req)
    captured = capture(source.prim_func, target_arch=req.target_arch,
                       pass_configs=dict(source.pass_configs))
    return translate(captured, req.bindings), captured


@pytest.fixture(scope="module")
def ledger(gemm):
    from tilesight_for_tilelang.semantics.dependencies.barrier_input import interpret_barriers
    return interpret_barriers(gemm[0].queue_interpretation)


@pytest.fixture(autouse=True)
def reuse_source_facts(ledger, monkeypatch):
    from tilesight_for_tilelang.semantics.dependencies import barrier_projection as bp
    monkeypatch.setattr(bp, "interpret_barriers", lambda queue: ledger)


def emit(gemm):
    neutral, captured = gemm
    ts = backend.load()
    return emit_program(neutral, ts.sight, residency=1, mechanisms=captured.device.mechanisms)


def emit_diagnostic(gemm, monkeypatch):
    """Observe the real partial result without making it an executable return."""
    from tilesight_for_tilelang.errors import Refusal
    from tilesight_for_tilelang.progress import AnalysisProgress, fact
    original = protocols.supplement
    captured_results = []
    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        captured_results.append(result)
        return result
    neutral, captured = gemm
    ts = backend.load()
    progress = AnalysisProgress()
    with monkeypatch.context() as patch:
        patch.setattr(protocols, 'supplement', observe)
        with pytest.raises(Refusal) as failure:
            emit_program(neutral, ts.sight, residency=1,
                         mechanisms=captured.device.mechanisms, progress=progress)
    assert failure.value.code == 'SOURCE_EFFECT_PROJECTION_INCOMPLETE'
    assert len(captured_results) == 1
    diagnostic, = captured_results
    assert progress.stage == 'protocol_supplementation'
    assert progress.target['emission_finished'] is False
    assert progress.target['attribution']['protocol'] == fact(emitted_payload(diagnostic)['protocol'])
    return diagnostic


@needs_tilesight
def test_gemm_uses_barrier_handoffs_without_legacy_channels(gemm, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("migrated WS structure called legacy channel interpretation")
    monkeypatch.setattr(protocols, "copy_channels", forbidden)
    monkeypatch.setattr(protocols, "verify_channels", forbidden)
    neutral, captured = gemm
    ts = backend.load()
    emitted = emit_program(neutral, ts.sight, residency=1, mechanisms=captured.device.mechanisms)
    projection = emitted.protocol.barrier_projection
    assert projection.status == "recursive_consumed", projection
    assert projection.families == 6 and len(projection.removed_slots) == 2
    assert len(projection.handoffs) == 9
    assert sum(h.handoff.initially_satisfied for h in projection.handoffs) == 3
    assert all(len(h.handoff.incoming) >= 2 for h in projection.handoffs
               if not h.handoff.initially_satisfied)
    assert all(not p.buffer_slots for _, _, p in pipelines(emitted.program, ts.sight))
    relations = projection.relations
    assert sum(r.source.event == "done" and r.distance == 0 for r in relations) == 2
    assert any(r.source.event == "done" and r.distance == 3 for r in relations)
    assert all(c.rule not in ("matched_free_slot_lifetime", "matched_ready_buffer_flow")
               for c in emitted.protocol.coverage)
    assert all(p.status == "recursive_consumed" for p in emitted.protocol.queue_projections)
    assert emitted_payload(emitted)["protocol"]["barrier_projection"]["status"] == "recursive_consumed"
    evidence = emitted_payload(emitted)["protocol"]["barrier_projection"]["handoff_evidence"]
    assert len(evidence) == 9 and all(e["barrier"]["scope"] for e in evidence)
    from tilesight.modeling.program.periodic_diagnostics import capture_periodic_dags
    with capture_periodic_dags() as dags:
        result = backend.analyze(ts, emitted.program, backend.arch(ts))
    assert result.launch("main").kernel_body_s > 0
    assert any("source:barrier:" in str(dag) for dag, _ in dags)
    # Other operations (initialization/output) retain their own work; the
    # matrix-multiply count alone is 2*M*N*K.
    index = protocols.ProtocolIndex(neutral, emitted, ts.sight)
    gemm_ids = {s.op.op_id for b in index.bindings.values()
                if b.operation.kind == "gemm" for s in b.sites}
    assert sum(op.useful_flops for op in result.ops.values()
               if op.op_id in gemm_ids) == 1099511627776
    print("barrier GEMM: kernel_body_us=%.6f; handoff_relations=%d; families=%d" %
          (result.launch("main").kernel_body_s*1e6, len(relations), projection.families))


@needs_tilesight
def test_unresolved_selected_handoff_stays_diagnostic(gemm, monkeypatch):
    from tilesight_for_tilelang.semantics.dependencies import barrier_projection as bp
    real = bp.interpret_barriers
    def incomplete(queue):
        data = real(queue)
        return replace(data, transactions=replace(data.transactions, gaps=("test_unresolved",)))
    monkeypatch.setattr(bp, "interpret_barriers", incomplete)
    monkeypatch.setattr(protocols, "copy_channels", lambda *a: pytest.fail("silent legacy fallback"))
    neutral, captured = gemm
    ts = backend.load()
    emitted = emit_diagnostic(gemm, monkeypatch)
    assert emitted.protocol.barrier_projection.status == "unresolved"
    assert not emitted.protocol.barrier_projection.relations
    assert any(c.treatment == "uninterpreted" for c in emitted.protocol.coverage)
    assert all(p.status == "recursive_consumed" for p in emitted.protocol.queue_projections)
    assert all(c.call in protocols.WAIT | protocols.ARRIVE
               for c in emitted.protocol.coverage if c.treatment == "uninterpreted")
    assert any(p.buffer_slots for _, _, p in pipelines(emitted.program, ts.sight))
    assert emitted_payload(emitted)["protocol"]["barrier_projection"]["slot_policy"] == (
        "retained_official_unverified_unmigrated")


@needs_tilesight
def test_expected_frontier_gap_is_local(gemm, monkeypatch):
    from tilesight_for_tilelang.errors import Refusal
    def unsupported(*a):
        raise Refusal("SYNC_PROTOCOL_UNPROVEN", "test missing frontier")
    monkeypatch.setattr(protocols, "previous_work", unsupported)
    result = emit_diagnostic(gemm, monkeypatch).protocol
    assert result.barrier_projection.status == "unresolved"
    assert "test missing frontier" in result.barrier_projection.gaps[0]
    assert all(p.status == "recursive_consumed" for p in result.queue_projections)


@needs_tilesight
def test_real_unobserved_arrival_is_recorded_without_a_dependency(gemm, monkeypatch):
    from types import SimpleNamespace
    from tilelang import tvm
    from test_sync_facts import barrier, call
    from test_protocols import source_statement
    from tilesight_for_tilelang.semantics.dependencies import barrier_projection as bp
    from tilesight_for_tilelang.semantics.dependencies.barrier_input import interpret_barriers
    monkeypatch.setattr(bp, "interpret_barriers", interpret_barriers)
    neutral, captured = gemm
    event = next(e for e in neutral.source_events if protocols.root_effect(e, protocols.ARRIVE))
    original = source_statement(SimpleNamespace(capture=captured), event)
    lo, hi = protocols.domain(event)
    t = tvm.tirx
    unused = barrier("unused_arrival", 1)
    added = t.Evaluate(call("tirx.ptx_arrive_barrier", unused[0]))
    def rewrite(node):
        if node.same_as(original):
            return t.SeqStmt([node, added])
        if isinstance(node, t.SBlock) and "barrier_init" in node.annotations:
            annotations = dict(node.annotations)
            counts = dict(annotations["barrier_init"])
            counts[unused.data] = [t.IntImm("int32", hi-lo)]
            annotations["barrier_init"] = counts
            return t.SBlock(node.iter_vars, node.reads, node.writes, node.name_hint,
                node.body, node.init, list(node.alloc_buffers)+[unused],
                node.match_buffers, annotations)
    captured = replace(captured, planned=captured.planned.with_body(
        t.stmt_functor.ir_transform(captured.planned.body, None, rewrite)))
    changed = translate(captured, example_request("gemm").bindings)
    result = emit((changed, captured)).protocol
    assert result.barrier_projection.status == "recursive_consumed", result.barrier_projection.gaps
    records = [c for c in result.coverage if c.rule == "recursive_barrier_unobserved_arrival"]
    assert len(records) == 1
    assert records[0].treatment == "recorded_no_successor" and not records[0].relations
    assert len(result.barrier_projection.relations) == 5


@needs_tilesight
def test_unowned_slot_is_not_retired(gemm, monkeypatch):
    from tilesight_for_tilelang.semantics import emission
    original = emission.pipelines
    def altered(program, sight):
        for launch, scope, pipeline in original(program, sight):
            yield launch, scope, replace(pipeline, buffer_slots=tuple(
                replace(s, capacity=s.capacity+1) for s in pipeline.buffer_slots))
    monkeypatch.setattr(emission, "pipelines", altered)
    result = emit_diagnostic(gemm, monkeypatch).protocol.barrier_projection
    assert result.status == "unresolved"
    assert result.gaps == ("barrier_slot_lifetime_relations_not_owned",)
    assert not result.removed_slots


@needs_tilesight
def test_explicit_extra_transaction_expectation_is_not_hidden(gemm, ledger, monkeypatch):
    from tilesight_for_tilelang.semantics.contracts import ExplicitTransactionExpectation
    from tilesight_for_tilelang.semantics.dependencies import barrier_projection as bp
    a = ledger.transactions.associations[0]
    extra = replace(a, transaction=ExplicitTransactionExpectation(
        a.transaction.effect, a.transaction.amount))
    changed = replace(ledger, transactions=replace(ledger.transactions,
        associations=ledger.transactions.associations+(extra,)))
    monkeypatch.setattr(bp, "interpret_barriers", lambda queue: changed)
    result = emit_diagnostic(gemm, monkeypatch).protocol.barrier_projection
    assert result.status == "unresolved"
    assert result.gaps == ("barrier_extra_expected_bytes_unresolved",)


@needs_tilesight
@pytest.mark.parametrize("call_name", ["tl.mbarrier_expect_tx", "tirx.ptx_arrive_barrier_expect_tx"])
def test_real_source_expectation_stays_diagnostic(gemm, monkeypatch, call_name):
    from types import SimpleNamespace
    from tilelang import tvm
    from test_sync_facts import call
    from test_protocols import source_statement
    from tilesight_for_tilelang.semantics.dependencies import barrier_projection as bp
    from tilesight_for_tilelang.semantics.dependencies.barrier_input import interpret_barriers
    monkeypatch.setattr(bp, "interpret_barriers", interpret_barriers)
    neutral, captured = gemm
    event = next(e for e in neutral.source_events if protocols.root_effect(e, protocols.ARRIVE))
    original = source_statement(SimpleNamespace(capture=captured), event)
    t = tvm.tirx
    added = t.Evaluate(call(call_name, original.value.args[0], 32))
    body = t.stmt_functor.ir_transform(captured.planned.body, None,
        lambda node: t.SeqStmt([added, node]) if node.same_as(original) else None)
    captured = replace(captured, planned=captured.planned.with_body(body))
    neutral = translate(captured, example_request("gemm").bindings)
    result = emit_diagnostic((neutral, captured), monkeypatch).protocol
    assert result.barrier_projection.status == "unresolved"
    assert result.barrier_projection.gaps
    assert any(c.call == call_name and c.treatment == "uninterpreted"
               for c in result.coverage)
    assert all(p.status == "recursive_consumed" for p in result.queue_projections)

    # The same modified real IR must remain diagnostic at the public boundary.
    # Capture is reused, not replaced by a synthetic protocol/result stub.
    from tilesight_for_tilelang import api
    def forbidden(*args, **kwargs):
        pytest.fail('unresolved source barrier reached latency analysis')
    with monkeypatch.context() as patch:
        patch.setattr(api, 'capture', lambda *a, **kw: captured)
        patch.setattr(api.backend, 'estimate', forbidden)
        profile = api.profile_request(example_request('gemm'), prim_func=captured.planned)
    assert profile.status == 'partial'
    assert profile.estimate is None and profile.emitted is None
    assert profile.refusal['code'] == 'SOURCE_EFFECT_PROJECTION_INCOMPLETE'
    recorded = profile.payload()['analysis_progress']['target']['attribution']['protocol']
    assert recorded['barrier_projection']['status'] == 'unresolved'
    assert any(c['call'] == call_name and c['treatment'] == 'uninterpreted'
               for c in recorded['effects'])


@needs_tilesight
def test_queue_witness_rejects_different_occurrence(gemm, monkeypatch):
    from tilesight_for_tilelang.semantics.dependencies import barrier_projection as bp
    original = bp.arrival_covers
    checked = []
    def check(witness, index, event, pending):
        actual = original(witness, index, event, pending)
        if actual:
            assert not original(replace(witness, event_id=-1), index, event, pending)
            assert not original(replace(witness, waits=(-1,)), index, event, pending)
            other = next(protocols.temporal_loop(e) for e in index.events.values()
                         if protocols.temporal_loop(e) is not None and
                         protocols.temporal_loop(e).source != witness.source_axis.source)
            assert not original(replace(witness, source_axis=other), index, event, pending)
            checked.append(witness)
        return actual
    monkeypatch.setattr(bp, "arrival_covers", check)
    assert emit(gemm).protocol.barrier_projection.status == "recursive_consumed"
    assert checked


@needs_tilesight
def test_sparse_ordinal_domain_remains_diagnostic(gemm, monkeypatch):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.dependencies import barrier_projection as bp
    original = bp._Index.frame
    def sparse(self, *args, **kwargs):
        frame = original(self, *args, **kwargs)
        frame.view = replace(frame.view, image=tvm.tirx.And(
            frame.view.image, frame.q % 2 == 0))
        return frame
    monkeypatch.setattr(bp._Index, "frame", sparse)
    result = emit_diagnostic(gemm, monkeypatch).protocol.barrier_projection
    assert result.status == "unresolved"
    assert result.gaps == ("barrier_sparse_ordinal_image_pending",)
