"""GQA boundary evidence uses source identities, not canonical op names."""
from dataclasses import replace

import pytest
pytest.importorskip("tilelang")

from conftest import example_request, needs_tilesight
from tilesight_for_tilelang import backend
from tilesight_for_tilelang.capture import capture
from tilesight_for_tilelang.entry import resolve
from tilesight_for_tilelang.translate import translate
from tilesight_for_tilelang.emit import emit_program
from tilesight_for_tilelang.semantics import protocols
from tilesight_for_tilelang.semantics.dependencies import barrier_projection as bp
from tilesight_for_tilelang.semantics.dependencies.barrier_input import (
    interpret_barriers, memory_handoff_families,
)
from tilesight_for_tilelang.semantics.dependencies.sync_occurrences import _Unknown

pytestmark = needs_tilesight


@pytest.fixture(scope="module")
def source():
    request = example_request("gqa")
    resolved = resolve(request)
    captured = capture(resolved.prim_func, target_arch=request.target_arch,
                       pass_configs=dict(resolved.pass_configs))
    neutral = translate(captured, request.bindings)
    seen = []
    original = bp.project_barriers
    def observe(index):
        seen.append(index)
        return original(index)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bp, "project_barriers", observe)
        sight = backend.load().sight
        emitted = emit_program(neutral, sight, residency=1, mechanisms=captured.device.mechanisms)
    index, = seen
    return index, interpret_barriers(neutral.queue_interpretation), emitted, captured


@pytest.fixture
def projector(source):
    index, ledger = source[:2]
    return bp._Projector(index, ledger)


def publication(projector):
    return next(f for f in memory_handoff_families(projector.ledger)
                if f.transaction_cases and all(protocols.temporal_loop(
                    projector.source_event(a.transaction.effect)) is None
                    for a, _ in f.transaction_cases))


def pending(index, witness):
    return tuple(next(b for b in index.by_event[e] if b.product_index == p)
                 for e, p in witness.products)


def test_fixed_and_retained_arrivals_use_actual_completion_observers(projector):
    projector.collect_arrival_witnesses()
    witnesses = tuple(projector.arrivals.values())
    assert len(witnesses) == 8
    fixed = [w for w in witnesses if w.source_axis is None]
    assert len(fixed) == 4
    assert sorted(m.offset for w in fixed for m in w.occurrences) == [0, 0, 63, 63]
    for witness in witnesses:
        index = projector.index
        event = index.events[witness.event_id]
        assert bp.arrival_covers(witness, index, event, pending(index, witness))
        assert all(m.kind == ("fixed_boundary" if witness.source_axis is None else "retained_body")
                   for m in witness.occurrences)
        assert not bp.arrival_covers(replace(witness, waits=(-1,)), index, event, pending(index, witness))
        assert not bp.arrival_covers(replace(witness, event_id=-1), index, event, pending(index, witness))
        assert not bp.arrival_covers(replace(witness, participants=(0, 1)),
                                    index, event, pending(index, witness))


def test_fixed_point_and_original_product_are_both_required(projector):
    projector.collect_arrival_witnesses()
    for witness in projector.arrivals.values():
        if witness.source_axis is not None:
            continue
        index = projector.index
        event = index.events[witness.event_id]
        bindings = pending(index, witness)
        changed = replace(witness, occurrences=tuple(replace(m, offset=m.offset+1)
                                                    for m in witness.occurrences))
        assert not bp.arrival_covers(changed, index, event, bindings)
        changed = replace(witness, occurrences=tuple(replace(m, iteration=m.iteration+1)
                                                    for m in witness.occurrences))
        assert not bp.arrival_covers(changed, index, event, bindings)
        assert not bp.arrival_covers(replace(witness, products=((-1, 0),)), index, event, bindings)
        foreign = replace(bindings[0], sites=tuple(replace(s, launch="foreign_launch")
                                                 for s in bindings[0].sites))
        assert not bp.arrival_covers(witness, index, event, (foreign,))
        # A retained source occurrence aliases the same emitted tile op but
        # does not denote this particular peeled/drained occurrence.
        other = next(b for b in index.bindings.values()
                     if b.first.op.op_id == bindings[0].first.op.op_id
                     and b.event_id != bindings[0].event_id)
        assert not bp.arrival_covers(witness, index, event, (other,))


def test_one_shot_publication_is_pure_structural_coverage(projector, source):
    index = projector.index
    before = dict(index.coverage), tuple(index.relations)
    result = projector.structural_publication(publication(projector))
    assert len(result) == 3  # One publication, two original waits.
    assert all(c.treatment == "represented_by_official_inference" and not c.relations
               and c.rule == "recursive_barrier_prologue_publication" for c in result)
    assert all(len([e for e in c.evidence if not e.startswith("publication:")]) == 4
               for c in result)  # Both copies to both successors.
    assert all(len([e for e in c.evidence if e.startswith("publication:")]) == 2
               for c in result)
    assert (index.coverage, tuple(index.relations)) == before
    assert source[2].protocol.barrier_projection.status == "recursive_consumed"


@pytest.mark.parametrize("missing", ["wait", "copy"])
def test_publication_view_cannot_hide_source_work(projector, missing):
    family = publication(projector)
    changed = replace(family, **({"waits": family.waits[:-1]} if missing == "wait" else
                                {"transaction_cases": family.transaction_cases[:-1]}))
    with pytest.raises(_Unknown, match="inventory_mismatch"):
        projector.structural_publication(changed)


def test_publication_source_copy_inventory_is_independent_of_associations(projector):
    family = publication(projector)
    omitted = family.transaction_cases[0][0]
    projector.ledger = replace(projector.ledger, transactions=replace(
        projector.ledger.transactions, associations=tuple(
            a for a in projector.ledger.transactions.associations if a is not omitted)))
    with pytest.raises(_Unknown, match="copy_inventory_mismatch"):
        projector.structural_publication(publication(projector))


def test_unknown_publication_bytes_are_not_structurally_hidden(projector):
    family = publication(projector)
    unknown = family.transaction_cases[0][0]
    projector.ledger = replace(projector.ledger, transactions=replace(
        projector.ledger.transactions, associations=tuple(
            replace(a, gaps=("unknown_byte_obligation",)) if a is unknown else a
            for a in projector.ledger.transactions.associations)))
    with pytest.raises(_Unknown, match="transaction_unresolved"):
        projector.structural_publication(publication(projector))


@pytest.mark.parametrize("failure_call", range(6))
def test_every_copy_and_successor_needs_completion_coverage(projector, monkeypatch, failure_call):
    real = projector.index.completion_covers
    calls = []
    def check(a, b, distance):
        calls.append((a, b))
        return False if len(calls)-1 == failure_call else real(a, b, distance)
    monkeypatch.setattr(projector.index, "completion_covers", check)
    with pytest.raises(_Unknown, match="not_structural"):
        projector.structural_publication(publication(projector))


@pytest.mark.parametrize("mutation", ["launch", "loop"])
def test_prologue_boundary_must_share_actual_launch_and_loop(projector, monkeypatch, mutation):
    original = protocols.next_work
    def changed(index, event):
        e, binding = original(index, event)
        site, = binding.sites
        if mutation == "launch":
            site = replace(site, launch="unrelated_launch")
        else:
            site = replace(site, chain=(("unrelated_loop", "body"),))
        return e, replace(binding, sites=(site,))
    monkeypatch.setattr(protocols, "next_work", changed)
    with pytest.raises(_Unknown, match="not_structural"):
        projector.structural_publication(publication(projector))


def test_real_publication_after_producer_loop_is_not_a_prologue(source, projector, monkeypatch):
    from types import SimpleNamespace
    from tilelang import tvm
    from test_protocols import source_statement
    t = tvm.tirx
    index = projector.index
    family = publication(projector)
    arrival = projector.source_event(family.cohort.contributions[0].families[0].effect)
    loop_event = next(e for e in index.events.values()
                      if protocols.domain(e) == protocols.domain(arrival)
                      and protocols.temporal_loop(e) is not None)
    axis = protocols.temporal_loop(loop_event)
    captured = source[3]
    view = SimpleNamespace(capture=captured)
    original = source_statement(view, arrival)
    loop = source_statement(view, SimpleNamespace(source=axis.source))
    def move(node):
        if node.same_as(original):
            return t.Evaluate(0)
        if node.same_as(loop):
            return t.SeqStmt([node, original])
    body = t.stmt_functor.ir_transform(captured.planned.body, None, move)
    changed = replace(captured, planned=captured.planned.with_body(body))
    neutral = translate(changed, example_request("gqa").bindings)
    # Keep the real Builder and attribution; only skip legacy protocol
    # consumption so this test reaches the candidate helper directly.
    monkeypatch.setattr(protocols, "supplement", lambda neutral, emitted, sight: emitted)
    sight = backend.load().sight
    emitted = emit_program(neutral, sight, residency=1, mechanisms=changed.device.mechanisms)
    current = protocols.ProtocolIndex(neutral, emitted, sight)
    protocols.project_boundaries(current)
    candidate = bp._Projector(current, interpret_barriers(neutral.queue_interpretation))
    before = dict(current.coverage), tuple(current.relations), current.emitted.program
    with pytest.raises(_Unknown, match="arrival_after_loop"):
        candidate.structural_publication(publication(candidate))
    assert current.coverage == before[0] and tuple(current.relations) == before[1]
    assert current.emitted.program is before[2]


def test_partial_thread_overlap_cannot_hide_an_earlier_loop(projector, monkeypatch):
    index = projector.index
    family = publication(projector)
    arrival = projector.source_event(family.cohort.contributions[0].families[0].effect)
    lo, hi = protocols.domain(arrival)
    earlier = next(e for e in index.events.values()
                   if protocols.domain(e) == (lo, hi) and protocols.temporal_loop(e) is not None)
    ordered = [e for e in index.events.values() if e is not earlier]
    ordered.insert(ordered.index(arrival), earlier)
    monkeypatch.setattr(index, "events", {e.event_id: e for e in ordered})
    real_domain = protocols.domain
    monkeypatch.setattr(protocols, "domain",
                        lambda e: (lo, lo+(hi-lo)//2) if e is earlier else real_domain(e))
    with pytest.raises(_Unknown, match="arrival_after_loop"):
        projector.structural_publication(family)
