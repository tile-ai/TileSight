"""Recursive consumption identities and real ordinary vertical wiring."""
from dataclasses import replace

import pytest
from conftest import example_request, needs_tilelang, needs_tilesight
from test_vocabulary_adapter import collect, forbid_old_visitor, nodes
from tilesight_for_tilelang.entry import resolve
from tilesight_for_tilelang.capture import capture
from tilesight_for_tilelang.semantics.analyze import _Walker
from tilesight_for_tilelang.semantics.dependencies.ordinary_input import interpret_ordinary
from tilesight_for_tilelang.semantics.recursive_program import lower_ordinary

pytestmark = needs_tilelang


def intake(name):
    request = example_request(name)
    source = resolve(request)
    captured = capture(source.prim_func, target_arch=request.target_arch,
                       pass_configs=dict(source.pass_configs))
    walker = _Walker(captured.planned, captured, request.bindings)
    forbid_old_visitor(walker)
    adapter, collected = collect(walker, walker.structure.statement)
    ordinary = interpret_ordinary(collected)
    lowered = lower_ordinary(collected, ordinary, adapter)
    return request, captured, adapter, collected, ordinary, lowered


@pytest.fixture(scope="module", params=["gelu", "sum"])
def real(request):
    return request.param, intake(request.param)


def test_all_invocations_and_products_are_bound_once(real):
    name, (_, _, adapter, source, ordinary, lowered) = real
    assert not lowered.gaps
    assert len(lowered.walked) == (3 if name == "gelu" else 5)
    assert len(lowered.product_keys) == len(set(lowered.product_keys)) == len(source.originals)
    assert not lowered.loop_occurrences  # Element axes have already counted work.
    all_events = [eid for n in nodes(source.root) for eid in n.event_ids]
    assert sorted(all_events) == list(range(len(adapter.vocabulary._events().events)))
    assert len(all_events) == len(set(all_events))
    assert {e.event_id for e in lowered.events} | {key[0] for key in lowered.product_keys} == set(all_events)
    assert lowered.thread_axis.extent == 128
    assert lowered.grid[0][2] == (32768 if name == "gelu" else 4096)
    assert [adapter.launch_axes[tag].extent for tag in ("threadIdx.y", "threadIdx.z")] == [1, 1]
    assert ordinary.summary.local_complete and not ordinary.summary.complete


def test_live_product_lookup_never_returns_original_snapshot(real):
    _, (_, _, adapter, source, _, lowered) = real
    collector = adapter.vocabulary._events()
    for key, (_, item) in zip(lowered.product_keys, lowered.walked):
        assert collector.live_product(*key) is item
        assert item is not source.originals[key]
    for key in ((-1, 0), (9, -1), (9, 100), (9, True)):
        with pytest.raises(KeyError):
            collector.live_product(*key)


@pytest.mark.parametrize("fault", ["missing_key", "missing_snapshot", "wrong_ordinal",
                                  "double_product", "missing_event", "element_axis"])
def test_identity_and_counting_faults_stay_explicit(real, fault):
    _, (_, _, adapter, source, ordinary, _) = real
    original = next(n for n in nodes(source.root) if n.products)
    if fault == "missing_key":
        source = replace(source, products={k: v for k, v in source.products.items() if k != id(original.products[0])})
    elif fault == "missing_snapshot":
        key = source.products[id(original.products[0])]
        source = replace(source, originals={k: v for k, v in source.originals.items() if k != key})
    elif fault == "wrong_ordinal":
        changed = dict(source.products)
        changed[id(original.products[0])] = (original.event_ids[0], 99)
        source = replace(source, products=changed)
    elif fault == "element_axis":
        ordinary = replace(ordinary, products=tuple(
            replace(p, consumed_axes=()) if p.consumed_axes else p for p in ordinary.products))
    else:
        def rewrite(n):
            if n is original:
                return replace(n, products=n.products * 2) if fault == "double_product" else replace(n, event_ids=())
            return replace(n, children=tuple((r, rewrite(c)) for r, c in n.children))
        source = replace(source, root=rewrite(source.root))
    lowered = lower_ordinary(source, ordinary, adapter)
    assert lowered.gaps
    with pytest.raises(ValueError, match="unconsumed"):
        lowered.prepare(None, adapter)


def test_unknown_effect_is_not_no_work(real):
    _, (_, _, adapter, source, ordinary, _) = real
    events = {k: list(v) for k, v in source.events.items()}
    first = next(iter(events))
    events[first][0] = replace(events[first][0], effects=("unknown_effect",))
    lowered = lower_ordinary(replace(source, events=events), ordinary, adapter)
    assert "recursive_effect_not_consumed:0" in lowered.gaps
    assert 0 not in {e.event_id for e in lowered.events}


def test_another_intake_cannot_supply_same_numbered_products():
    _, _, adapter, source, ordinary, _ = intake("gelu")
    _, _, other_adapter, _, _, _ = intake("gelu")
    lowered = lower_ordinary(source, ordinary, other_adapter)
    assert "recursive_collector_identity_mismatch" in lowered.gaps
    collector = adapter.vocabulary._events()
    keys = list(source.originals)
    first, second = keys[:2]
    collector._products[second[0]] = (collector.live_product(*first),)
    lowered = lower_ordinary(source, ordinary, adapter)
    assert "recursive_live_product_consumed_twice" in lowered.gaps


@needs_tilesight
@pytest.mark.parametrize("name", ["gelu", "sum"])
def test_real_program_and_analysis_use_recursive_products(name):
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.emit import emit_program
    from tilesight_for_tilelang.translate import translate
    request, captured, adapter, source, ordinary, lowered = intake(name)
    assert not lowered.gaps
    original_names = {key: p.name for key, p in source.originals.items()}
    neutral = lowered.prepare(captured, adapter)
    neutral.ordinary_interpretation = ordinary
    reference = translate(captured, request.bindings)
    assert original_names == {key: p.name for key, p in source.originals.items()}
    assert neutral.grid == reference.grid and neutral.threads == reference.threads
    assert len(neutral.source_product_bindings) == len(source.originals)
    ts = backend.load()
    new, old = [emit_program(p, ts.sight, residency=1, mechanisms=captured.device.mechanisms)
                for p in (neutral, reference)]
    assert not new.ordinary.gaps
    assert len(new.ordinary.consumed) == (2 if name == "gelu" else 4)
    assert not any(site.in_pipeline for site in new.program.op_sites())
    from tilesight_for_tilelang.semantics.ordinary_consumption import audit_ordinary_consumption
    ledger = audit_ordinary_consumption(source, ordinary, lowered, neutral, new)
    assert not ledger.gaps
    assert len(ledger.accesses) == (2 if name == "gelu" else 4)
    assert not ordinary.summary.complete  # Source obligations were not erased.
    a, b = [backend.analyze(ts, e.program, backend.arch(ts)) for e in (new, old)]
    def work(result):
        return {key: (o.kind, o.count, o.useful_flops, o.executed_bytes, o.traffic_total)
                for key, o in result.ops.items()}
    assert work(a) == work(b)
    assert a.launch("main").kernel_body_s == b.launch("main").kernel_body_s > 0


def synthetic(*, temporal=False, trips=1):
    from types import SimpleNamespace
    from test_access_facts import fixture
    from test_vocabulary_adapter import launch
    t, walker = fixture()
    walker.ws, walker.bindings = False, ()
    a, b, c = [t.decl_buffer((16,), "float32", name=n) for n in ("a", "b", "c")]
    i, j, k, bx, tx = [t.Var(n, "int32") for n in ("i", "j", "k", "bx", "tx")]
    first = t.For(i, 0, 16, t.ForKind.PARALLEL,
                  t.BufferStore(b, t.BufferLoad(a, [i]) + t.FloatImm("float32", 1), [i]))
    second = t.For(j, 0, 16, t.ForKind.PARALLEL,
                   t.BufferStore(c, t.BufferLoad(b, [j]) * t.FloatImm("float32", 2), [j]))
    body = t.For(k, 3, trips, t.ForKind.SERIAL, first) if temporal else t.SeqStmt([first, second])
    body = launch(t, bx, "blockIdx.x", 1, launch(t, tx, "threadIdx.x", 32, body))
    forbid_old_visitor(walker)
    adapter, source = collect(walker, body, classify_loop=lambda n, d:
        "temporal" if n.attribute("loop_var").same_as(k) else "parallel_element")
    ordinary = interpret_ordinary(source)
    lowered = lower_ordinary(source, ordinary, adapter)
    assert not lowered.gaps
    captured = SimpleNamespace(device=SimpleNamespace(threads=(32, 1, 1), thread_count=32))
    neutral = lowered.prepare(captured, adapter)
    neutral.ordinary_interpretation = ordinary
    return source, ordinary, lowered, neutral


@needs_tilesight
def test_nonzero_singleton_temporal_loop_has_exact_emission_identity():
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.emit import emit_program
    _, _, lowered, neutral = synthetic(temporal=True)
    occurrence, = lowered.loop_occurrences
    assert occurrence.source.start == 3 and occurrence.source.extent == 1
    assert occurrence.neutral is neutral.items[0]
    assert occurrence.neutral._start == 3 and occurrence.neutral.trips == 1
    emitted = emit_program(neutral, backend.load().sight, residency=1)
    loop, = emitted.loop_emissions
    assert loop.neutral is occurrence.neutral
    assert not emitted.ordinary.gaps


@needs_tilesight
def test_internal_global_read_is_not_labeled_external_input():
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.emit import emit_program
    from tilesight_for_tilelang.semantics.ordinary_consumption import audit_ordinary_consumption
    source, ordinary, lowered, neutral = synthetic()
    emitted = emit_program(neutral, backend.load().sight, residency=1)
    ledger = audit_ordinary_consumption(source, ordinary, lowered, neutral, emitted)
    assert not ledger.gaps
    reads = [r for r in ledger.accesses if r.occurrence.region.access.mode == "read"]
    assert len(reads) == 2
    assert reads[0].boundary and not reads[1].boundary
    assert reads[1].basis == "ordered_collective_read" and reads[1].relation_ids


@needs_tilesight
@pytest.mark.parametrize("fault", ["missing_shared_writer", "reverse_target", "missing_target", "missing_operand"])
def test_physical_obligations_cannot_be_erased(fault):
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.emit import emit_program
    from tilesight_for_tilelang.semantics.ordinary_consumption import audit_ordinary_consumption
    _, captured, adapter, source, ordinary, lowered = intake("sum")
    neutral = lowered.prepare(captured, adapter)
    neutral.ordinary_interpretation = ordinary
    if fault == "reverse_target":
        neutral.items.reverse()
    emitted = emit_program(neutral, backend.load().sight, residency=1,
                           mechanisms=captured.device.mechanisms)
    if fault == "missing_shared_writer":
        cell, = ordinary.summary.cells
        case, = cell.summary.cases
        changed = replace(case, transfer=replace(case.transfer,
                          dependencies=case.transfer.dependencies[1:]))
        summary = replace(ordinary.summary, cells=(replace(cell, summary=replace(cell.summary, cases=(changed,))),))
        ordinary = replace(ordinary, summary=summary)
    elif fault == "missing_target":
        emitted = replace(emitted, ordinary=replace(emitted.ordinary, product_sites=()))
    elif fault == "missing_operand":
        cell, = ordinary.summary.cells
        ordinary = replace(ordinary, summary=replace(ordinary.summary, cells=(
            replace(cell, physical_accesses=cell.physical_accesses[1:]),)))
    ledger = audit_ordinary_consumption(source, ordinary, lowered, neutral, emitted)
    assert ledger.gaps
    if fault == "missing_shared_writer":
        assert "ordinary_physical_read_not_covered" in ledger.gaps
    if fault == "missing_operand":
        assert "ordinary_physical_inventory_not_consumed" in ledger.gaps


@needs_tilesight
def test_temporal_physical_coverage_is_not_claimed_from_space_alone():
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.emit import emit_program
    from tilesight_for_tilelang.semantics.ordinary_consumption import audit_ordinary_consumption
    source, ordinary, lowered, neutral = synthetic(temporal=True, trips=3)
    emitted = emit_program(neutral, backend.load().sight, residency=1)
    ledger = audit_ordinary_consumption(source, ordinary, lowered, neutral, emitted)
    assert "ordinary_temporal_physical_coverage_pending" in ledger.gaps


@needs_tilesight
@pytest.mark.parametrize("name,omit_operand", [("gelu", False), ("sum", False), ("sum", True)])
def test_recursive_profile_report_bundle(name, omit_operand, monkeypatch, tmp_path):
    import json
    from tilesight_for_tilelang import api
    from tilesight_for_tilelang.report import write_bundle
    from tilesight_for_tilelang.semantics.dependencies.queue_input import interpret_queues
    from tilesight_for_tilelang.semantics.ordinary_consumption import audit_ordinary_consumption
    inventory = []
    def translate_recursive(captured, bindings, *, progress=None):
        walker = _Walker(captured.planned, captured, bindings, progress=progress)
        forbid_old_visitor(walker)
        context = walker.env.fork()
        adapter, source = collect(walker, walker.structure.statement)
        ordinary = interpret_ordinary(source)
        if omit_operand:
            cell, = ordinary.summary.cells
            ordinary = replace(ordinary, summary=replace(ordinary.summary, cells=(
                replace(cell, physical_accesses=cell.physical_accesses[1:]),)))
        lowered = lower_ordinary(source, ordinary, adapter)
        assert not lowered.gaps
        neutral = lowered.prepare(captured, adapter)
        neutral.ordinary_interpretation = ordinary
        neutral.queue_interpretation = interpret_queues(
            walker.structure, context, walker._events(), source=source)
        inventory.append((source, ordinary, lowered))
        return neutral
    monkeypatch.setattr(api, "translate", translate_recursive)
    real_emit, real_analyze = api.emit_program, api.backend.analyze
    calls = []
    def checked_emit(neutral, sight, **options):
        emitted = real_emit(neutral, sight, **options)
        source, ordinary, lowered = inventory[0]
        ledger = audit_ordinary_consumption(source, ordinary, lowered, neutral, emitted)
        assert not ledger.gaps, ledger.gaps
        calls.append("consumption")
        return emitted
    def analyze(*args, **kwargs):
        assert "consumption" in calls
        calls.append("analysis")
        return real_analyze(*args, **kwargs)
    monkeypatch.setattr(api, "emit_program", checked_emit)
    monkeypatch.setattr(api.backend, "analyze", analyze)
    if omit_operand:
        with pytest.raises(AssertionError, match="ordinary_physical_inventory_not_consumed"):
            api.profile_request(example_request(name))
        assert "analysis" not in calls
        return
    profile = api.profile_request(example_request(name))
    assert profile.status == "complete", profile.refusal
    source, ordinary, lowered = inventory[0]
    ledger = audit_ordinary_consumption(source, ordinary, lowered, profile.program, profile.emitted)
    assert not ledger.gaps
    assert calls[0] == "consumption"
    expected = {"gelu": 67.970, "sum": 36.049}
    assert profile.estimate.kernel_body_s * 1e6 == pytest.approx(expected[name], rel=1e-4)
    paths = write_bundle(profile, tmp_path)
    assert {"json", "html", "perfetto"} <= set(paths)
    assert any(key.startswith("table:") for key in paths)
    assert all(path.stat().st_size > 0 for path in paths.values())
    assert json.loads(paths["json"].read_text())["status"] == "complete"
    assert isinstance(json.loads(paths["perfetto"].read_text())["traceEvents"], list)
