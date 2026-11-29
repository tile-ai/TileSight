"""Resident scheduling contracts at the real Program/oracle boundary."""
import os
from dataclasses import replace

import pytest

pytestmark = pytest.mark.skipif(not os.environ.get('TILESIGHT_EVENT_SOURCE_ROOT'),
                               reason='requires isolated event-provider checkout')


def fixture_program(units, residency=2, *, extra=0.):
    from tilesight_for_tilelang import backend
    ts = backend.load(schedule_backend='event_timeline')
    from tilesight.modeling.ir import Timing, ResourceTiming
    s = ts.sight
    load = s.Sync('load', actor='producer', timing=Timing(3e-6 + extra,
        (ResourceTiming('mem', 3e-6),)))
    compute = s.Sync('compute', actor='consumer', timing=Timing(5e-6,
        (ResourceTiming('compute', 5e-6),)))
    body = s.Sequence((load, compute))
    p = s.Program(launches=(s.Launch('main', body,
        work_axes=(s.WorkAxis('x', units),), threads=32, residency=residency),))
    return ts, p


def run(ts, p, **changes):
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.scheduling.tilesight_adapter import analyze
    return analyze(p, ts, backend.arch(ts), options=replace(backend.options(ts), **changes),
                   schedule_backend='event_timeline')


def test_cta_sequences_overlap_without_losing_local_order_or_work():
    from tilesight_for_tilelang import backend
    ts, p = fixture_program(2)
    result, traces = run(ts, p)
    # CTA0: load 0..3, compute 3..8; CTA1: load 3..6, compute 8..13.
    assert result.launches['main'].kernel_body_s == pytest.approx(13e-6)
    group = next(t for t in traces if t.get('kind') == 'resident_group')
    assert group['cta_completion_s'] == pytest.approx((8e-6, 13e-6))
    ordinary = ts.sight.analyze(p, backend.arch(ts), options=backend.options(ts))
    assert result.program.traffic_total == ordinary.program.traffic_total
    assert result.ops == ordinary.ops  # scheduling replicas do not multiply workload
    assert result.launches['main'].total_s - result.launches['main'].kernel_body_s == pytest.approx(
        ordinary.launches['main'].total_s - ordinary.launches['main'].kernel_body_s)


def test_residency_one_keeps_original_spatial_result():
    from tilesight_for_tilelang import backend
    ts, p = fixture_program(400, residency=1)
    result, traces = run(ts, p)
    ordinary = ts.sight.analyze(p, backend.arch(ts), options=backend.options(ts))
    assert result.launches['main'].kernel_body_s == ordinary.launches['main'].kernel_body_s
    assert not any(t.get('kind') == 'resident_group' for t in traces)


def test_partial_group_and_tail_use_actual_cta_count():
    from tilesight_for_tilelang import backend
    ts, p = fixture_program(1)
    single, traces = run(ts, p)
    assert single.launches['main'].kernel_body_s == pytest.approx(8e-6)
    assert traces[-1]['resident_ctas'] == 1
    sms = backend.arch(ts).sm_count
    ts, p = fixture_program(sms * 2 + 1)
    tail, traces = run(ts, p, tail_policy='tail_active_sms')
    assert tail.launches['main'].kernel_body_s == pytest.approx(21e-6)
    assert {t['resident_ctas'] for t in traces if t.get('kind') == 'resident_group'} == {1, 2}
    assert traces[-1]['active_sms'] == 1


def test_fixed_completion_latency_is_not_divided_by_residency():
    ts, p = fixture_program(2, extra=8e-6)
    result, traces = run(ts, p)
    # First load completes at 11, second at 14; compute at 11..16 and 16..21.
    assert result.launches['main'].kernel_body_s == pytest.approx(21e-6)
    assert traces[-1]['cta_completion_s'] == pytest.approx((16e-6, 21e-6))


def test_pipeline_carries_and_serial_entry_exit_remain_cta_local():
    from tilesight_for_tilelang import backend
    ts, _ = fixture_program(2)
    s = ts.sight
    from tilesight.modeling.ir import Timing, ResourceTiming
    from tilesight_for_tilelang.scheduling.resident import cta_template, simulate_group
    from types import SimpleNamespace as NS
    a = s.Sync('a', actor='p', timing=Timing(2., (ResourceTiming('mem', 1.),)))
    b = s.Sync('b', actor='c', timing=Timing(3., (ResourceTiming('compute', 3.),)))
    pipeline = s.Pipeline((s.Actor('p', (a,), sequence=()), s.Actor('c', (b,), sequence=())),
        dependencies=(s.Dependency(s.EventRef('a','done'), s.EventRef('b','start')),),
        carries=(s.Carry('return', s.EventRef('b','done'), s.EventRef('a','start'), distance=1),))
    pre, post = s.Sync('pre', timing=Timing(4.)), s.Sync('post', timing=Timing(6.))
    body = s.Loop('k', 3, pipeline, prologue=pre, epilogue=post)
    costs = {o.op_id: NS(timing=o.timing) for o in (a,b,pre,post)}
    bound = NS(binding=NS(trip_counts=(('k',3),)), cost=costs.__getitem__)
    template = cta_template(body, bound, timeout_s=30)
    result = simulate_group((template,template), timeout_s=30)
    rows = {e.operation:e for e in result.executions}
    for c in range(2):
        prefix = 'cta%04d/cta/' % c
        assert rows[prefix+'body/a@0'].launch >= 4
        for i in range(1,3):
            assert rows[prefix+'body/a@'+str(i)].launch >= rows[prefix+'body/b@'+str(i-1)].done
        assert rows[prefix+'epilogue/post'].launch >= rows[prefix+'body/b@2'].done
    assert sum(r[-1] for r in result.reservations) == 2 * 3 * 4


def test_mixed_work_groups_bind_their_own_loop_counts_and_tail_context(monkeypatch):
    from tilesight_for_tilelang import backend
    ts, _ = fixture_program(2)
    s = ts.sight
    from tilesight.modeling.program.generic_oracle import GenericOracle
    sms = backend.arch(ts).sm_count
    units = s.WorkUnits(groups=(
        ('short', s.WorkGroup(loop_trip_counts=(('k', 2),))),
        ('long', s.WorkGroup(loop_trip_counts=(('k', 5),)))),
        order=(s.WorkRun('short', sms * 2), s.WorkRun('long', 1)))
    read = s.Load('read', 'global', 'register', engine='ldst', bytes=4096,
                  latency_extra_s=350e-9)
    p = s.Program(launches=(s.Launch('main', s.Loop('k', s.FromWorkGroup(), read),
        work_axes=(s.WorkAxis('x', sms * 2 + 1),), work_units=units, threads=32, residency=2),))
    original = GenericOracle.bind
    bindings = []

    def observed(self, sites, binding, cache_view):
        bound = original(self, sites, binding, cache_view)
        bindings.append((binding, bound.cost('read')))
        return bound

    monkeypatch.setattr(GenericOracle, 'bind', observed)
    result, traces = run(ts, p, tail_policy='tail_active_sms', missing_traffic_policy='assume_miss')
    single = [(b, c) for b, c in bindings if b.wave.residency == 1]
    assert {(b.group_id, b.wave.active_sms, dict(b.trip_counts)['k']) for b, _ in single} == {
        ('short', sms, 2), ('long', 1, 5)}
    assert all(c.latency_extra_s == 350e-9 for _, c in single)
    groups = [t for t in traces if t.get('kind') == 'resident_group']
    assert {t['work_group_ids'] for t in groups} == {('short', 'short'), ('long',)}
    assert result.ops['main/k/read'].count == sms * 2 * 2 + 5


def test_serial_loop_with_empty_body_iterations_keeps_prologue_epilogue():
    from types import SimpleNamespace as NS
    from tilesight_for_tilelang.scheduling.resident import cta_template, simulate_group
    ts, _ = fixture_program(1)
    from tilesight.modeling.ir import Timing
    s = ts.sight
    pre, body, post = (s.Sync(n, timing=Timing(t)) for n,t in [('pre',2.),('body',100.),('post',3.)])
    loop = s.Loop('k', 0, body, prologue=pre, epilogue=post)
    bound = NS(binding=NS(trip_counts=(('k',0),)), cost=lambda name:NS(timing={'pre':pre,'body':body,'post':post}[name].timing))
    template = cta_template(loop, bound, timeout_s=10)
    result = simulate_group((template,template), timeout_s=10)
    assert result.total == 5
    assert all('/body' not in e.operation for e in result.executions)
