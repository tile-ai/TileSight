"""Run separately from original-backend tests: imports one pinned integration checkout."""
import os
import pytest

pytestmark = pytest.mark.skipif(not os.environ.get('TILESIGHT_EVENT_SOURCE_ROOT'),
                                reason='requires isolated event-provider checkout')


def test_event_backend_consumes_shared_service_and_completion():
    from tilesight_for_tilelang.backend import load
    from test_shared_bank_service import check_real_cost_consumption
    check_real_cost_consumption(load(schedule_backend='event_timeline'), 'event_timeline')


def test_real_analyze_reuses_costs_composition_and_exact_completion_trace(monkeypatch):
    from tilesight_for_tilelang import backend
    ts = backend.load(schedule_backend='event_timeline')
    s = ts.sight
    from tilesight.modeling.ir import Timing, ResourceTiming
    from tilesight_for_tilelang.scheduling.tilesight_adapter import analyze
    a = s.Sync('a', actor='p', timing=Timing(5e-6, (ResourceTiming('cuda', 2e-6),)))
    b = s.Sync('b', actor='c', timing=Timing(4e-6, (ResourceTiming('cuda', 4e-6),)))
    c = s.Sync('c', actor='c', timing=Timing(1e-6))
    pipeline = s.Pipeline((s.Actor('p', (a,), sequence=()), s.Actor('c', (b,c), sequence=())),
        dependencies=(s.Dependency(s.EventRef('a','start'), s.EventRef('b','start')),
                      s.Dependency(s.EventRef('b','done'), s.EventRef('c','start'))))
    program = s.Program(name='test', launches=(s.Launch('main', s.Loop('k', 1, pipeline),
                                        work_axes=(s.WorkAxis('x', 1),), threads=32, residency=1),))
    arch, settings = backend.arch(ts), backend.options(ts)
    ordinary = ts.sight.analyze(program, arch, options=settings)
    def forbidden(*args, **kwargs):
        raise AssertionError('event backend entered periodic lower bounds/search')
    monkeypatch.setattr('tilesight.modeling.native_executor.compute_lower_bounds', forbidden)
    monkeypatch.setattr('tilesight.modeling.native_executor._axis_dag', forbidden)
    result, traces = analyze(program, ts, arch, options=settings, schedule_backend='event_timeline')
    assert result.launches['main'].kernel_body_s == pytest.approx(7e-6)
    assert result.program.total_s - result.launches['main'].kernel_body_s == pytest.approx(
        ordinary.program.total_s - ordinary.launches['main'].kernel_body_s)
    assert result.program.traffic_total == ordinary.program.traffic_total
    assert result.input_digest != ordinary.input_digest
    rows = {e['operation']:e for e in traces[0]['executions']}
    assert rows['b']['execute'] == pytest.approx(2e-6)
    assert rows['b']['done'] == pytest.approx(6e-6)
    assert rows['c']['launch'] == pytest.approx(6e-6)
    assert all(g.ii is None for _, region in result.regions.items() for g in region.groups)
    assert result.regions['main/k'].boundary_policy == 'finite_domain'
    from tilesight.modeling.program.perfetto import perfetto_trace
    trace = perfetto_trace(result)
    assert trace['traceEvents']


def test_explicit_actor_sequence_includes_cyclic_return():
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.scheduling.tilesight_adapter import analyze
    ts = backend.load(schedule_backend='event_timeline')
    s = ts.sight
    from tilesight.modeling.ir import Timing
    a, b = s.Sync('a', actor='p', timing=Timing(1e-6)), s.Sync('b', actor='p', timing=Timing(2e-6))
    pipeline = s.Pipeline((s.Actor('p', (a,b), sequence=(('a',0),('b',0)), order='completion'),))
    program = s.Program(launches=(s.Launch('main', s.Loop('k',3,pipeline),
                              work_axes=(s.WorkAxis('x',1),), threads=32,residency=1),))
    result, traces = analyze(program, ts, backend.arch(ts), options=backend.options(ts), schedule_backend='event_timeline')
    assert result.launches['main'].kernel_body_s == pytest.approx(9e-6)
    events = {(e['operation'],e['iteration']):e for e in traces[0]['executions']}
    assert events['a',1]['launch'] == pytest.approx(events['b',0]['done'])


def test_joint_reanalysis_preserves_selected_engine_and_program(monkeypatch):
    from types import SimpleNamespace as NS
    from tilesight_for_tilelang.semantics.program_binding.analysis import BoundAnalysis, reanalyze_bound
    from tilesight_for_tilelang import backend
    ts = backend.load(schedule_backend='event_timeline')
    program = ts.sight.Program(name='reuse', launches=(ts.sight.Launch('launch',
        ts.sight.Sequence((ts.sight.Sync('noop'),)),
        work_axes=(ts.sight.WorkAxis('x', 1),), threads=32),))
    baseline = BoundAnalysis('digest', program=program, result=object(), schedule_backend='event_timeline',
                             timeline_options={'timeout_s': 30})
    calls = []
    def selected(p, selected_ts, arch, **kwargs):
        calls.append((p, kwargs))
        return NS(), ('new_timeline',)
    monkeypatch.setattr('tilesight_for_tilelang.scheduling.tilesight_adapter.analyze', selected)
    from tilesight.modeling.program.options import Context
    context = Context()
    table = NS(digest='digest', policy=NS(missing_traffic_policy=None), launch=NS(name='launch', resources=None))
    output = reanalyze_bound(table, baseline, ts, backend.arch(ts), context)
    assert calls[0][0] is program and calls[0][1]['context'] is context
    assert calls[0][1]['schedule_backend'] == 'event_timeline'
    assert output.timelines == ('new_timeline',) and baseline.timelines == ()


def test_real_joint_with_synthetic_clocks_traffic_and_residency(monkeypatch, tmp_path):
    # Reuse the existing measurement-association assertions; only scheduling differs.
    pytest.importorskip('tilelang')
    import test_staged_joint_backend as shared
    original = shared.profile_staged_request
    profiles = []
    def event_profile(*args, **kwargs):
        profile = original(*args, **kwargs, schedule_backend='event_timeline')
        profiles.append(profile)
        return profile
    monkeypatch.setattr(shared, 'profile_staged_request', event_profile)
    shared.test_real_public_program_reanalysis_without_reparsing(monkeypatch, tmp_path)
    assert profiles[0].binding.schedule_backend == 'event_timeline'


def test_traffic_cache_preserves_results_and_isolates_launches_groups_and_runs(monkeypatch):
    import functools
    from dataclasses import replace
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.progress import fact
    from tilesight_for_tilelang.scheduling.tilesight_adapter import analyze

    ts = backend.load(schedule_backend='event_timeline')
    from tilesight.modeling.ir import Timing
    s = ts.sight
    units = s.WorkUnits(
        groups=(('short', s.WorkGroup(loop_trip_counts=(('k', 2),))),
                ('long', s.WorkGroup(loop_trip_counts=(('k', 5),)))),
        order=(s.WorkRun('short', 1), s.WorkRun('long', 1)))

    def launch(name, size):
        # Reuse loop/op IDs across launches, with different byte totals.
        body = s.Sequence((
            s.Load('read', 'smem', 'register', engine='ldst', bytes=size, timing=Timing(1e-6)),
            s.Store('write', 'register', 'smem', engine='ldst', bytes=size * 2, timing=Timing(2e-6))))
        return s.Launch(name, s.Loop('k', s.FromWorkGroup(), body),
                        work_axes=(s.WorkAxis('x', 2),), work_units=units, threads=32, residency=1)

    program = s.Program(launches=(launch('first', 128), launch('second', 256)))
    settings = replace(backend.options(ts), cache_bound_policy='scenarios')
    decorate = functools.lru_cache
    caches = []

    def observed_cache(*args, **kwargs):
        def wrap(fn):
            cached = decorate(*args, **kwargs)(fn)
            if fn.__name__ == '_traffic_under':
                caches.append(cached)
            return cached
        return wrap

    monkeypatch.setattr(functools, 'lru_cache', observed_cache)
    cached, _ = analyze(program, ts, backend.arch(ts), options=settings, schedule_backend='event_timeline')
    # Two launches, each in the conservative and low cache scenarios.
    assert len(caches) == 4
    assert all(c.cache_info().hits > 0 for c in caches)
    assert all(c.cache_info().misses == c.cache_info().currsize for c in caches)
    assert cached.launches['first'].traffic_total != cached.launches['second'].traffic_total
    groups = cached.regions['first/k'].groups
    assert groups[0].traffic_total != groups[1].traffic_total

    def uncached(*args, **kwargs):
        def wrap(fn):
            return fn if fn.__name__ == '_traffic_under' else decorate(*args, **kwargs)(fn)
        return wrap

    monkeypatch.setattr(functools, 'lru_cache', uncached)
    baseline, _ = analyze(program, ts, backend.arch(ts), options=settings, schedule_backend='event_timeline')
    assert fact(cached) == fact(baseline)

    monkeypatch.setattr(functools, 'lru_cache', observed_cache)
    again, _ = analyze(program, ts, backend.arch(ts), options=settings, schedule_backend='event_timeline')
    assert len(caches) == 8  # No cache survives into a later analysis.
    assert fact(again) == fact(cached)
    ts.sight.analyze(program, backend.arch(ts), options=settings)
    assert len(caches) == 8  # Default scheduling does not install the traffic cache.
