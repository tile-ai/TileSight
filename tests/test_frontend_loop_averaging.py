"""Retained-loop means belong to S6; source domains and total work stay exact."""
from math import prod
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind
from tilesight_for_tilelang.frontend.contracts import payload
from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
from tilesight_for_tilelang.frontend.assembly.structure import translate, integer
from tilesight_for_tilelang.frontend.dependency.work import quantities

pytestmark = needs_tilelang


def verify_work(source, result):
    plan = result.dependency_plan
    tree = translate(plan.structure, plan.regions)
    assert not tree.requirements, tree.requirements
    for eid, rid in tree.event_regions.items():
        event = plan.regions[rid].events[eid]
        axes = tree.enclosing_axes[eid]
        values, pending = quantities(result, event, axes)
        assert not pending, pending
        repeat = prod(integer(a['extent']) for a in axes)
        for (quantity, value), ref in zip(values, event.work_profile_refs):
            assert value * repeat == pytest.approx(float(source.work_profiles[ref]['total'].value))
    return tree


def test_three_minus_outer_coordinate_is_fixed_without_unrolling_outer_or_main():
    _, t = api()
    d, k = [t.Var(n, 'int32') for n in ('d', 'k')]
    a = t.decl_buffer((8,), 'float32', scope='local')
    body = t.For(d, 0, 3, t.ForKind.SERIAL, t.SeqStmt([
        t.BufferStore(a, 2.0, [7]),
        t.For(k, 0, 3-d, t.ForKind.SERIAL, t.BufferStore(a, 1.0, [k]))]))
    source = bind(body)
    before = payload(source)
    result = analyze_dependencies(source)
    assert payload(source) == before
    main = next(r for r in result.dependency_plan.regions.values() if r.kind == 'pipeline')
    assert integer(main.axis['extent']) == 2
    assert str(main.axis['source_extent'].value) == '3 - d'
    assert main.boundary['loop_count_model']['total_round_count'] == 6
    assert any(e.distance == 1 for e in main.constraints)
    assert all(not e.inner_iterations and not e.bindings for e in main.events.values())
    assert any(str(a.offsets[0]) == 'k' for e in main.events.values() for a in e.accesses)
    assert result.dependency_plan.structure['kind'] == 'serial_loop'
    verify_work(source, result)


def test_nested_outer_domains_are_weighted_by_actual_invocations():
    _, t = api()
    b, d, k = [t.Var(n, 'int32') for n in ('b', 'd', 'k')]
    a = t.decl_buffer((1,), 'float32', scope='local')
    source = bind(t.For(b, 0, 2, t.ForKind.SERIAL,
        t.For(d, 0, 2+2*b, t.ForKind.SERIAL,
            t.For(k, 0, 6*d+2, t.ForKind.SERIAL, t.BufferStore(a, 1.0, [0])))))
    result = analyze_dependencies(source)
    models = result.dependency_plan.policy['loop_count_models']
    assert sorted((m['invocation_count'], m['total_round_count']) for m in models.values()) == [(2,6),(6,54)]
    main = next(r for r in result.dependency_plan.regions.values() if r.kind == 'pipeline')
    assert integer(main.axis['extent']) == 9  # mean-of-means would incorrectly give 8
    verify_work(source, result)


def test_nonintegral_mean_is_reported_without_rounding_or_cost_rescaling():
    _, t = api()
    d, k = [t.Var(n, 'int32') for n in ('d', 'k')]
    a = t.decl_buffer((1,), 'float32', scope='local')
    result = analyze_dependencies(bind(t.For(d,0,100,t.ForKind.SERIAL,
        t.For(k,0,100-d,t.ForKind.SERIAL,t.BufferStore(a,1.0,[0])))))
    main = next(r for r in result.dependency_plan.regions.values() if r.kind == 'pipeline')
    assert integer(main.axis['extent']) is None
    assert any(r['code'] == 'loop_mean_nonintegral' and r['numerator'] == 101
               and r['denominator'] == 2 for r in main.requirements)


def test_zero_length_invocations_are_included_in_average():
    _, t = api()
    d, k = [t.Var(n, 'int32') for n in ('d', 'k')]
    a = t.decl_buffer((1,), 'float32', scope='local')
    source = bind(t.For(d,0,3,t.ForKind.SERIAL,
        t.For(k,0,d,t.ForKind.SERIAL,t.BufferStore(a,1.0,[0]))))
    result = analyze_dependencies(source)
    main = next(r for r in result.dependency_plan.regions.values() if r.kind == 'pipeline')
    assert integer(main.axis['extent']) == 1
    verify_work(source, result)


def test_large_outer_loop_is_never_cap16():
    _, t = api()
    d, k = [t.Var(n, 'int32') for n in ('d', 'k')]
    a = t.decl_buffer((1,), 'float32', scope='local')
    source = bind(t.For(d,0,101,t.ForKind.SERIAL,
        t.For(k,0,101-d,t.ForKind.SERIAL,t.BufferStore(a,1.0,[0]))))
    result = analyze_dependencies(source)
    assert integer(result.dependency_plan.structure['axis']['extent']) == 101
    main = next(r for r in result.dependency_plan.regions.values() if r.kind == 'pipeline')
    assert integer(main.axis['extent']) == 51
    assert len(main.events) < 16
    assert all(not e.inner_iterations for e in main.events.values())
    verify_work(source, result)


@pytest.mark.parametrize('rounds,replicas', [(4,4),(32,16)])
def test_inner_count_depending_on_main_axis_is_averaged_without_main_expansion(rounds, replicas):
    _, t = api()
    k, j = [t.Var(n, 'int32') for n in ('k','j')]
    a = t.decl_buffer((64,), 'float32', scope='local')
    source = bind(t.For(k,0,rounds,t.ForKind.SERIAL,
        t.For(j,0,k+1,t.ForKind.SERIAL,t.BufferStore(a,1.0,[j])),
        annotations={'tl_pipelined_num_stages':2}))
    result = analyze_dependencies(source)
    main = next(r for r in result.dependency_plan.regions.values() if r.kind == 'pipeline')
    assert not main.requirements, main.requirements
    assert integer(main.axis['extent']) == rounds
    stores = [e for e in main.events.values() if source.operations[e.operation_ref].semantics['opcode']=='buffer_store']
    assert len(stores) == replicas
    assert all(not e.bindings and e.inner_iterations[0]['variable_count'] for e in stores)
    total = 0
    for event in stores:
        values, pending = quantities(result,event,(main.axis,))
        assert not pending, pending
        total += values[0][1] * rounds
    assert total == pytest.approx(4 * rounds * (rounds+1)/2)
