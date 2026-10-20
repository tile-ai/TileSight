"""Role-local element counting consumes recorded domains, not actor names."""
from dataclasses import replace

import pytest
from conftest import needs_tilelang
from test_access_facts import fixture
from test_vocabulary_adapter import collect, forbid_old_visitor, launch, nodes
from tilesight_for_tilelang.semantics.dependencies.domains import with_range
from tilesight_for_tilelang.semantics.dependencies.ordinary_input import aggregate_leaf, aggregate_element_work

pytestmark = needs_tilelang


def role_input(*, source_result=False):
    t, walker = fixture()
    bx, tx, i = (t.Var(n, 'int32') for n in ('bx', 'tx', 'i'))
    a = t.decl_buffer((16,), 'float32', name='a')
    b = t.decl_buffer((16,), 'float32', name='b')
    body = t.For(i, 0, 16, t.ForKind.PARALLEL,
        t.BufferStore(b, t.BufferLoad(a, [i]) + t.FloatImm('float32', 1), [i]))
    stmt = launch(t, bx, 'blockIdx.x', 1, launch(t, tx, 'threadIdx.x', 64,
        t.IfThenElse(tx >= 32, body, None)))
    forbid_old_visitor(walker)
    adapter, source = collect(walker, stmt)
    if source_result:
        return adapter, source
    outer = next(n for n in nodes(source.root) if n.kind == 'loop' and not n.domain.empty)
    leaf = next(n for n in nodes(outer) if n.products)
    event = source.event_for(leaf.source, leaf.products[0])
    return adapter, outer, leaf, (outer.introduced_axis,), event


def test_element_projection_uses_existing_exact_product_keys():
    _, source = role_input(source_result=True)
    result = aggregate_element_work(source)
    assert not result.gaps
    assert {p.key for p in result.products} == set(source.originals)
    assert all(p.original is source.originals[p.key] and len(p.consumed_axes) == 1
               for p in result.products)
    assert not any(n.products and n.kind != 'aggregate_tile' for n in nodes(result.root))


@pytest.mark.parametrize('name', ['gemm', 'gqa'])
def test_real_ws_projection_retains_unaggregated_tile_and_effect_nodes(name):
    from conftest import example_request
    from tilesight_for_tilelang.entry import resolve
    from tilesight_for_tilelang.capture import capture
    from tilesight_for_tilelang.semantics.analyze import _Walker
    request = example_request(name)
    resolved = resolve(request)
    cap = capture(resolved.prim_func, target_arch=request.target_arch,
                  pass_configs=dict(resolved.pass_configs))
    walker = _Walker(cap.planned, cap, request.bindings)
    forbid_old_visitor(walker)
    _, source = collect(walker, walker.structure.statement)
    result = aggregate_element_work(source)
    assert not result.gaps
    assert result.products
    assert all(p.consumed_axes and p.original is source.originals[p.key]
               for p in result.products)
    original_nodes = list(nodes(source.root))
    projected_nodes = list(nodes(result.root))
    # These are intentionally outside the aggregation contract. Neither the
    # outstanding protocol effects nor their exact invocation identities move.
    events = {e.event_id: e for group in source.events.values() for e in group}
    untouched = [n for n in original_nodes if any(events[eid].effects for eid in n.event_ids)
                 or any(p.kind == 'gemm' or p.engine == 'tma' for p in n.products)]
    assert untouched
    for original in untouched:
        projected, = [n for n in projected_nodes if n.event_ids == original.event_ids
                      and n.source == original.source]
        assert projected.gaps == original.gaps
        assert len(projected.products) == len(original.products)
        assert all(a is b for a, b in zip(projected.products, original.products))


def test_role_aggregation_preserves_work_and_declared_launch():
    adapter, outer, leaf, axes, event = role_input()
    assert event.participation.physical_threads == (32, 64)
    for original in leaf.products:
        single = replace(leaf, products=(original,))
        assert aggregate_leaf(single, outer, axes, event, store_group=True)[0] is None
        result, reason = aggregate_leaf(single, outer, axes, event,
            store_group=True, role_domain=outer.domain)
        assert not reason and result is not None
        assert result.products[0].ops == original.ops
        assert [a.executed_elements for a in result.products[0].accesses] == [
            a.executed_elements for a in original.accesses]
        assert all(a.participation.physical_threads == (32, 64)
                   and not a.participation.logical_lanes for a in result.products[0].accesses)
    assert adapter.launch_axes['threadIdx.x'].extent == 64


@pytest.mark.parametrize('fault', ['outer_interval', 'leaf_interval', 'event_interval',
    'access_interval', 'event_binding', 'access_binding', 'predicate', 'selection', 'element',
    'leaf_empty', 'outer_empty', 'role_empty'])
def test_role_aggregation_does_not_admit_mismatched_domains(fault):
    from tilelang import tvm
    _, outer, leaf, axes, event = role_input()
    role = outer.domain
    product = leaf.products[0]
    thread = next(a for a in role.axes if a.physical_tag == 'threadIdx.x')
    if fault == 'leaf_empty':
        leaf = replace(leaf, domain=replace(leaf.domain, empty=True))
    elif fault == 'outer_empty':
        outer = replace(outer, domain=replace(outer.domain, empty=True))
    elif fault == 'role_empty':
        role = replace(role, empty=True)
    elif fault == 'outer_interval':
        outer = replace(outer, domain=with_range(outer.domain, thread.variable, 0, 32))
    elif fault == 'leaf_interval':
        leaf = replace(leaf, domain=with_range(leaf.domain, thread.variable, 0, 32))
    elif fault.startswith('event_'):
        changes = ({'physical_threads': (0, 32)} if fault == 'event_interval' else
                   {'physical_binding': tvm.tirx.Var(thread.variable.name, thread.variable.dtype)})
        event = replace(event, participation=replace(event.participation, **changes))
    elif fault in ('access_interval', 'access_binding', 'predicate', 'selection'):
        access = product.accesses[0]
        changes = {
            'access_interval': {'physical_threads': (0, 32)},
            'access_binding': {'physical_binding': tvm.tirx.Var(thread.variable.name, thread.variable.dtype)},
            'predicate': {'predicate_expressions': ()},
            'selection': {'thread_selection': (0, 2, 1)},
        }[fault]
        product = replace(product, accesses=(replace(access,
            participation=replace(access.participation, **changes)),) + product.accesses[1:])
    else:
        leaf = replace(leaf, domain=with_range(leaf.domain, axes[0].variable, 0, 8))
    result, reason = aggregate_leaf(replace(leaf, products=(product,)), outer, axes, event,
                                   store_group=True, role_domain=role)
    assert result is None and reason


@pytest.mark.parametrize('field,value', [('ring', ('slot', 2)), ('engine', 'cp_async')])
def test_role_domain_does_not_grant_asynchronous_completion(field, value):
    _, outer, leaf, axes, event = role_input()
    product = replace(leaf.products[0], **{field: value})
    result, reason = aggregate_leaf(replace(leaf, products=(product,)), outer, axes, event,
                                   store_group=True, role_domain=outer.domain)
    assert result is None and reason == 'ordinary_completion_basis_not_interpreted'
