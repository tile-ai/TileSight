"""Launch-only CTA policy: no branch/value facts are available to this step."""
from types import SimpleNamespace
import pytest
from tilesight_for_tilelang.frontend.contracts import Fact
from tilesight_for_tilelang.frontend.scenario_cta import bind_cta_zero


def module(*domains):
    return SimpleNamespace(contexts={'launch': SimpleNamespace(axes=[
        dict(axis_id=name, kind='CTA', lower=Fact.known(lower), extent=extent)
        for name, lower, extent in domains])})


def test_multidimensional_launch_uses_zero_and_preserves_extents():
    m = module(('bx', 0, Fact.known(128)), ('by', 0, Fact.known(32)))
    binding, status, reason, axes = bind_cta_zero(m)
    assert binding == {'bx': 0, 'by': 0}
    assert status == 'selected' and reason is None
    assert [a['extent'].value for a in axes.values()] == [128, 32]
    assert not hasattr(m, 'expressions')  # Launch binding needs no expression graph.


@pytest.mark.parametrize('lower,extent,status,reason', [
    (0, Fact.known(0), 'inactive', 'empty_cta_launch_domain'),
    (0, Fact.known(-1), 'unresolved', 'cta_launch_domain_invalid'),
    (1, Fact.known(4), 'unresolved', 'representative_cta_zero_outside_launch'),
    (0, Fact.unresolved('input_extent'), 'unresolved', 'cta_launch_domain_unresolved'),
])
def test_unavailable_cta_zero_is_not_replaced(lower, extent, status, reason):
    binding, state, why, _ = bind_cta_zero(module(('bx', lower, extent)))
    assert binding == {} and state == status and why == reason


def test_no_launch_axes_needs_no_representative_binding():
    assert bind_cta_zero(module()) == ({}, 'selected', None, {})
