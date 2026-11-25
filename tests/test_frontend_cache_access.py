"""Cache identity keeps launch axes without changing scenario/work facts."""
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
from conftest import needs_tilelang, example_request
from tilesight_for_tilelang.frontend.contracts import Fact, Operand
from tilesight_for_tilelang.semantics.model_facts import Access

pytestmark = needs_tilelang


def fixture(*, normalized=False):
    from tilelang import tvm
    t = tvm.tirx
    bx, by, k, slot = [t.Var(n, 'int32') for n in ('bx', 'by', 'k', 'slot')]
    def axis(sid, kind, count, tag=None):
        return dict(axis_id=sid, kind=kind, lower=Fact.known(0), extent=Fact.known(count), tag=tag)
    axes = (axis('x', 'CTA', 64, 'blockIdx.x'), axis('y', 'CTA', 64, 'blockIdx.y'),
            axis('k', 'temporal_loop', 128), axis('s', 'temporal_loop', 3))
    address = dict(storage_ref='A', address_space='global', offsets=(by*128, k*64),
                   extents=(128, 64), strides=(8192, 1), element_offset=0)
    operand = Operand('op/arg:0', 'address', 'expr', 'handle',
        address=Fact.known(dict(address, offsets=(t.IntImm('int32', 0), k*64))),
        launch_access=Fact.known(dict(address=Fact.known(address), axes=axes)))
    module = NS(storages={'A': dict(shape=(8192, 8192))},
                symbol_objects=dict(x=bx, y=by, k=k, s=slot))
    event = NS(bindings={'s': 0}, inner_iterations=(), work_allocation={})
    retained = (axes[2],)
    if normalized:
        retained = (dict(axes[2], axis_id='common'),)
        event.work_allocation = dict(normalized_axis_id='common', normalization_count=128,
            source_domains=tuple(dict(axis_id='k', allocation=dict(restrictions={'s': (i, i+1)}))
                                 for i in range(3)))
    selected = Access('A', 'global', 'read', 'float16', (8192, 8192), ('0', 'k*64'),
                      (128, 64), (8192, 1), element_bytes=2.)
    return module, operand, event, retained, selected


@pytest.mark.parametrize('normalized', (False, True))
def test_cta_zero_does_not_erase_launch_reuse(normalized):
    from tilesight_for_tilelang.frontend.assembly.cache_access import bind_cache_access
    m, p, e, axes, selected = fixture(normalized=normalized)
    row = bind_cache_access(m, p, e, axes, selected)
    assert set(row.projection) == {'by', 'common' if normalized else 'k'}
    assert not row.issues
    assert row.offsets == selected.offsets and row.extents == selected.extents
    # A varies along y, not x; changing the physical base must change identity.
    original = p.launch_access.value['address']
    changed = dict(original.value, offsets=(original.value['offsets'][0] + 1,
                                            original.value['offsets'][1]))
    # Use a shape large enough that this separate view stays in bounds.
    m.storages['A']['shape'] = (8193, 8192)
    selected = replace(selected, shape=(8193, 8192))
    shifted = replace(p, launch_access=Fact.known(dict(p.launch_access.value, address=Fact.known(changed))))
    other = bind_cache_access(m, shifted, e, axes, selected)
    assert other.projection == row.projection and other.cache_identity != row.cache_identity


def test_missing_source_fact_does_not_reuse_specialized_zero_address():
    from tilesight_for_tilelang.frontend.assembly.cache_access import bind_cache_access
    m, p, e, axes, a = fixture()
    row = bind_cache_access(m, replace(p, launch_access=Fact('not_applicable')), e, axes, a)
    assert row.projection is None and 'cache_launch_access_unavailable' in row.issues


def test_averaged_or_shifted_axis_is_not_an_identity_map():
    from tilesight_for_tilelang.frontend.assembly.cache_access import bind_cache_access
    m, p, e, axes, a = fixture(normalized=True)
    for change in (dict(lower=Fact.known(1)), dict(extent=Fact.known(64))):
        row = bind_cache_access(m, p, e, (dict(axes[0], **change),), a)
        assert row.projection is None


def test_folded_variants_do_not_use_first_slot_as_launch_identity():
    from tilesight_for_tilelang.frontend.assembly.cache_access import bind_cache_access
    m, p, e, axes, a = fixture(normalized=True)
    original = p.launch_access.value['address'].value
    p.launch_access = Fact.known(dict(p.launch_access.value, address=Fact.known(
        dict(original, offsets=(m.symbol_objects['s']*128, original['offsets'][1])))))
    row = bind_cache_access(m, p, e, axes, a)
    assert row.projection is None


def test_real_ws_gemm_has_distinct_a_b_projections():
    from tilesight_for_tilelang import profile_frontend_request
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import (
        TransferSpec, LaunchCoordinate, LoopCoordinate)
    profile = profile_frontend_request(example_request('gemm'), table_only=True)
    assert profile.failure is None, profile.failure
    assert not profile.binding.requirements
    loads = [o.primitive for o in profile.table.operations
             if isinstance(o.primitive, TransferSpec) and o.primitive.src_storage == 'global']
    assert len(loads) == 2 and all(p.access is not None for p in loads)
    assert [{c.axis for c in p.access.projection if isinstance(c, LaunchCoordinate)}
            for p in loads] == [{'by'}, {'bx'}]
    assert all(sum(isinstance(c, LoopCoordinate) for c in p.access.projection) == 1 for p in loads)
    assert all(p.access.extents == (128, 64) and p.access.element_bytes == 2 for p in loads)
