"""Election cardinality is distinct from the identity of its active winner."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api, analyze, stores
from test_frontend_call_effects import intrin

pytestmark = needs_tilelang


def fixture(extent=32, threads=128, mode='plain', stage=analyze, yz=None):
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    out = t.decl_buffer((threads,), 'int32', name='out')
    elect = intrin(t, 'bool', 'tl.tl_shuffle_elect', extent)
    yes, no = t.BufferStore(out, 1, [tx]), t.BufferStore(out, 2, [tx])
    if mode == 'after':
        yes = t.IfThenElse(tx < 16, yes, None)
    body = t.IfThenElse(elect, yes, no)
    if mode == 'before':
        body = t.IfThenElse(tx < 16, body, None)
    if mode == 'group':
        body = t.IfThenElse(tx >= 64, body, None)
    if mode == 'double':
        body = t.IfThenElse(intrin(t, 'bool', 'tl.tl_shuffle_elect', extent), body, None)
    if yz is not None:
        for name, n in zip(('y', 'z'), yz):
            var = t.Var('t'+name, 'int32')
            axis = t.IterVar(tvm.ir.Range(0, n), var, t.IterVar.ThreadIndex, 'threadIdx.'+name)
            body = t.AttrStmt(axis, 'thread_extent', n, body)
    iv = t.IterVar(tvm.ir.Range(0, threads), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    return stage(t.AttrStmt(iv, 'thread_extent', threads, body), (out,))


@pytest.mark.parametrize('extent,expected', [(0, 1), (32, 4), (64, 2), (128, 1)])
def test_per_eligible_warp_count_does_not_invent_selected_lane(extent, expected):
    m = fixture(extent)
    yes, no = stores(m)
    for op, count in ((yes, expected), (no, 128 - expected)):
        p = op.participants.value
        assert p['count'].state == 'known' and p['count'].value == count
        assert p['exact_points'] is None and not p['exact_membership_when_active']
        assert p['selection']['lane_identity'] == 'unspecified_active_lane'


def test_partial_warp_does_not_establish_full_mask_election():
    yes, no = stores(fixture(mode='before'))
    assert yes.participants.value['count'].state == 'unresolved'
    assert no.participants.value['count'].state == 'unresolved'


def test_filter_after_election_cannot_guarantee_winner_survives():
    yes, _ = stores(fixture(mode='after'))
    assert yes.participants.value['count'].state == 'unresolved'
    assert 'selection' not in yes.participants.value


def test_election_eligibility_uses_cta_warp_not_group_relative_warp():
    yes, no = stores(fixture(extent=128, mode='group'))
    assert yes.participants.value['count'].value == 0
    assert no.participants.value['count'].value == 64


def test_two_elections_do_not_assume_the_same_winner():
    yes, no = stores(fixture(mode='double'))
    assert all(o.participants.value['count'].state == 'unresolved' for o in (yes, no))


def test_s4_preserves_cardinality_without_selecting_election_branch():
    from test_frontend_s4 import run
    m = fixture(stage=run)
    assert all(n.selected_edge is None for n in m.nodes.values() if n.kind == 'branch')
    assert [o.participants.value['count'].value for o in stores(m)] == [4, 124]


def test_lowered_unit_y_z_axes_do_not_hide_election_count():
    from test_frontend_s5 import bind, profile
    from tilesight_for_tilelang.frontend.work.integrate import number
    m = fixture(stage=bind, yz=(1, 1))
    assert [o.participants.value['count'].value for o in stores(m)] == [4, 124]
    assert number(profile(m, stores(m)[0])['total'].value) == 16
    assert not m.findings


def test_nontrivial_multidimensional_layout_is_not_invented():
    assert all(o.participants.value['count'].state == 'unresolved' for o in stores(fixture(yz=(2, 1))))


def test_scalar_work_counts_elected_lanes_once_without_counting_the_candidate_domain():
    from test_frontend_s5 import bind, profile
    from tilesight_for_tilelang.frontend.work.integrate import number
    m = fixture(stage=bind)
    yes, no = stores(m)
    assert number(profile(m, yes)['total'].value) == 4 * 4
    assert number(profile(m, no)['total'].value) == 124 * 4
    assert not m.findings


def test_partial_post_election_filter_still_needs_a_count():
    from test_frontend_s5 import bind, profile
    m = fixture(mode='after', stage=bind)
    yes, _ = stores(m)
    assert profile(m, yes)['total'].state == 'unresolved'


def test_lane_dependent_quantity_cannot_use_election_count_as_a_lane_identity():
    from tilesight_for_tilelang.frontend.work.profiles import ProfileBuilder
    tvm, t = api()
    m = fixture()
    op = stores(m)[0]
    axis = next(a for a in m.contexts[op.execution_context_ref].axes if a['kind'] == 'physical_thread')
    quantity = dict(basis='scalar_invocation', metric='write_bytes', value_expr=m.symbol_objects[axis['axis_id']] + 1)
    p = ProfileBuilder(m).prepare(op, quantity, 0)
    assert 'covered_thread_coordinate_in_work_formula' in p['unresolved_fields']


def test_election_count_does_not_remove_temporal_activation():
    from tilesight_for_tilelang.frontend.work.profiles import ProfileBuilder
    from tilesight_for_tilelang.frontend.work.integrate import number
    tvm, t = api()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    out = t.decl_buffer((32,), 'int32', name='out')
    body = t.For(k, 0, 4, t.ForKind.SERIAL,
        t.IfThenElse(k > 1, t.IfThenElse(intrin(t, 'bool', 'tl.tl_shuffle_elect', 32),
            t.BufferStore(out, 1, [tx]), None), None))
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = analyze(t.AttrStmt(iv, 'thread_extent', 32, body), (out,))
    op, = stores(m)
    assert op.participants.value['count'].value == 1
    assert op.participants.value['activation'].state == 'unresolved'
    builder = ProfileBuilder(m)
    p = builder.prepare(op, dict(basis='scalar_invocation', metric='write_bytes', value_expr=t.const(4, 'int64')), 0)
    builder.finish(p)
    assert not p['unresolved_fields'] and number(p['total'].value) == 8
    assert number(next(iter(p['axis_views'].values()))['active_round_count'].value) == 2
