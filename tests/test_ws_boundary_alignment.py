"""Peeled/drained association uses protocol coordinates, never kernel names."""
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.model_facts import Access, Operation
from tilesight_for_tilelang.semantics.ws_projection.coordinates import CoordinateDomain, ProjectedRelation
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.series import Series
from tilesight_for_tilelang.semantics.ws_projection.boundary_alignment import identify_boundaries

pytestmark = needs_tilelang


def fixture(*, tail=False, body_wait_name='wait_one'):
    from tilelang import tvm
    t = tvm.tirx
    read = Access('tile', 'smem', 'read', 'float16', (16,), (0,), (16,))
    write = replace(read, mode='write')
    ids = ('once_tile', 'once_wait', 'body_tile', 'body_wait', 'producer')
    ops = {
        i: Operation(i, 'producer_source' if i == 'producer' else i, 'consumer',
                     'copy' if i == 'producer' else 'control' if 'wait' in i else 'gemm',
                     body_wait_name if i == 'body_wait' else 'wait_zero' if i == 'once_wait' else 'tile_op',
                     'float16', accesses=(write,) if i == 'producer' else () if 'wait' in i else (read,),
                     attributes=(('m', '16'),) if 'tile' in i else ())
        for i in ids
    }
    events = tuple(NS(event_id=i, role_ref='producer' if i == 'producer' else 'role', source=NS(node_ref=i),
                      operation=NS(context=NS(context=NS(axes=())),
                                   site=NS(accesses=(), expression=t.IntImm('int32', 0),
                                           expression_path=('value',)))) for i in ids)
    ordering = (('body_wait', 'body_tile', 'once_wait', 'once_tile', 'producer') if tail else
                ('once_wait', 'once_tile', 'body_wait', 'body_tile', 'producer'))
    root = NS(node_id='root', children=tuple(('', NS(node_id=i, children=())) for i in ordering))
    plan = NS(events=events, prepared=NS(root=root))
    work = NS(events=tuple(NS(event_ref=i, loop_ref='k' if i.startswith('body') or i == 'producer' else None,
                             coordinates=(Series(1, 1, 3),) if i.startswith('body') else (Series(0, 0, 1),))
                           for i in ids))
    relations = []
    def edge(a, b, av, bv, reason, *, once_a=False, once_b=False):
        def domain(v, once):
            return CoordinateDomain(None if once else 'k', None if once else 'scope',
                                    'one_time_event' if once else 'logical_round', v,
                                    'one_time' if once else 'recurrent')
        relations.append(ProjectedRelation(str(len(relations)), a, 'done', b, 'start',
            domain(av, once_a), domain(bv, once_b), 'boundary' if once_a or once_b else 'periodic',
            None if once_a or once_b else bv.first-av.first, reason))
    data = Series(0 if tail else 1, 1, 3)
    body = Series(1, 1, 3)
    point = Series(3 if tail else 0, 0, 1)
    singleton = Series(0, 0, 1)
    edge('producer', 'body_flip', data, data, 'transaction_completion')
    edge('body_flip', 'body_wait', data, body, 'barrier_wait_completion')
    edge('body_wait', 'body_tile', body, body, 'ordinary')
    edge('producer', 'once_flip', point, singleton, 'transaction_completion', once_b=True)
    edge('once_flip', 'once_wait', singleton, singleton, 'barrier_wait_completion', once_a=True, once_b=True)
    edge('once_wait', 'once_tile', singleton, singleton, 'ordinary', once_a=True, once_b=True)
    return plan, tuple(relations), work, ops


@pytest.mark.parametrize('tail,expected_schedule,expected_data', [(False, 0, 0), (True, 4, 3)])
def test_protocol_association_keeps_schedule_and_data_round_distinct(tail, expected_schedule, expected_data):
    args = fixture(tail=tail)
    result = identify_boundaries(*args)
    match = next(m for m in result.matches if m.event_ref == 'once_tile')
    assert (match.template_ref, match.schedule_round, match.data_tile_round) == (
        'body_tile', expected_schedule, expected_data)
    assert result.trip_count == 4 and not result.findings
    # Different wait parameters do not select the tile association.
    assert next(m for m in result.matches if m.event_ref == 'once_wait').template_ref == 'body_wait'


@pytest.mark.parametrize('change', ['actor', 'geometry', 'operation_flag'])
def test_tile_name_and_shared_buffer_are_insufficient(change):
    plan, relations, work, ops = fixture()
    op = ops['once_tile']
    if change == 'actor':
        op = replace(op, actor='another_consumer')
    elif change == 'geometry':
        op = replace(op, accesses=(replace(op.accesses[0], extents=(8,)),))
    else:
        op = replace(op, attributes=op.attributes + (('transpose', '1'),))
    ops['once_tile'] = op
    result = identify_boundaries(plan, relations, work, ops)
    assert not result.matches


def test_repeated_source_shapes_do_not_choose_the_first_template():
    plan, relations, work, ops = fixture()
    duplicate = 'other_tile'
    original = next(e for e in plan.events if e.event_id == 'body_tile')
    event = NS(**vars(original))
    event.event_id = duplicate
    ops[duplicate] = replace(ops['body_tile'], instance_id=duplicate)
    plan.events += (event,)
    work.events += (NS(event_ref=duplicate, loop_ref='k', coordinates=(Series(1, 1, 3),)),)
    relation = next(r for r in relations if r.target == 'body_tile')
    result = identify_boundaries(plan, relations + (replace(relation, target=duplicate, relation_ref='other'),), work, ops)
    assert not result.matches and result.trip_count is None
    assert any(f[1] == 'boundary_anchor_ambiguous' for f in result.findings)


def test_no_ready_data_evidence_does_not_use_source_placement_alone():
    plan, relations, work, ops = fixture()
    result = identify_boundaries(plan, tuple(r for r in relations if r.reason != 'transaction_completion'), work, ops)
    assert not result.matches


def test_same_buffer_disjoint_region_does_not_establish_ready_data():
    plan, relations, work, ops = fixture()
    source = ops['producer']
    ops['producer'] = replace(source, accesses=(replace(source.accesses[0], offsets=(32,)),))
    assert not identify_boundaries(plan, relations, work, ops).matches


def test_symbolic_region_association_remains_explicitly_tentative():
    plan, relations, work, ops = fixture()
    source = ops['producer']
    ops['producer'] = replace(source, accesses=(replace(source.accesses[0], offsets=('slot',)),))
    result = identify_boundaries(plan, relations, work, ops)
    assert result.matches and all(m.pending_checks == ('access_region_equivalence',) for m in result.matches)


def test_noninjective_strides_do_not_prove_disjoint_by_logical_index():
    from tilesight_for_tilelang.semantics.ws_projection.boundary_alignment import ready_region_status
    a = Access('s', 'smem', 'write', 'float32', (2, 2), (0, 1), (1, 1), strides=(1, 1))
    b = replace(a, mode='read', offsets=(1, 0))
    assert ready_region_status(NS(accesses=(a,)), NS(accesses=(b,))) == 'overlap'


def test_control_edge_distance_is_composed_without_moving_the_wait():
    plan, relations, work, ops = fixture()
    relations = tuple(replace(r, target_domain=replace(r.target_domain, coordinates=Series(2, 1, 3)),
                              distance=1) if r.target == 'body_tile' else r for r in relations)
    next(w for w in work.events if w.event_ref == 'body_tile').coordinates = (Series(2, 1, 3),)
    result = identify_boundaries(plan, relations, work, ops)
    matches = {m.event_ref: m for m in result.matches}
    assert matches['once_tile'].schedule_round == 1
    assert matches['once_tile'].data_tile_round == 0
    assert matches['once_wait'].schedule_round == 0
    assert len(matches['once_tile'].evidence) >= 4


def test_pair_composition_intersects_the_valid_domain():
    from tilesight_for_tilelang.semantics.ws_projection.boundary_alignment import compose_pairs
    def domain(first, count):
        return CoordinateDomain('k', 'scope', 'logical_round', Series(first, 1, count))
    a, b = compose_pairs((domain(0, 8), domain(2, 8)), (domain(4, 2), domain(7, 2)))
    assert a.coordinates == Series(2, 1, 2)
    assert b.coordinates == Series(7, 1, 2)


def test_retirement_wait_uses_its_own_round():
    plan, relations, work, ops = fixture()
    for old, new in (('body_wait', 'body_retire'), ('once_wait', 'once_retire')):
        original = next(e for e in plan.events if e.event_id == old)
        event = NS(**vars(original))
        event.event_id = new
        plan.events += (event,)
        ops[new] = replace(ops[old], instance_id=new)
        record = next(w for w in work.events if w.event_ref == old)
        work.events += (NS(event_ref=new, loop_ref=record.loop_ref, coordinates=record.coordinates),)
    def domain(first, count, once=False):
        return CoordinateDomain(None if once else 'k', None if once else 'scope',
            'one_time_event' if once else 'logical_round', Series(first, 0 if once else 1, count),
            'one_time' if once else 'recurrent')
    extra = (ProjectedRelation('body_retirement', 'body_tile', 'done', 'body_retire', 'done',
        domain(1, 3), domain(2, 3), 'periodic', 1, 'WGMMA_group_retirement'),
        ProjectedRelation('once_retirement', 'once_tile', 'done', 'once_retire', 'done',
        domain(0, 1, True), domain(0, 1, True), 'boundary', None, 'WGMMA_group_retirement'))
    result = identify_boundaries(plan, relations+extra, work, ops)
    assert next(m for m in result.matches if m.event_ref == 'once_retire').schedule_round == 1


@pytest.mark.parametrize('origin,expected', [('local_RAW', True), ('boundary_raw', True), ('boundary_waw', False)])
def test_tail_value_slice_does_not_absorb_later_identical_normalization(origin, expected):
    from tilelang import tvm
    t = tvm.tirx
    plan, relations, work, ops = fixture(tail=True)
    output = Access('accumulator', 'register', 'write', 'float32', (1,), (0,), (1,))
    for identity in ('body_value', 'drain_value', 'final_normalization'):
        ops[identity] = Operation(identity, identity, 'consumer', 'scalar', 'mul', 'float32', accesses=(output,))
        plan.events += (NS(event_id=identity, role_ref='role', source=NS(node_ref=identity),
            operation=NS(context=NS(context=NS(axes=())), site=NS(accesses=(),
                expression=t.Mul(t.FloatImm('float32', 2), t.FloatImm('float32', 3)),
                expression_path=('value',)))),)
        work.events += (NS(event_ref=identity, loop_ref='k' if identity == 'body_value' else None,
            coordinates=(Series(1, 1, 3),) if identity == 'body_value' else (Series(0, 0, 1),)),)
    ordering = ('body_wait', 'body_value', 'body_tile', 'drain_value', 'once_wait', 'once_tile',
                'final_normalization', 'producer')
    plan.prepared.root.children = tuple(('', NS(node_id=i, children=())) for i in ordering)
    # Even a conservative candidate from a later write must not pull it into
    # the earlier drained tile's ownership slice.
    read = replace(output, mode='read')
    for identity in ('once_tile', 'body_tile'):
        ops[identity] = replace(ops[identity], accesses=ops[identity].accesses + (read,))
    once = CoordinateDomain(None, None, 'one_time_event', Series(0, 0, 1), 'one_time')
    extra = tuple(ProjectedRelation(i, i, 'done', 'once_tile', 'start', once, once,
                                   'boundary', None, 'local_RAW' if origin == 'local_RAW' else 'boundary')
                  for i in ('drain_value', 'final_normalization'))
    plan.boundaries = tuple(NS(source=i, source_event='done', target='once_tile', target_event='start',
                              reasons=(('local_RAW' if origin == 'boundary_raw' else 'local_WAW', 'precise', ''),))
                            for i in ('drain_value', 'final_normalization'))
    result = identify_boundaries(plan, relations+extra, work, ops)
    assert any(m.event_ref == 'drain_value' for m in result.matches) == expected
    assert all(m.event_ref != 'final_normalization' for m in result.matches)


def test_expression_paths_do_not_overwrite_other_participant_cells():
    from tilesight_for_tilelang.semantics.ws_projection.boundary_alignment import expression_links
    events, ops = {}, {}
    for actor in ('a', 'b'):
        for name, path in (('load', ('value', 'a')), ('mul', ('value',)), ('store', ('store',))):
            identity = actor + name
            events[identity] = NS(role_ref='r', source=NS(node_ref='statement'),
                                  operation=NS(site=NS(expression_path=path)))
            ops[identity] = NS(actor=actor)
    assert set(expression_links(events, ops)) == {
        ('aload', 'amul'), ('amul', 'astore'), ('bload', 'bmul'), ('bmul', 'bstore')}


def test_shared_wait_conflict_is_removed_from_confirmed_matches():
    plan, relations, work, ops = fixture()
    def duplicate(old, new, *, flags=False):
        source = next(e for e in plan.events if e.event_id == old)
        event = NS(**vars(source))
        event.event_id = new
        plan.events += (event,)
        op = ops[old]
        ops[new] = replace(op, instance_id=new,
            attributes=op.attributes+(('transpose', '1'),) if flags else op.attributes)
        record = next(w for w in work.events if w.event_ref == old)
        work.events += (NS(event_ref=new, loop_ref=record.loop_ref, coordinates=record.coordinates),)
    duplicate('body_tile', 'second_body', flags=True)
    duplicate('once_tile', 'second_once', flags=True)
    duplicate('body_wait', 'second_wait')
    extra = []
    for relation in relations:
        if relation.target == 'body_wait':
            extra.append(replace(relation, target='second_wait', relation_ref='second_ready'))
        elif relation.target == 'body_tile':
            extra.append(replace(relation, source='second_wait', target='second_body', relation_ref='second_control'))
        elif relation.target == 'once_tile':
            extra.append(replace(relation, target='second_once', relation_ref='second_boundary'))
    result = identify_boundaries(plan, relations+tuple(extra), work, ops)
    assert {'once_tile', 'second_once'} <= {m.event_ref for m in result.matches}
    assert all(m.event_ref != 'once_wait' for m in result.matches)
    assert any(f[1] == 'boundary_ownership_ambiguous' for f in result.findings)
