"""Parallel source guards describe lane sets, not kernel families."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_workload_values import fixture
from tilesight_for_tilelang.branch_partition import infer_warp_specialized_partitions
from tilesight_for_tilelang.vnext_schema import ControlFact, SemanticAxisFact


def sibling_fixture(ranges=((256, 288), (0, 128), (128, 256)), *, unknown=False):
    f = fixture()
    f.buffers[0] = replace(f.buffers[0], name='exchange', scope='dynamic_shared')
    f.axes.append(SemanticAxisFact('lane_axis', 'lane_axis', replace(f.source, details={'axis_min': 0}), f.occurrence,
                                   'arbitrary_name', 384, 'thread_binding',
                                   binding_tag='threadIdx.x'))
    f.region('threads', kind='loop')
    f.regions[-1] = replace(f.regions[-1], loop_axis_id='lane_axis')
    f.expr('lane', 'var:arbitrary_name', details={'bound_axis_fact_id': 'lane_axis'})
    f.expr('zero', 'literal', literal=0)
    f.expr('data', 'var:unknown_tensor_value')
    controls = []
    for i, (start, end) in enumerate(ranges):
        tag = str(i)
        f.expr('lo'+tag, 'literal', literal=start)
        f.expr('hi'+tag, 'literal', literal=end)
        f.expr('ge'+tag, 'ge', ('lane', 'lo'+tag))
        f.expr('lt'+tag, 'lt', ('lane', 'hi'+tag))
        f.expr('cond'+tag, 'and', ('ge'+tag, 'data' if unknown else 'lt'+tag))
        branch = f.region('if'+tag, 'threads', 'branch')
        side = f.region('side'+tag, branch, 'sequence')
        controls.append(ControlFact('control:'+tag, 'control:'+tag, f.source, f.occurrence,
                                     'conditional_branch', branch, condition_expr_id='cond'+tag,
                                     true_region_id=side))
        f.memory('access'+tag, f.region('op_region'+tag, side),
                 'write' if i == 0 else 'read', 'zero', 'zero' if i == 0 else None)
    return replace(f.semantic(), controls=tuple(controls))


def test_one_producer_two_consumers_from_sibling_guards():
    semantic = sibling_fixture()
    parts = infer_warp_specialized_partitions(semantic)
    assert [(p.region_id, p.role) for p in parts] == [
        ('side0', 'producer'), ('side1', 'consumer'), ('side2', 'consumer')]
    assert all(p.side == 'true' for p in parts)
    assert parts == infer_warp_specialized_partitions(replace(semantic, kernel_id='renamed'))


def test_axis_identity_not_display_name():
    semantic = sibling_fixture()
    renamed = replace(semantic, expressions=tuple(
        replace(e, opcode='var:a_completely_different_name') if e.id == 'lane' else e
        for e in semantic.expressions))
    assert infer_warp_specialized_partitions(renamed) == infer_warp_specialized_partitions(semantic)


@pytest.mark.parametrize('ranges', [((0, 256), (128, 384)), ((0, 128), (0, 128)),
                                    ((0, 0), (128, 256))])
def test_overlapping_or_empty_participants_are_not_independent_actors(ranges):
    assert infer_warp_specialized_partitions(sibling_fixture(ranges)) == ()


def test_unknown_data_predicate_does_not_prove_a_thread_domain():
    assert infer_warp_specialized_partitions(sibling_fixture(unknown=True)) == ()


def test_global_access_alone_is_not_a_shared_exchange():
    semantic = sibling_fixture()
    assert infer_warp_specialized_partitions(replace(semantic, buffers=tuple(
        replace(b, scope='global') for b in semantic.buffers))) == ()


def test_guards_in_distinct_lexical_scopes_are_not_combined():
    semantic = sibling_fixture(((256, 288), (0, 128)))
    # Keep a well-formed tree, moving the second guard under a distinct scope.
    scope = replace(semantic.regions[0], id='other', stable_id='other', kind='sequence',
                    parent_id='threads', child_ids=('if1',))
    regions = tuple(replace(r, parent_id='other') if r.id == 'if1' else
                    replace(r, child_ids=('if0', 'other')) if r.id == 'threads' else r
                    for r in semantic.regions) + (scope,)
    assert infer_warp_specialized_partitions(replace(semantic, regions=regions)) == ()


def test_disjoint_slices_do_not_create_a_false_exchange():
    semantic = sibling_fixture(((256, 288), (0, 128)))
    expr = replace(semantic.expressions[0], id='different_slice', stable_id='different_slice',
                   opcode='literal', literal=1, expression_class='literal', operand_ids=())
    semantic = replace(semantic, expressions=(*semantic.expressions, expr), accesses=tuple(
        replace(a, index_root_ids=('different_slice',)) if a.access_kind == 'read' else a
        for a in semantic.accesses))
    assert infer_warp_specialized_partitions(semantic) == ()


def test_shared_actor_projector_assigns_phases_without_physical_bindings():
    from tilesight_for_tilelang.actor_projector import project_phase_actor_bindings

    bundle = SimpleNamespace(semantic=sibling_fixture(), candidate_actions=(),
                             compiled_constraints=None, physical_overlay=None)
    phases = tuple(SimpleNamespace(id=str(i), semantic_region_ids=(f'op_region{i}',),
                                    candidate_action_ids=()) for i in range(3))
    projected = project_phase_actor_bindings(bundle, phases, ())
    assert [p.role for p in projected] == ['producer', 'consumer', 'consumer']
    assert len({p.source_actor_id for p in projected}) == 3
    assert all(p.binding_id is None and not p.ambiguous for p in projected)
    assert project_phase_actor_bindings(bundle, (
        SimpleNamespace(id='spanning', semantic_region_ids=('op_region0', 'op_region1'),
                        candidate_action_ids=()),), ())[0].source_actor_id is None


def test_forged_source_actor_does_not_pass_validation():
    from tests.test_cache_projection_contracts import _real_gemm_bundle
    from tilesight_for_tilelang.vnext_schema import validate_vnext_bundle

    bundle = _real_gemm_bundle()
    graph = bundle.resolved_schedule
    actor = next(a for a in graph.actors if a.role == 'producer')
    forged = 'source.thread_partition.not-a-proof'
    changed = replace(graph,
        actors=tuple(replace(a, id=forged) if a.id == actor.id else a for a in graph.actors),
        phases=tuple(replace(p, actor_id=forged) if p.actor_id == actor.id else p for p in graph.phases))
    report = validate_vnext_bundle(replace(bundle, resolved_schedule=changed))
    assert not report.valid
    assert 'VNEXT_PHASE_ACTOR_WITHOUT_BINDING' in {d.code for d in report.diagnostics}
