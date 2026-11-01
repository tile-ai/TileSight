"""Tile copy completion is an ALL-of set, not a shared issue timestamp."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
from conftest import needs_tilelang
from test_ws_protocol_solver import Fixture

pytestmark = needs_tilelang


def operation(f, name, bounds, mode, storage, copy=False):
    node = f.op(name, 'test.copy' if copy else 'test.memory', 'role', bounds)
    buffer = f.t.decl_buffer((16,), 'float32', name=storage, scope='shared')
    access = SimpleNamespace(storage_ref=storage, view_ref=storage, buffer=buffer,
        offsets=(f.t.IntImm('int32', 0),), extents=(f.t.IntImm('int32', 16),),
        mode=mode, effects=(), form='tile_region', operand='value')
    site = SimpleNamespace(name='tl.tileop.copy' if copy else name, kind='call' if copy else 'store',
        expression_path=('value',), accesses=(access,))
    f.operations[-1] = replace(f.operations[-1], site=site)
    return node


def edges(plan):
    return ({(r.edge.source, r.edge.source_event, r.edge.target) for r in plan.relations}
            | {(r.source, r.source_event, r.target) for r in plan.protocol_relations})


def test_copy_data_completion_requires_all_shards_and_has_one_work_owner():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency import analyze_ws_scope, ws_dependency_report
    f = Fixture()
    nodes = [operation(f,'before',(0,32),'write','other'),
             operation(f,'copy',(0,64),'write','S',copy=True),
             operation(f,'read',(32,64),'read','S')]
    plan = analyze_ws_scope(f.scope(nodes))
    assert not plan.diagnostics
    shards = [e for e in plan.events if e.endpoint_ref == 'copy']
    assert len(shards) == 2
    assert all((e.event_id,'done','read') in edges(plan) for e in shards)
    assert not any(a in {e.event_id for e in shards} and b in {e.event_id for e in shards}
                   for a,_,b in edges(plan))
    assert len([e for e in plan.endpoints if e.source_work_ref=='copy']) == 1
    row, = ws_dependency_report(plan)['tile_copy_completion_sets']
    assert row['completion'] == 'all_events_done'
    assert row['timing_allocation'] == 'not_assigned_by_dependency_pass'
    assert any(a[-1]=='tile_copy_access_all_participants_assumed' for a in plan.assumptions)


def test_copy_does_not_join_disjoint_issue_paths_without_data_conflict():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency import analyze_ws_scope
    from test_ws_dependency_events import reachable
    f = Fixture()
    nodes = [operation(f,'left',(0,32),'read','A'),
             operation(f,'copy',(0,64),'write','B',copy=True),
             operation(f,'right',(32,64),'read','C')]
    plan = analyze_ws_scope(f.scope(nodes))
    assert not plan.diagnostics
    assert not reachable(plan,'left','right')


def test_copy_write_replaces_previous_version_only_after_complete_set():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency import analyze_ws_scope
    f=Fixture()
    nodes=[operation(f,'old',(0,64),'write','S'),
           operation(f,'copy',(0,64),'write','S',copy=True),
           operation(f,'read',(32,64),'read','S')]
    plan=analyze_ws_scope(f.scope(nodes))
    assert not plan.diagnostics
    assert not any(a.startswith('old') and event=='done' and b=='read' for a,event,b in edges(plan))
    assert sum(a.startswith('copy') and event=='done' and b=='read' for a,event,b in edges(plan))==2


@pytest.mark.parametrize('annotation',['is_async_copy','is_tma_copy','no_implicit_async_commit_wait','force_cp_async'])
def test_external_copy_protocol_is_not_closed_by_name(annotation):
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.events import closed_tile_copy
    assert not closed_tile_copy(SimpleNamespace(name='tl.tileop.copy',
        expression=SimpleNamespace(annotations={annotation:1})))


def test_copy_thread_dependent_region_never_uses_only_first_shard():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency import analyze_ws_scope
    f=Fixture();tx=f.t.Var('tx','int32')
    nodes=[operation(f,'old',(0,64),'write','S'),
           operation(f,'copy',(0,64),'write','S',copy=True),
           operation(f,'read',(32,64),'read','S')]
    copy=f.operations[1]
    a=copy.site.accesses[0]
    a.offsets=(tx//32,);a.extents=(f.t.IntImm('int32',1),)
    for index in (0,2):
        access=f.operations[index].site.accesses[0]
        access.offsets=(f.t.IntImm('int32',1),)
        access.extents=(f.t.IntImm('int32',1),)
    f.operations[1]=replace(copy,context=SimpleNamespace(context=SimpleNamespace(
        axes=(SimpleNamespace(physical_tag='threadIdx.x',variable=tx),))))
    plan=analyze_ws_scope(f.scope(nodes))
    assert not plan.diagnostics
    assert any(a.startswith('old') and event=='done' and b=='read' for a,event,b in edges(plan))
    assert sum(a.startswith('copy') and event=='done' and b=='read' for a,event,b in edges(plan))==2
