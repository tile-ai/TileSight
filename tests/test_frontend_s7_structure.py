from types import SimpleNamespace
from copy import deepcopy
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.frontend.contracts import Fact
from tilesight_for_tilelang.frontend.dependency.contracts import Region, Constraint
from tilesight_for_tilelang.frontend.assembly.structure import translate


def axis(name, count):
    return dict(axis_id=name, lower=Fact.known(0), extent=Fact.known(count), step=1)


def test_opaque_region_retains_signed_event_edges_and_outer_loop():
    region = Region('core', 'pipeline', 'source', 'anything', axis('k', 128),
        events={'a': object(), 'b': object()}, constraints=(
            Constraint('a', 'start', 'b', 'start', -1, ('proved',)),))
    placement = dict(kind='serial_loop', source_node_ref='outer', axis=axis('j', 4),
                     items=[dict(kind='region', region_ref='core')])
    result = translate(placement, {'core': region})
    assert not result.requirements
    assert result.root.trip_count == 4
    assert result.root.children[0].children[0].trip_count == 128
    assert result.pipelines[0].dependencies[0].distance == -1
    assert [a['axis_id'] for a in result.enclosing_axes['a']] == ['j', 'k']
    assert region.origin == 'anything'  # No origin-based branch in the adapter.


def test_thread_branch_is_not_silently_serialized_and_zero_loop_is_empty():
    branch = dict(kind='branch', source_node_ref='split', items=[{}, {}])
    assert translate(branch, {}).requirements == (('split', 'assembly_placement_unresolved'),)
    empty = dict(kind='serial_loop', source_node_ref='zero', axis=axis('k', 0), items=[branch])
    result = translate(empty, {})
    assert result.root.kind == 'sequence' and not result.root.children and not result.requirements


def test_repeated_placement_cannot_duplicate_cost_ownership():
    r = Region('r', 'segment', 'source', 'test', events={'a': object()})
    node = dict(kind='region', region_ref='r')
    with pytest.raises(ValueError, match='multiple regions'):
        translate(dict(kind='sequence', items=[node, node]), {'r': r})


def test_explicit_sequence_does_not_reenter_periodic_scheduling():
    r = Region('r', 'segment', 'source', 'any_origin', events={'a': object(), 'b': object()},
        constraints=(Constraint('a','done','b','start',0,('finite_serial_boundary',)),),
        execution_mode='sequence')
    result = translate(dict(kind='region', region_ref='r'), {'r':r})
    assert not result.requirements
    assert result.pipelines[0].serial
    assert result.root.children[0].kind == 'serial'
    # A one-round ordinary dependency graph still permits overlap. S7 does
    # not infer sequential execution from a trip count or provenance string.
    r.execution_mode = 'dependency_graph'
    result = translate(dict(kind='region', region_ref='r'), {'r':r})
    assert not result.pipelines[0].serial
    assert result.root.children[0].kind == 'pipeline'


def test_region_reference_cannot_silently_drop_nested_placement():
    r = Region('r', 'segment', 'source', 'test', events={'a': object()})
    with pytest.raises(ValueError, match='placement must be a leaf'):
        translate(dict(kind='region', region_ref='r', items=[
            dict(kind='serial_loop', axis=axis('k', 8), items=[])]), {'r': r})


@needs_tilelang
def test_s6_header_and_single_thread_branch_are_distinct_placements():
    from test_frontend_s3 import api
    from test_frontend_s6 import analyze
    tvm, t = api()
    tx, k = t.Var('tx','int32'), t.Var('k','int32')
    out = t.decl_buffer((64,4),'int32',name='out')
    iv = t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    plan = analyze(t.AttrStmt(iv,'thread_extent',64,t.IfThenElse(tx<32,
        t.For(k,0,4,t.ForKind.SERIAL,t.BufferStore(out,1,[tx,k])),None)),(out,))
    def walk(n):
        yield n
        for child in n.get('items',()): yield from walk(child)
    branches = [n for n in walk(plan.structure) if n['kind']=='branch']
    assert len(branches)==1 and len(branches[0]['items'])==1
    assert branches[0]['branch_edges']==('then',)
    wrappers = [n for n in walk(plan.structure) if n.get('composition')=='header_then_branch']
    assert len(wrappers)==1 and len(wrappers[0]['items'])==2
    result = translate(plan.structure,plan.regions)
    assert not result.requirements


@needs_tilelang
@pytest.mark.parametrize('count', [8, 16, 17])
def test_thread_group_unroll_joins_actors_without_serializing_or_duplicating_work(count):
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    from tilesight_for_tilelang.frontend.dependency.inner_loops import work_quantities
    from tilesight_for_tilelang.frontend.contracts import payload
    tvm, t = api()
    tx, v, u = [t.Var(n, 'int32') for n in ('tx','v','u')]
    a = t.decl_buffer((count,), 'float32', name='a', scope='local')
    iv = t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    body = t.AttrStmt(iv,'thread_extent',256,t.IfThenElse(tx<128,
        t.For(v,0,count,t.ForKind.VECTORIZED,t.BufferStore(a,t.const(1,'float32'),[v])),
        t.For(u,0,count,t.ForKind.UNROLLED,t.BufferStore(a,t.const(0,'float32'),[u]))))
    source = bind(body)
    before = payload(source)
    plan = analyze_dependencies(source).dependency_plan
    assert payload(source) == before
    group = next(r for r in plan.regions.values() if r.origin == 'thread_group')
    assert group.kind == 'segment' and not group.requirements
    then, otherwise = group.boundary['thread_groups']
    a_ids, b_ids = set(then['event_refs']), set(otherwise['event_refs'])
    assert not a_ids & b_ids
    for refs, bounds in ((a_ids, (0,127)), (b_ids, (128,255))):
        for eid in refs:
            points = group.events[eid].participants.value['exact_points']
            assert (min(p[0] for p in points),max(p[0] for p in points)) == bounds
    stores = [e for e in group.events.values() if e.inner_iterations
              and source.operations[e.operation_ref].semantics['opcode'] == 'buffer_store']
    assert len(stores) == min(count,16)
    assert not any((e.source in a_ids and e.target in b_ids)
                   or (e.source in b_ids and e.target in a_ids) for e in group.constraints)
    # Exact replicas partition the frozen S5 total instead of each charging it.
    replicas = [e for e in group.events.values() if e.inner_iterations]
    totals = {}
    for event in replicas:
        for ref, value in work_quantities(source,event).items():
            assert value.state == 'known'
            totals[ref] = totals.get(ref,0) + float(value.value)
    assert totals
    for ref,value in totals.items():
        assert value == float(source.work_profiles[ref]['total'].value)
    result = translate(plan.structure,plan.regions)
    assert not result.requirements
    pipe = next(p for p in result.pipelines if p.pipeline_id == group.region_id)
    assert not pipe.serial and set(pipe.operations) == set(group.events)


@needs_tilelang
def test_thread_group_does_not_open_serial_main_loops():
    from test_frontend_s3 import api
    from test_frontend_s6 import analyze
    tvm, t = api()
    tx, k, j = [t.Var(n,'int32') for n in ('tx','k','j')]
    a = t.decl_buffer((8,), 'int32', name='a', scope='local')
    iv = t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    plan = analyze(t.AttrStmt(iv,'thread_extent',64,t.IfThenElse(tx<32,
        t.For(k,0,8,t.ForKind.SERIAL,t.BufferStore(a,1,[k])),
        t.For(j,0,8,t.ForKind.SERIAL,t.BufferStore(a,2,[j])))))
    assert not any(r.origin == 'thread_group' for r in plan.regions.values())
    assert len([r for r in plan.regions.values() if r.kind == 'pipeline']) == 2


@needs_tilelang
def test_thread_group_checks_shared_hazards_across_both_sides():
    from test_frontend_s3 import api
    from test_frontend_s6 import analyze
    tvm, t = api()
    tx, k = t.Var('tx','int32'), t.Var('k','int32')
    a = t.decl_buffer((1,), 'int32', name='a', scope='shared')
    iv = t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    plan = analyze(t.AttrStmt(iv,'thread_extent',64,t.IfThenElse(tx<32,
        t.BufferStore(a,1,[0]),
        t.For(k,0,2,t.ForKind.UNROLLED,t.BufferStore(a,2,[0])))))
    r = next(r for r in plan.regions.values() if r.origin == 'thread_group')
    assert any(x['code']=='cross_actor_order_unresolved' for x in r.requirements)
