"""Native public-contract projection, with explicitly synthetic zero-cost ops."""
from dataclasses import replace
from types import SimpleNamespace as NS
import pytest
from conftest import needs_tilelang
from test_region_layout import node
from test_chain_analysis import solve,op
from tilesight_for_tilelang.semantics.scheduling_plan.composition.assembly import assemble_chains
from tilesight_for_tilelang.semantics.program_binding import bind_regions as project_regions
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table import finalize_structure
from tilesight_for_tilelang.semantics.scheduling_plan.composition.inputs import ordinary_loop_inputs


def replace_pipeline_product(layout, plans):
    analysis = replace(layout.pipeline_analysis, plans=plans)
    return replace(layout, pipeline_analysis=analysis, loop_inputs=ordinary_loop_inputs(analysis))


def relation_product(**values):
    return NS(**dict(dict(diagnostics=(), treatments=(), projection=NS(operations=()),
        issue=NS(diagnostics=()), synchronization=NS(diagnostics=()), memory=None,
        iteration_treatment=None, relations=()), **values))


def bind_regions(composition, sight, operations, *, outer_trip_counts=None):
    table = finalize_structure(composition, outer_trip_counts=outer_trip_counts)
    return project_regions(table, sight, operations)


def product(outer=False):
    loop=node('k','serial_loop',(('body',node('inner',ops=('inside',))),))
    root=node('root','sequence',(('0',node('a',ops=('a',))),('1',loop),('2',node('b',ops=('b',)))))
    if outer:
        root=node('outer','serial_loop',(('body',root),))
    b=solve(root,[op('a'),op('b')],(loop,))
    plan=b.layout.pipeline_analysis.plans[0]
    from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_state import EventEdge
    recur=EventEdge('inside','done','inside','start',1,(('test','precise','synthetic'),))
    plan=replace(plan,endpoints=(NS(endpoint_id='inside'),),
                 same_round=relation_product(),cross_round=relation_product(trip_count=3,relations=(recur,)))
    layout=replace_pipeline_product(b.layout,(plan,))
    b=replace(b,layout=layout)
    return assemble_chains(layout,b)


def test_missing_bindings_preserves_requirements_without_partial_body():
    c=product();result=bind_regions(c,None,{})
    assert result.status=='pending' and result.body is None
    assert {r[0] for r in result.requirements if r[-1]=='operation_binding_missing'}=={'a','b','inside'}


def test_auto_flow_and_duplicate_ids_are_not_silently_accepted():
    c=product()
    with pytest.raises(ValueError,match='automatic buffer'):
        bind_regions(c,None,{'a':NS(op_id='a',reads=('S',),writes=())})
    with pytest.raises(ValueError,match='unique'):
        bind_regions(c,None,{i:NS(op_id='same',reads=(),writes=()) for i in ('a','b')})


def test_deferred_and_unowned_bindings_remain_explicit_requirements():
    b=solve(node('ws','deferred_region',ops=('ws_op',)),[])
    result=bind_regions(assemble_chains(b.layout,b),None,{})
    assert result.status=='pending' and any(r[-1]=='deferred_region_not_emitted' for r in result.requirements)
    c=product();ops={i:NS(op_id=i,reads=(),writes=()) for i in ('a','b','inside','extra')}
    result=bind_regions(c,None,ops)
    assert result.status=='pending' and ('extra','operation_binding_unowned') in result.requirements


def test_outer_count_missing_or_unused_is_not_guessed():
    c=product(outer=True)
    ops={i:NS(op_id=i,reads=(),writes=()) for i in ('a','b','inside')}
    result=bind_regions(c,None,ops)
    assert result.status=='pending' and ('loop:outer','numeric_trip_count_missing') in result.requirements
    with pytest.raises(ValueError,match='unknown outer loop'):
        bind_regions(c,None,ops,outer_trip_counts={'loop:k':3})


@needs_tilelang
def test_native_official_regions_preserve_only_explicit_event_edges():
    from tilesight_for_tilelang.backend import load
    ts=load();sight=ts.sight
    from tilesight.modeling.ir import Timing
    c=product()
    operations={i:sight.Sync(i, actor='same_issuer', timing=Timing(0.)) for i in ('a','b','inside')}
    result=bind_regions(c,sight,operations)
    assert result.status=='bound'
    assert isinstance(result.body,sight.Sequence)
    loops=result.body.children
    assert [l.trip_count for l in loops]==[1,3,1]
    assert all(l.prologue is None and l.epilogue is None for l in loops)
    assert all(actor.sequence==() for l in loops for actor in l.body.actors)
    dep,=loops[1].body.dependencies
    assert dep.distance==1 and dep.source.kind=='done' and dep.target.kind=='start'
    assert dep.source.op_id==dep.target.op_id=='inside'
    # Inspect official lowering, not just adapter-side dataclasses.
    from tilesight.modeling.program.lowering import lower_launch
    from tilesight.modeling.lowering import lower_periodic
    from tilesight.modeling.ir import Timing
    launch=sight.Launch(name='main',work_axes=(sight.WorkAxis('block',1),),threads=32,body=result.body,residency=1)
    lowered=lower_launch(launch,'default',sight.WorkGroup(),sight.Options())
    for loop in loops:
        dag=lower_periodic(lowered.kernel,loop.loop_id)
        assert len(dag.dependencies)==(1 if loop.trip_count==3 else 0)
        assert len(dag.token_buffers)==0 and len(dag.fixed_resource_orders)==0


@needs_tilelang
def test_native_zero_trip_is_kept_and_empty_body_has_no_fake_barrier():
    from tilesight_for_tilelang.backend import load
    sight=load().sight;c=product()
    p=c.layout.pipeline_analysis.plans[0]
    p=replace(p,cross_round=relation_product(trip_count=0))
    layout=replace_pipeline_product(c.layout,(p,))
    c=replace(c,layout=layout)
    r=bind_regions(c,sight,{i:sight.Sync(i) for i in ('a','b','inside')})
    assert r.body.children[1].trip_count==0
    b=solve(node('empty'),[]);c=assemble_chains(b.layout,b)
    r=bind_regions(c,sight,{})
    assert r.status=='empty' and r.body is None and r.empty_regions


@needs_tilelang
def test_native_true_outer_loop_counts_and_deduplicated_edges():
    from tilesight_for_tilelang.backend import load
    sight=load().sight;c=product(outer=True)
    p=c.layout.pipeline_analysis.plans[0]
    p=replace(p,same_round=relation_product(relations=p.cross_round.relations))
    layout=replace_pipeline_product(c.layout,(p,))
    c=replace(c,layout=layout)
    result=bind_regions(c,sight,{i:sight.Sync(i) for i in ('a','b','inside')},outer_trip_counts={'loop:outer':11})
    outer,=result.body.children
    assert outer.trip_count==11 and isinstance(outer.body,sight.Sequence)
    assert [x.trip_count for x in outer.body.children]==[1,3,1]
    assert len(outer.body.children[1].body.dependencies)==1


@needs_tilelang
def test_compound_group_is_not_serialized_even_with_complete_operations():
    from tilesight_for_tilelang.backend import load
    sight=load().sight
    loops=tuple(node('k'+str(i),'serial_loop') for i in range(2))
    root=node('g','participant_group',tuple(('then',loop) for loop in loops))
    b=solve(root,[]);c=assemble_chains(b.layout,b)
    counts={l:2 for l in c.layout.loops}
    result=bind_regions(c,sight,{},outer_trip_counts=counts)
    assert result.status=='pending' and result.body is None
    assert any(r[-1]=='compound_group_target_projection_pending' for r in result.requirements)


@needs_tilelang
@pytest.mark.parametrize('event,delay', [('start',0.),('done',7e-9)])
def test_native_nonzero_timing_preserves_launch_vs_completion(event,delay):
    from tilesight_for_tilelang.backend import load,arch,analyze
    ts=load();sight=ts.sight
    from tilesight.modeling.ir import Timing
    from tilesight.modeling.program.lowering import lower_launch
    from tilesight.modeling.lowering import lower_periodic
    from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_state import EventEdge
    b=solve(node('seq','sequence',(('0',node('a',ops=('a',))),('1',node('b',ops=('b',))))),[op('a'),op('b')])
    edge=EventEdge('a',event,'b','start',0,(('synthetic_test','precise',''),))
    b=replace(b,dependencies=(edge,))
    c=assemble_chains(b.layout,b)
    result=bind_regions(c,sight,{'a':sight.Sync('a',actor='issuer',timing=Timing(7e-9)),
                              'b':sight.Sync('b',actor='issuer',timing=Timing(3e-9))})
    launch=sight.Launch(name='main',work_axes=(sight.WorkAxis('block',1),),threads=32,body=result.body,residency=1)
    lowered=lower_launch(launch,'default',sight.WorkGroup(),sight.Options())
    loop=result.body.children[0]
    dag=lower_periodic(lowered.kernel,loop.loop_id)
    assert len(dag.dependencies)==1 and dag.dependencies[0].min_delay==pytest.approx(delay)
    # Synthetic timings validate execution of the actual analyze API, not source costs.
    program=sight.Program(name='synthetic_binding',launches=(launch,))
    estimate=analyze(ts,program,arch(ts))
    assert estimate.launches['main'].kernel_body_s==pytest.approx(7e-9 if event=='start' else 10e-9)
