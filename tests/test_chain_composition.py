from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_output import assemble_pipeline_output
"""C accounts for A/B facts without reopening their solvers."""
from dataclasses import replace
import pytest
from conftest import needs_tilelang
from test_region_layout import node
from test_chain_analysis import solve, op, effect, domain
from tilesight_for_tilelang.semantics.scheduling_plan.composition.assembly import assemble_chains, composition_report


def walk(n):
    yield n
    for _, child in n.children:
        yield from walk(child)


def test_nested_loops_headers_and_all_edges_accounted_for():
    inner=node('k','serial_loop',(('body',node('body',ops=('inside',))),),('kh',))
    outer=node('j','serial_loop',(('body',node('seq','sequence',(
        ('0',node('a',ops=('a',))),('1',inner),('2',node('b',ops=('b',)))))),),('jh',))
    root=node('root','sequence',(('0',node('prefix',ops=('p',))),('1',outer),('2',node('suffix',ops=('s',)))))
    b=solve(root,[op(x) for x in ('p','jh','a','kh','b','s')],(inner,))
    result=assemble_chains(b.layout,b)
    assert {record.instance_id for record in result.participants} == {
        instance.instance_id for instance in result.layout.pipeline_output.execution.instances
    }
    assert {record.instance_id: record.source for record in result.participants}['inside'] == \
        'p1_frozen_fallback'
    assert tuple(r.edge for r in result.relations)==b.dependencies
    assert set(result.placements)==set(b.consumed_instances)|set(b.boundaries)
    assert {i for s in result.segments.values() for i in s.instance_ids}==set(b.consumed_instances)
    assert 'inside' not in result.placements
    assert all(r.disposition in ('segment','sequence_covered') for r in result.relations)
    assert all(r.witness for r in result.relations if r.disposition=='sequence_covered')
    assert next(n for n in walk(result.root) if n.region_id=='loop:j').kind=='outer_loop'
    assert next(n for n in walk(result.root) if n.region_id=='loop:k').kind=='analyzed_loop'
    assert result.placements['jh'].chain_id==b.layout.root_chain
    assert result.placements['kh'].chain_id==b.layout.loops['loop:j'].body_chain
    assert composition_report(result)['summary']['program_emission']=='not_run'


def test_group_cuts_do_not_become_completion_sequences():
    loops=tuple(node('k'+str(i),'serial_loop') for i in range(2))
    variants=tuple(node('v'+str(i),'sequence',(('0',node('p'+str(i),ops=('p'+str(i),))),
        ('1',loop),('2',node('s'+str(i),ops=('s'+str(i),))))) for i,loop in enumerate(loops))
    group=node('g','participant_group',tuple(('then',v) for v in variants))
    root=node('root','sequence',(('0',node('w',ops=('w',))),('1',group),('2',node('r',ops=('r',)))))
    ops=[op('w',writes=(effect('w','write'),)),op('r',reads=(effect('r','read'),))]
    for i in range(2):
        ops += [op('p'+str(i),reads=(effect('p','read'),),participants=domain(i*16,(i+1)*16)),
                op('s'+str(i),writes=(effect('s','write'),),participants=domain(i*16,(i+1)*16))]
    b=solve(root,ops,loops);result=assemble_chains(b.layout,b)
    assert result.root.kind=='source_chain' and result.root.ordering=='source_positions_only'
    assert len([n for n in walk(result.root) if n.kind=='group'])==1
    cross={(r.edge.source,r.edge.target) for r in result.relations if r.disposition=='cross_region'}
    assert {('w','p0'),('w','p1'),('s0','r'),('s1','r')} <= cross
    assert len(result.relations)==len(b.dependencies)
    report=composition_report(result)
    assert report['summary']['assembly_status']=='complete'
    assert report['summary']['target_projection_status']=='pending'


def test_loop_free_participants_share_segment_without_sibling_order():
    root=node('g','participant_group',(('then',node('a',ops=('a',))),('else',node('b',ops=('b',)))))
    b=solve(root,[op('a',participants=domain(0,16)),op('b',participants=domain(16,32))])
    result=assemble_chains(b.layout,b)
    assert len(result.segments)==1 and not result.target_requirements
    assert result.relations==()


def test_empty_zero_trip_and_deferred_keep_records():
    loop=node('k','serial_loop')
    ws=node('ws','deferred_region',(('body',node('work',ops=('ws_op',))),))
    root=node('root','sequence',(('0',loop),('1',ws),('2',node('dead','excluded',ops=('dead_op',)))))
    b=solve(root,[],(loop,));result=assemble_chains(b.layout,b)
    assert not result.segments
    assert len(result.placements)==1
    assert {n.kind for n in walk(result.root)} >= {'analyzed_loop','deferred'}
    assert result.inactive_items[0][-1] == ('dead_op',)
    assert composition_report(result)['summary']['deferred_region_count']==1
    assert len(result.layout.ownership)==2


def test_wrong_product_and_corrupt_consumption_are_rejected():
    b=solve(node('a',ops=('a',)),[op('a')])
    with pytest.raises(ValueError,match='exact A'):
        assemble_chains(replace(b.layout),b)
    with pytest.raises(ValueError,match='placement'):
        assemble_chains(b.layout,replace(b,consumed_instances=()))


def test_sequential_same_source_loops_are_distinct_and_do_not_duplicate_headers():
    a=node('a','serial_loop',ops=('ha',));bb=replace(node('b','serial_loop',ops=('hb',)),source=a.source)
    b=solve(node('root','sequence',(('0',a),('1',bb))),[op('ha'),op('hb')],(a,bb))
    c=assemble_chains(b.layout,b)
    assert len(c.layout.loops)==2
    assert [s.instance_ids for s in c.segments.values()]==[('ha',),('hb',)]
    assert all(r.disposition=='sequence_covered' for r in c.relations)


@pytest.mark.parametrize('kind', ['inactive', 'deferred'])
def test_nonexecuted_or_deferred_items_do_not_add_completion_fences(kind):
    middle=node('gap','excluded' if kind=='inactive' else 'deferred_region',ops=('gap',))
    root=node('root','sequence',(('0',node('a',ops=('a',))),('1',middle),('2',node('b',ops=('b',)))))
    b=solve(root,[op('a'),op('b')]);c=assemble_chains(b.layout,b)
    if kind=='inactive':
        assert len(c.segments)==1 and len(c.inactive_items)==1
        assert all(r.disposition=='segment' for r in c.relations)
    else:
        assert c.root.kind=='source_chain'
        assert all(r.disposition=='cross_region' for r in c.relations)


@needs_tilelang
def test_native_new_c_zero_trip_and_p2_product_are_preserved():
    import json
    from tilelang import tvm
    from test_pipeline_serial_selection import run
    from tilesight_for_tilelang.semantics.scheduling_plan import pipeline_analysis_report
    from tilesight_for_tilelang.semantics.scheduling_plan.composition import reduce_regions
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.chains import analyze_chains
    t=tvm.tirx; k=t.Var('k','int32'); a=t.decl_buffer((1,), 'float32', scope='shared')
    stmt=t.SeqStmt([t.BufferStore(a,1.,[0]),
        t.For(k,0,0,t.ForKind.SERIAL,t.BufferStore(a,a[0]+1,[0])),t.Evaluate(a[0])])
    _,p2,_=run(stmt)
    before=json.dumps(pipeline_analysis_report(p2),sort_keys=True)
    layout=reduce_regions(assemble_pipeline_output(p2));b=analyze_chains(layout);c=assemble_chains(layout,b)
    assert json.dumps(pipeline_analysis_report(p2),sort_keys=True)==before
    loop,=c.layout.loops.values()
    assert loop.resolved_domain[-1]==0
    assert len(c.segments)==2
    assert composition_report(c)['summary']['loop_completion_assumption_count']==1
    assert len(c.relations)==len(b.dependencies)
