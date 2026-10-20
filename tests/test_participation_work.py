"""Effective participation, explicit work units, and real target consumption."""

from collections import OrderedDict
from dataclasses import replace

import pytest

pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.contracts import (
    Buf, ExecutionAxis, LoopN, Op, ParticipationDomain, Program, SourceRef)
from tilesight_for_tilelang.semantics.structure import extract_structure
from tilesight_for_tilelang.semantics.dependencies.recursive import (
    enter_axis, interpret, leaves, precedes, root_domain)
from tilesight_for_tilelang.semantics.dependencies.domains import fork, partition, with_range
from tilesight_for_tilelang.semantics.dependencies.participation import measure_domain, refine_node, scale_work
from tilesight_for_tilelang.semantics.dependencies.regions import normalize
from tilesight_for_tilelang.semantics.dependencies.sequence import transfer
from test_sequence_transfers import access, storage

t=tvm.tirx


def all_nodes(node):
    yield node
    for _,child in node.children:
        yield from all_nodes(child)


def tree(statement, *, domain=None, classifier=None, callback=None):
    return interpret(extract_structure(statement), callback or (
        lambda node,scope:(Op('elementwise','fixture',sources=(node.source,)),)),
        domain=domain,classify_loop=classifier)


def thread(var, extent, body, *, tag='threadIdx.x', origin=0, form='attr', bound_var=None):
    iv=t.IterVar(tvm.ir.Range.from_min_extent(origin,extent),var if bound_var is None else bound_var,t.IterVar.ThreadIndex,tag)
    if form=='attr':return t.AttrStmt(iv,'thread_extent',extent,body)
    return t.For(var,origin,extent,t.ForKind.THREAD_BINDING,body,thread_binding=iv)


@pytest.mark.parametrize('kind',[t.ForKind.SERIAL,t.ForKind.PARALLEL])
def test_nested_elements_effective_ranges_and_order(kind):
    i,j=t.Var('i','int32'),t.Var('j','int32')
    statement=t.For(i,0,8,kind,t.For(j,0,5,t.ForKind.PARALLEL,
        t.IfThenElse(t.And(i>=2,i<5),t.SeqStmt([t.Evaluate(0),t.Evaluate(1)]),None)))
    root=tree(statement,classifier=lambda n,d:'serial_element' if n.attribute('kind')==t.ForKind.SERIAL else 'parallel_element')
    a,b=list(leaves(root))
    assert a.measure.logical_elements==15 and a.measure.physical_threads is None
    assert scale_work(a.measure,2,'per_element').value==30
    assert not root.domain.expression_context.ranges
    assert bool(int(precedes(a,b,{i:2,j:0},{i:3,j:0})))==(kind==t.ForKind.SERIAL)


@pytest.mark.parametrize('form',['attr','for'])
def test_actual_thread_binding_leader_complement_and_scope_exit(form):
    tid=t.Var('arbitrary_name','int32')
    statement=t.SeqStmt([thread(tid,8,t.IfThenElse(tid==0,t.Evaluate(0),t.Evaluate(1)),form=form),t.Evaluate(2)])
    root=tree(statement,classifier=lambda n,d:'temporal')
    a,b,c=list(leaves(root))
    assert [n.measure.physical_threads for n in (a,b,c)]==[1,7,None]
    assert a.domain.axes[-1].physical_tag=='threadIdx.x'
    assert a.domain.axes[-1].execution=='thread'
    assert not c.domain.axes and not root.domain.axes
    assert not bool(int(precedes(a,b,{tid:0},{tid:1})))
    assert not transfer(root).complete  # Known counts do not complete participant-state closure.


def test_two_physical_axes_and_mixed_element_temporal_case_domains():
    x,y,i,k,p=[t.Var(n,'int32') for n in ('x','y','i','k','p')]
    base=enter_axis(root_domain(),ExecutionAxis(SourceRef(('config',)),p,0,4,'coherent_parameter'))
    statement=thread(x,4,thread(y,2,t.For(k,0,9,t.ForKind.SERIAL,
        t.For(i,0,5,t.ForKind.PARALLEL,t.Evaluate(0))),tag='threadIdx.y'))
    node=next(leaves(tree(statement,domain=base)))
    assert (node.measure.logical_elements,node.measure.physical_threads)==(5,8)
    assert scale_work(node.measure,2,'per_element').value==10
    assert scale_work(node.measure,2,'per_thread').value==16
    assert scale_work(node.measure,2,'per_thread_element').value==80
    assert scale_work(node.measure,32,'per_tile',unit_domain=node.domain).value==32
    assert {a.execution for a in node.domain.axes}=={'coherent_parameter','thread','temporal','parallel_element'}


def test_thread_extent_with_no_declared_iter_domain_and_unknown_extent():
    x,n=t.Var('x','int32'),t.Var('n','int32')
    binding=t.IterVar(None,x,t.IterVar.ThreadIndex,'threadIdx.x')
    root=tree(t.AttrStmt(binding,'thread_extent',16,t.Evaluate(0)))
    assert next(leaves(root)).measure.physical_threads==16
    unknown=tree(t.AttrStmt(binding,'thread_extent',n,t.Evaluate(0)))
    assert not list(leaves(unknown))
    assert 'physical_binding_range_not_interpreted' in unknown.gaps


def test_nonzero_thread_for_origin_is_not_shifted_into_physical_domain():
    x=t.Var('x','int32')
    root=tree(thread(x,8,t.Evaluate(0),form='for',origin=1))
    assert not list(leaves(root)) and 'physical_axis_origin_not_interpreted' in root.gaps


@pytest.mark.parametrize('reason',['duplicate','nonzero','mismatch','unsupported_tag','other_attribute'])
def test_uninterpreted_bindings_keep_structure_without_fake_counts(reason):
    x,y=t.Var('same_name','int32'),t.Var('same_name','int32')
    if reason=='duplicate':stmt=thread(x,8,thread(y,4,t.Evaluate(0)))
    elif reason=='nonzero':stmt=thread(x,8,t.Evaluate(0),origin=1)
    elif reason=='mismatch':stmt=thread(x,8,t.Evaluate(0),form='for',bound_var=y)
    elif reason=='unsupported_tag':stmt=thread(x,8,t.Evaluate(0),tag='unknownIdx.x')
    else:stmt=t.AttrStmt(t.IntImm('int32',0),'uninterpreted_wrapper',1,t.Evaluate(0))
    root=tree(stmt)
    assert not list(leaves(root))
    assert any(n.gaps for n in all_nodes(root))
    assert len(list(all_nodes(root)))>=2


def test_discontinuous_subset_aggregate_is_not_duplicated_and_suffix_is_once():
    i=t.Var('i','int32')
    root=tree(t.For(i,0,8,t.ForKind.PARALLEL,t.SeqStmt([
        t.IfThenElse(i!=2,t.Evaluate(0),None),t.Evaluate(1)])))
    a,b,c=list(leaves(root))
    assert a.source==b.source and c.source!=a.source
    assert [n.measure.logical_elements for n in (a,b,c)]==[2,5,8]
    assert sum(scale_work(n.measure,1,'per_element').value for n in (a,b,c))==15
    aggregate=Op('elementwise','already_aggregated',ops=(('add',8.,'cuda'),))
    for n in (a,b):
        result=scale_work(n.measure,aggregate.ops[0][1],'per_tile',unit_domain=c.domain)
        assert result.value is None and result.gaps==('aggregate_work_domain_mismatch',)
    assert scale_work(c.measure,aggregate.ops[0][1],'per_tile',unit_domain=c.domain).value==8


def test_broadcast_footprint_is_not_executed_work():
    i=t.Var('i','int32');s=storage()
    node=next(leaves(tree(t.For(i,0,16,t.ForKind.PARALLEL,t.Evaluate(0)))))
    scalar=replace(access(s,'read',0,1),participation=ParticipationDomain(
        lane_bindings=((i,16,'parallel'),)))
    image=normalize(scalar,node.domain)
    assert tuple((int(a),int(b)) for a,b in image.bounds)==((0,1),)
    assert scale_work(node.measure,1,'per_element').value==16


def test_refining_a_node_updates_measure_without_mutating_old_snapshot():
    i=t.Var('i','int32')
    node=next(leaves(tree(t.For(i,0,8,t.ForKind.PARALLEL,t.Evaluate(0)))))
    for subset in partition(node.domain,i!=2).domains:
        child=refine_node(node,subset)
        assert child.measure.domain is child.domain is subset
        assert child.measure.logical_elements==int(subset.expression_context.ranges[i].extent)
    assert node.measure.domain is node.domain
    assert node.measure.logical_elements==8
    assert int(node.domain.expression_context.ranges[i].extent)==8


def test_missing_threads_empty_scalar_and_unknown_operation_are_distinct():
    measure=measure_domain(root_domain())
    assert measure.logical_elements==1 and measure.physical_threads is None
    assert scale_work(measure,1,'per_thread').value is None
    assert scale_work(measure,1,'per_tile').gaps==('aggregate_work_domain_mismatch',)
    empty=fork(root_domain(),empty=True)
    for basis in ('per_tile','per_element','per_thread','per_thread_element'):
        assert scale_work(measure_domain(empty),1,basis,unit_domain=empty).value==0
    root=tree(t.Evaluate(0),callback=lambda n,d:(Op('unknown','unknown',sources=(n.source,)),))
    assert root.measure.logical_elements==1 and not root.measure.gaps
    assert not transfer(root).complete


@pytest.mark.parametrize('reason',['unclassified','duplicate_var','duplicate_tag','predicate'])
def test_partial_domains_have_no_asserted_total(reason):
    i=t.Var('i','int32')
    axis=ExecutionAxis(SourceRef(('axis',)),i,0,8,'parallel_element')
    if reason=='unclassified':domain=with_range(root_domain(),i,0,8)
    elif reason=='duplicate_var':
        domain=enter_axis(enter_axis(root_domain(),axis),replace(axis,source=SourceRef(('other',))))
    elif reason=='duplicate_tag':
        j=t.Var('j','int32')
        domain=enter_axis(root_domain(),replace(axis,execution='thread',physical_tag='threadIdx.x'))
        domain=enter_axis(domain,ExecutionAxis(SourceRef(('other',)),j,0,8,'thread','threadIdx.x'))
    else:
        domain=partition(enter_axis(root_domain(),axis),i%2==0).unresolved[0]
    measure=measure_domain(domain)
    assert measure.gaps and measure.logical_elements is None and measure.physical_threads is None
    assert scale_work(measure,1,'per_element').value is None


@pytest.mark.parametrize('units',[-1,True,float('nan'),float('inf'),'unknown'])
def test_non_numeric_or_negative_units_remain_work_gaps(units):
    result=scale_work(measure_domain(root_domain()),units,'per_element')
    assert result.value is None and 'work_units_not_interpreted' in result.gaps


def test_large_extent_visits_one_leaf_and_does_not_enumerate_threads():
    calls=[];i=t.Var('i','int64')
    root=tree(t.For(i,0,10**9,t.ForKind.PARALLEL,t.Evaluate(0)),
        callback=lambda n,d:(calls.append(n.source) or Op('elementwise','one',sources=(n.source,)),))
    assert len(calls)==1
    assert next(leaves(root)).measure.logical_elements==10**9


def test_exact_integer_counts_do_not_force_overflowing_float_results():
    domain=root_domain()
    for index in range(35):
        variable=t.Var(f'i{index}','int64')
        domain=enter_axis(domain,ExecutionAxis(SourceRef((str(index),)),variable,0,10**9,'parallel_element'))
    measure=measure_domain(domain)
    assert scale_work(measure,1,'per_element').value==10**315
    result=scale_work(measure,1.,'per_element')
    assert result.value is None and result.gaps==('work_total_not_finite',)


def test_real_emitter_uses_measured_work_and_counts_temporal_loop_once(monkeypatch):
    from conftest import needs_tilesight
    if needs_tilesight.args[0]:pytest.skip('needs pinned TileSight environment')
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.emit import emit_program
    from tilesight_for_tilelang.semantics import program
    def retired(*args,**kwargs):raise AssertionError('old semantic resolver must not run')
    for name in ('prepare_program','_ssa','_mark_carried','_structure_tagged'):
        if hasattr(program,name):monkeypatch.setattr(program,name,retired)
    k,i=t.Var('k','int32'),t.Var('i','int32')
    x,y=[t.decl_buffer((8,),'float32',name=n) for n in ('x','y')]
    stmt=t.For(k,0,3,t.ForKind.SERIAL,t.For(i,0,8,t.ForKind.PARALLEL,
        t.IfThenElse(i!=2,t.BufferStore(y,t.BufferLoad(x,[i])+1,[i]),None)))
    def vocabulary(node,domain):
        assert isinstance(node.statement.value,t.Add)
        # One scalar add from the source expression, not an aggregated Op.ops count.
        return (Op('elementwise','source',ops=(('add',1.,'cuda'),),sources=(node.source,)),)
    root=tree(stmt,callback=vocabulary)
    nodes=list(leaves(root));buffers={};ops=[];maps=[]
    for index,node in enumerate(nodes):
        work=scale_work(node.measure,1,'per_element')
        assert not work.gaps
        names=(f'x{index}',f'y{index}')
        buffers.update({name:Buf(name,'register',(work.value,),'fp32') for name in names})
        op=replace(node.products[0],name=f'add{index}',inputs=(names[0],),output=names[1])
        ops.append(op)
        maps.append((op.name,node.source,node.domain,work))
    neutral=Program(OrderedDict(cta=1),128,{},buffers,
        [LoopN('temporal',3,None,body=ops,sources=(root.source,))],(),False)
    ts=backend.load();emitted=emit_program(neutral,ts.sight,residency=1)
    analysis=backend.analyze(ts,emitted.program,backend.arch(ts))
    assert sum(o.executed_flops for o in analysis.ops.values())==21
    assert analysis.launch('main').kernel_body_s>0
    assert all(site.op.timing is None for site in emitted.program.op_sites())
    assert isinstance(emitted.program.launches[0].body,ts.sight.Loop)
    assert emitted.program.launches[0].body.trip_count==3
    assert [m[3].value for m in maps]==[2,5]
    assert {s.operation:s.source_nodes for s in emitted.sources}=={
        name:(source.node_id,) for name,source,_,_ in maps}
    assert maps[0][1]==maps[1][1]  # Same source, different disjoint effective boxes.
