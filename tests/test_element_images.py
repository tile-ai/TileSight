"""Exact logical tile images; enumeration is used only by independent tests."""

from collections import OrderedDict
from dataclasses import replace
from itertools import product

import pytest

pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.context import ExpressionContext
from tilesight_for_tilelang.semantics.contracts import (
    AccessFact, Buf, Op, ParticipationDomain, Program, SourceBuffer)
from tilesight_for_tilelang.semantics.dependencies.regions import normalize
from tilesight_for_tilelang.semantics.dependencies.recursive import interpret, leaves
from tilesight_for_tilelang.semantics.dependencies.participation import measure_domain, scale_work
from tilesight_for_tilelang.semantics.structure import extract_structure
from test_dependency_regions import fact, points

t=tvm.tirx


def image(expr, domains, *, extents=None, context=None):
    expr=expr if isinstance(expr,tuple) else (expr,)
    ctx=(context or ExpressionContext({})).fork()
    for var,start,size in domains:
        ctx.bind_range(var,tvm.ir.Range.from_min_extent(start,size))
    access=fact(expr,extents or (1,)*len(expr),shape=(10**6,)*len(expr),
        lanes=tuple((v,n,'parallel') for v,_,n in domains))
    return normalize(access,ctx)


@pytest.mark.parametrize('permuted',[False,True])
@pytest.mark.parametrize('origins',[(0,0,0),(2,3,4)])
def test_three_axis_dense_image_and_nonzero_origins(permuted,origins):
    i,j,k=[t.Var(n,'int32') for n in ('i','j','k')]
    domains=list(zip((i,j,k),origins,(3,4,5)))
    if permuted: domains.reverse()
    result=image(i*20+j*5+k,domains)
    begin=origins[0]*20+origins[1]*5+origins[2]
    assert result.bounds is not None and points(result)=={(x,) for x in range(begin,begin+60)}


@pytest.mark.parametrize('i_range,j_range,expected',[
    ((0,8),(0,16),(0,128)),((2,3),(0,16),(32,80)),
    ((2,1),(3,4),(35,39)),((2,3),(3,4),None),((2,3),(0,1),None),
    ((2,3),(3,16),(35,83))])
def test_effective_domain_distinguishes_contiguous_from_holey(i_range,j_range,expected):
    i,j=t.Var('i','int32'),t.Var('j','int32')
    result=image(i*16+j,((i,*i_range),(j,*j_range)))
    if expected is None:
        assert result.bounds is None and result.reason=='lane_image_not_contiguous'
    else:
        assert tuple(map(int,result.bounds[0]))==expected


def test_original_declared_extent_is_not_rebound():
    i,j=t.Var('i','int32'),t.Var('j','int32')
    ctx=ExpressionContext({})
    ctx.bind_range(i,tvm.ir.Range(0,8));ctx.bind_range(j,tvm.ir.Range(2,6))
    access=fact((i*16+j,),(1,),lanes=((i,8,'parallel'),(j,16,'parallel')))
    result=normalize(access,ctx)
    assert result.bounds is None
    assert (int(ctx.ranges[j].min),int(ctx.ranges[j].extent))==(2,4)


def test_broadcast_and_cancelled_lanes_do_not_change_work_or_create_correlation():
    i,j=t.Var('i','int32'),t.Var('j','int32')
    result=image((i-i,j),((i,0,8),(j,0,4)))
    assert points(result)=={(0,x) for x in range(4)}
    assert result.access.executed_elements==8  # Geometry never rewrites original work.
    diagonal=image((i*4+j,i),((i,0,8),(j,0,4)))
    assert diagonal.bounds is None and diagonal.reason=='correlated_lane_image'
    singleton=image((i*4+j,i),((i,3,1),(j,0,4)))
    assert points(singleton)=={(12+x,3) for x in range(4)}


def test_same_spelling_does_not_merge_distinct_lanes_and_duplicates_are_reported():
    i,j=t.Var('lane','int32'),t.Var('lane','int32')
    result=image(i*4+j,((i,0,3),(j,0,4)))
    assert points(result)=={(x,) for x in range(12)}
    duplicate=image(i,((i,0,3),(i,0,3)))
    assert duplicate.bounds is None and duplicate.reason=='duplicate_lane_coordinate'


@pytest.mark.parametrize('kind',['negative','nonlinear','nonconstant','larger_extent'])
def test_unsupported_images_do_not_become_bounding_boxes(kind):
    i,j,k=[t.Var(n,'int32') for n in ('i','j','k')]
    ctx=ExpressionContext({});ctx.bind_range(k,tvm.ir.Range(1,4))
    expr={'negative':-i*4+j,'nonlinear':i*j,'nonconstant':i*k+j,'larger_extent':i*4+j}[kind]
    result=image(expr,((i,0,3),(j,0,4)),extents=(2,) if kind=='larger_extent' else None,context=ctx)
    assert result.bounds is None and result.reason


def test_thread_and_temporal_coordinates_remain_parameters_not_lanes():
    i,j,k,tid=[t.Var(n,'int32') for n in ('i','j','k','tid')]
    ctx=ExpressionContext({})
    ctx.bind_range(k,tvm.ir.Range(0,10));ctx.bind_range(tid,tvm.ir.Range(0,128))
    result=image(k*64+tid*16+i*4+j,((i,0,3),(j,0,4)),context=ctx)
    assert result.bounds is not None
    low,high=result.bounds[0]
    for kv,tv in ((0,0),(2,7)):
        values={k:t.IntImm('int32',kv),tid:t.IntImm('int32',tv)}
        evaluated=tuple(int(ctx.analyzer.simplify(t.stmt_functor.substitute(x,values))) for x in (low,high))
        assert evaluated==(kv*64+tv*16,kv*64+tv*16+12)


def test_overflow_is_checked_before_algebraic_cancellation():
    i,j=t.Var('i','int32'),t.Var('j','int32')
    result=image((i+1)-i+j,((i,2**31-2,2),(j,0,4)))
    assert result.bounds is None and 'finite_width' in result.reason


@pytest.mark.parametrize('dtype',['int64','int8'])
@pytest.mark.parametrize('begin',[0,3])
def test_exact_unit_stride_casts_keep_previous_supported_images(dtype,begin):
    i=t.Var('i','int32')
    region=image(t.Cast(dtype,i),((i,begin,8),))
    assert tuple(map(int,region.bounds[0]))==(begin,begin+8)


def test_narrowing_outside_representable_range_remains_a_gap():
    i=t.Var('i','int32')
    region=image(t.Cast('int8',i),((i,126,4),))
    assert region.bounds is None and 'finite_width' in region.reason


def test_large_dense_image_is_not_enumerated_and_endpoint_cannot_wrap():
    i,j=t.Var('i','int64'),t.Var('j','int64')
    result=image(i*10**6+j,((i,0,10**6),(j,0,10**6)))
    assert tuple(map(int,result.bounds[0]))==(0,10**12)
    edge=image(i*2+j,((i,2**62-2,2),(j,0,2)))
    assert edge.bounds is None and edge.reason=='coordinate_endpoint_not_bounded'


def test_small_coordinate_oracle_checks_all_accepted_affine_images():
    i,j=t.Var('i','int32'),t.Var('j','int32')
    successes=0;holes=0
    for ni,nj,stride,oi,oj in product(range(1,4),range(1,5),range(1,6),(-1,2),(0,3)):
        result=image(i*stride+j,((i,oi,ni),(j,oj,nj)))
        expected={(x*stride+y,) for x in range(oi,oi+ni) for y in range(oj,oj+nj)}
        if result.bounds is not None:
            assert points(result)==expected
            successes+=1
        elif ni>1 and stride>nj:
            holes+=1
            assert len(expected)<max(x[0] for x in expected)-min(x[0] for x in expected)+1
    assert successes and holes


def _source_accesses(node,domain):
    if node.kind!='store':return ()
    stmt=node.statement;loaded=[]
    t.stmt_functor.post_order_visit(stmt.value,
        lambda n:loaded.append(n) if isinstance(n,t.BufferLoad) else None)
    measure=measure_domain(domain)
    lanes=tuple((a.variable,a.extent,a.execution) for a in domain.axes
                if a.execution in ('parallel_element','serial_element'))
    accesses=[]
    for buffer,indices,mode in [(v.buffer,v.indices,'read') for v in loaded]+[(stmt.buffer,stmt.indices,'write')]:
        storage=SourceBuffer(buffer.name,str(buffer.scope()),str(buffer.dtype),
            tuple(int(x) for x in buffer.shape),data=buffer.data,declaration=buffer)
        accesses.append(AccessFact(storage,buffer.name,mode,tuple(map(str,indices)),
            tuple(map(str,indices)),(1,)*len(indices),ParticipationDomain(lane_bindings=lanes),
            'full','fixture_source_operand',measure.logical_elements,None,sources=(node.source,),
            normalized_expressions=tuple(indices)))
    return tuple(accesses)


def test_actual_frozen_gelu_scalar_operands_have_one_logical_tile_image():
    from conftest import example_request
    from tilesight_for_tilelang.entry import resolve
    from tilesight_for_tilelang.capture import capture
    request=example_request('gelu');source=resolve(request)
    captured=capture(source.prim_func,target_arch=request.target_arch,pass_configs=dict(source.pass_configs))
    root=interpret(extract_structure(captured.planned.body),_source_accesses)
    items=list(leaves(root))
    assert len(items)==1
    node=items[0]
    assert node.measure.logical_elements==2048 and node.measure.physical_threads==128
    assert scale_work(node.measure,1,'per_element').value==2048
    assert {a.mode for a in node.products}=={'read','write'}
    for access in node.products:
        region=normalize(access,node.domain)
        assert region.space=='logical' and tuple(map(int,region.bounds[0]))==(0,2048)
        assert region.access is access and access.executed_elements==2048
        assert access.sources==(node.source,)


def test_real_backend_consumes_image_and_unchanged_element_work(monkeypatch):
    from conftest import needs_tilesight
    if needs_tilesight.args[0]:pytest.skip('needs pinned TileSight environment')
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.emit import emit_program
    from tilesight_for_tilelang.semantics import program
    def retired(*args,**kwargs):raise AssertionError('old resolver must not run')
    for name in ('prepare_program','_ssa','_mark_carried','_structure_tagged'):
        if hasattr(program,name):monkeypatch.setattr(program,name,retired)
    i,j=t.Var('i','int32'),t.Var('j','int32')
    x,y=[t.decl_buffer((12,),'float32',name=n,scope='local.fragment') for n in ('x','y')]
    statement=t.For(i,0,3,t.ForKind.PARALLEL,t.For(j,0,4,t.ForKind.PARALLEL,
        t.BufferStore(y,t.BufferLoad(x,[i*4+j])+1,[i*4+j])))
    root=interpret(extract_structure(statement),_source_accesses);node=next(leaves(root))
    regions=tuple(normalize(a,node.domain) for a in node.products)
    assert all(r.bounds is not None for r in regions)
    size=int(regions[-1].bounds[0][1]-regions[-1].bounds[0][0])
    work=scale_work(node.measure,1,'per_element');assert size==work.value==12
    buffers={r.access.value:Buf(r.access.value,'register',(size,),'fp32') for r in regions}
    op=Op('elementwise','add',inputs=('x',),output='y',ops=(('add',1.,'cuda'),),
          accesses=node.products,sources=(node.source,))
    neutral=Program(OrderedDict(cta=1),128,{},buffers,[op],(),False)
    ts=backend.load();emitted=emit_program(neutral,ts.sight,residency=1)
    result=backend.analyze(ts,emitted.program,backend.arch(ts))
    assert sum(o.executed_flops for o in result.ops.values())==12
    assert result.launch('main').kernel_body_s>0
    assert all(site.op.timing is None for site in emitted.program.op_sites())
    assert emitted.sources[0].source_nodes==(node.source.node_id,)
