"""Tile-set algebra: finite enumeration is a small test oracle, never runtime."""

from dataclasses import replace
from itertools import product

import pytest

pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.context import ExpressionContext
from tilesight_for_tilelang.semantics.contracts import AccessFact, ParticipationDomain, SourceBuffer
from tilesight_for_tilelang.semantics.dependencies.regions import normalize as normalize_region, compare, subtract

t = tvm.tirx


def normalize(access, context=None):
    """Standalone fixture boundary; production regions never bind domains."""
    ctx = (context or ExpressionContext({})).fork()
    domain = access.participation
    bindings = domain.lane_bindings + tuple((v, n, 'coordinate') for v, _, n in domain.coordinate_bindings)
    for var, size, _ in bindings:
        if var not in ctx.ranges and type(size) is int:
            ctx.bind_range(var, tvm.ir.Range.from_min_extent(0, size))
    if domain.physical_binding is not None and domain.physical_threads is not None:
        var = domain.physical_binding
        if var not in ctx.ranges:
            begin, end = domain.physical_threads
            ctx.bind_range(var, tvm.ir.Range.from_min_extent(begin, end-begin))
    return normalize_region(access, ctx)


def fact(start=(0,), size=(8,), *, shape=(32,), storage=None, lanes=(), guards=(), proof='full_region'):
    storage = storage or SourceBuffer('a', 'shared', 'fp32', shape)
    return AccessFact(storage, 'v', 'write', tuple(map(str,start)), tuple(map(str,start)), size,
        ParticipationDomain(lane_bindings=lanes, predicate_expressions=guards), 'full', proof,
        8, 8, normalized_expressions=tuple(t.IntImm('int32', x) if type(x) is int else x for x in start))


def box(start=(0,), size=(8,), **kw):
    return normalize(fact(start, size, **kw))


@pytest.mark.parametrize('start,size,expected', [(0,8,'equal'), (2,3,'contains'), (-1,10,'within'),
                                                (6,8,'overlap'), (8,4,'disjoint'), (2,0,'disjoint')])
def test_one_dimensional_relations(start,size,expected):
    assert compare(box(), box((start,), (size,))).kind == expected


def points(region):
    if region.empty:
        return set()
    return set(product(*(range(int(lo),int(hi)) for lo,hi in region.bounds)))


def test_subtraction_exact_disjoint_residuals():
    full = box((0,0),(5,6),shape=(8,8))
    for x,y,w,h in product(range(-1,6),range(-1,7),range(4),range(4)):
        cut = box((x,y),(w,h),shape=(8,8))
        residual,reason = subtract(full,cut)
        assert not reason and residual is not None
        sets = [points(r) for r in residual]
        assert set().union(*sets) == points(full)-points(cut)
        assert sum(map(len,sets)) == len(set().union(*sets))
        assert len(residual) <= 4


def test_large_box_does_not_enumerate_elements():
    full=box((0,0),(10**6,10**6),shape=(10**6,10**6))
    parts,reason=subtract(full,box((2,3),(4,5),shape=(10**6,10**6)))
    assert not reason and len(parts)==4


@pytest.mark.parametrize('rank',[1,2])
def test_symbolic_zero_or_positive_slabs_are_not_discarded(rank):
    n,m=t.Var('n','int32'),t.Var('m','int32')
    ctx=ExpressionContext({})
    for var in (n,m): ctx.bind_range(var,tvm.ir.Range.from_min_extent(0,5))
    full=normalize(fact((0,)*rank,(10,)*rank,shape=(10,)*rank),ctx)
    cut=normalize(fact((n,m)[:rank],(2,)*rank,shape=(10,)*rank),ctx)
    residual,reason=subtract(full,cut,ctx)
    assert not reason and residual is not None
    def evaluate(region, bindings):
        return replace(region,bounds=tuple(tuple(int(tvm.arith.Analyzer().simplify(
            t.stmt_functor.substitute(e,bindings))) for e in axis) for axis in region.bounds))
    for nv,mv in product(range(5),range(5)):
        bindings={n:t.IntImm('int32',nv),m:t.IntImm('int32',mv)}
        sets=[points(evaluate(r,bindings)) for r in residual]
        assert set().union(*sets)==points(full)-points(evaluate(cut,bindings))
        assert sum(map(len,sets))==len(set().union(*sets))
    # Also exercise an upper residual that is zero only at one valid input.
    edge=normalize(fact((n,)*rank,(6,)*rank,shape=(10,)*rank),ctx)
    upper,reason=subtract(full,edge,ctx)
    assert not reason
    for nv in range(5):
        bindings={n:t.IntImm('int32',nv)}
        assert set().union(*(points(evaluate(r,bindings)) for r in upper))==points(full)-points(evaluate(edge,bindings))


def test_symbolic_identity_nonzero_start_and_distinct_same_named_variables():
    i,j=t.Var('k','int32'),t.Var('k','int32')
    ctx=ExpressionContext({})
    for var in (i,j): ctx.bind_range(var,tvm.ir.Range.from_min_extent(4,8))
    a=normalize(fact((i,),(2,)),ctx)
    b=normalize(fact((i+2,),(2,)),ctx)
    c=normalize(fact((j,),(2,)),ctx)
    assert compare(a,b,ctx).kind=='disjoint'
    assert compare(a,c,ctx).kind=='unresolved'
    assert compare(a,normalize(fact((i,),(2,)),ctx),ctx).kind=='equal'


def test_lane_permutation_and_broadcast_image_preserve_work():
    i,j=t.Var('i','int32'),t.Var('j','int32')
    access=fact((j,i),(1,1),shape=(5,3),lanes=((i,3,'parallel'),(j,5,'parallel')))
    region=normalize(access)
    assert points(region)==set(product(range(5),range(3)))
    assert region.access is access and region.access.executed_elements==8
    broadcast=normalize(fact((i,),(1,),lanes=((i,3,'parallel'),(j,5,'parallel'))))
    assert points(broadcast)=={(0,),(1,),(2,)}


@pytest.mark.parametrize('kind',['stride','diagonal','digits','guard','unknown_guard','coupled'])
def test_nonrectangular_or_unresolved_images_stay_indexed(kind):
    i,j=t.Var('i','int32'),t.Var('j','int32')
    lanes=((i,8,'parallel'),)
    guards=()
    start,size,shape=(i*2,),(1,),(16,)
    if kind=='diagonal': start,size,shape=(i,i),(1,1),(8,8)
    if kind=='digits': start,size,shape=(i//4,i%4),(1,1),(2,4)
    if kind=='guard': start,guards=(i,),(i<3,)
    if kind=='unknown_guard': start,guards=(i,),(j==1,)
    if kind=='coupled': start,lanes=(i,),((i,j,'parallel'),)
    result=normalize(fact(start,size,shape=shape,lanes=lanes,guards=guards))
    assert result.bounds is None and result.reason
    assert compare(result,result).kind=='unresolved'
    assert subtract(result,result)[0] is None


def test_known_true_guard_and_bound_input():
    i,n=t.Var('i','int32'),t.Var('n','int32')
    ctx=ExpressionContext({n:1})
    result=normalize(fact((i,),(1,),lanes=((i,8,'parallel'),),guards=(i<8,t.EQ(n,1))),ctx)
    assert result.bounds is not None


@pytest.mark.parametrize('make_guard',[lambda x:t.EQ(t.Div(x,x),1), lambda x:t.EQ(t.Mod(x,x),0)])
def test_guard_unsupported_arithmetic_cannot_be_simplified_into_box(make_guard):
    x=t.Var('x','int32')
    result=normalize(fact((0,),(8,),lanes=((x,8,'parallel'),),guards=(make_guard(x),)))
    assert result.bounds is None and 'guard' in result.reason


@pytest.mark.parametrize('dtype',['int32','int64'])
@pytest.mark.parametrize('kind',['address','guard'])
def test_signed_minimum_remainder_cannot_be_assumed_safe(dtype,kind):
    x=t.Var('x',dtype)
    expr=t.FloorMod(x,t.IntImm(dtype,-1))
    access=fact((expr,),(1,)) if kind=='address' else fact((0,),(8,),guards=(t.EQ(expr,t.IntImm(dtype,0)),))
    assert normalize(access).bounds is None


def test_existing_thread_participant_domain_is_used_for_guard():
    tid=t.Var('threadIdx.x','int32')
    access=fact((0,),(8,))
    access=replace(access,participation=ParticipationDomain(physical_binding=tid,
        physical_threads=(128,256),predicate_expressions=(tid>=128,tid<256)))
    assert normalize(access).bounds is not None


@pytest.mark.parametrize('expr', [lambda x:t.Cast('int8',x), lambda x:(x+1)-x])
def test_intermediate_overflow_and_narrowing_not_erased(expr):
    i=t.Var('i','int32')
    ctx=ExpressionContext({})
    ctx.bind_range(i,tvm.ir.Range.from_min_extent(2**31-2,2))
    result=normalize(fact((expr(i),),(1,)),ctx)
    assert result.bounds is None


def test_private_lanes_do_not_collapse_to_single_shared_scalar():
    i=t.Var('i','int32')
    storage=SourceBuffer('private','local.var','fp32',(1,))
    result=normalize(fact((0,),(1,),storage=storage,lanes=((i,8,'parallel'),),proof='private_lane_value'))
    assert result.bounds is None and 'private_lane' in result.reason


def test_allocation_identity_is_not_logical_frame_identity():
    data=t.Var('p','handle')
    a=SourceBuffer('a','local.fragment','fp32',(4,4),data=data)
    b=replace(a,shape=(2,8))
    left=box((0,0),(4,4),storage=a)
    right=box((0,0),(2,8),storage=b)
    assert compare(left,right).kind=='unresolved'
    assert compare(left,left).kind=='equal'


def test_byte_aliases_are_on_demand_and_contiguous_only():
    data=t.Var('p','handle')
    a=SourceBuffer('a','shared','fp32',(8,),data=data)
    b=SourceBuffer('b','shared','fp16',(16,),data=data)
    left=box((0,),(8,),storage=a)
    same=compare(left,left)
    assert same.kind=='equal' and not same.used_bytes
    alias=compare(left,box((0,),(16,),storage=b))
    assert alias.kind=='equal' and alias.used_bytes
    offset=replace(b,element_offset='8')
    assert compare(left,box((0,),(16,),storage=offset)).kind=='overlap'
    stride=replace(b,strides=('2',))
    assert compare(left,box((0,),(16,),storage=stride)).kind=='unresolved'
    symbol=replace(b,element_offset='symbolic_offset')
    assert compare(left,box((0,),(16,),storage=symbol)).kind=='unresolved'
    other=replace(a,storage_id='other',data=t.Var('p','handle'))
    assert compare(left,box((0,),(8,),storage=other)).kind=='disjoint'
    declaration=t.decl_buffer((8,),dtype='float32')
    original=replace(a,declaration=declaration,data=declaration.data)
    shifted=replace(original,element_offset='1')
    assert compare(box((0,),(8,),storage=original),box((0,),(8,),storage=shifted)).kind=='overlap'


def test_zero_lane_domain_and_selected_scalar():
    i=t.Var('i','int32')
    region=normalize(fact((i,),(1,),lanes=((i,0,'parallel'),)))
    assert region.bounds is not None and not points(region)
    assert compare(box((3,),(1,)),box((4,),(1,))).kind=='disjoint'


@pytest.mark.parametrize('name',['gemm','gqa','gelu','sum'])
def test_real_access_facts_do_not_change_workload(name, monkeypatch):
    from conftest import example_profile
    from tilesight_for_tilelang.semantics.collector import freeze
    from tilesight_for_tilelang.semantics.provenance import semantic_nodes
    from tilesight_for_tilelang.semantics.contracts import Op
    import importlib.util
    profile=example_profile(name)
    operations=[o for o in semantic_nodes(profile.program.items) if isinstance(o,Op)]
    before=repr(freeze(operations))
    def no_ledger(*args,**kwargs):
        raise AssertionError('region normalization must not run a global version ledger')
    if importlib.util.find_spec('tilesight_for_tilelang.semantics.reaching_versions'):
        from tilesight_for_tilelang.semantics import reaching_versions
        monkeypatch.setattr(reaching_versions,'analyze_versions',no_ledger)
    regions=[normalize(a) for o in operations for a in o.accesses]
    assert regions and any(r.bounds is not None for r in regions)
    assert all(r.bounds is not None or r.reason for r in regions)
    assert repr(freeze(operations))==before
