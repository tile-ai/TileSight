"""Source-coordinate inversion must retain sparse membership and lifetimes."""
from dataclasses import replace
from itertools import product

import pytest
pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.dependencies.sync_ordinals import build_sync_ordinal_map
from tilesight_for_tilelang.semantics.dependencies.sync_streams import rank_sync_streams
from tilesight_for_tilelang.semantics.dependencies.participants import _bounds
from test_sync_facts import barrier, block, call, collect, frozen_inventory
from test_sync_streams import arrive, evaluate
from test_sync_cursors import streams
from test_recursive_kernel_context import binding
from test_recursive_scalar_state import loop

t=tvm.tirx


def at(view, value, q):
    expr=t.stmt_functor.substitute(value,{view.ordinal:t.IntImm('int64',q)})
    return evaluate(expr)


def maps(result):
    return [build_sync_ordinal_map(result,s,f) for s in result.summaries
            for f in s.families if f.advances]


def check_small(view):
    assert not view.gaps,view.gaps
    family=view.family
    axes=[a for a in family.domain.axes if a.execution=='temporal' and
          not any(a is e for e in family.epoch_axes)]
    expected={}
    for values in product(*(range(*_bounds(family.domain,a)) for a in axes)):
        mapping={a.variable:t.IntImm(a.variable.dtype,v) for a,v in zip(axes,values)}
        if family.visit is not None:
            coordinate=next(v for a,v in zip(axes,values) if a is family.visit.axis)
            if coordinate%family.visit.period!=family.visit.residue:continue
        rank=family.rank if type(family.rank) is not int else t.IntImm('int64',family.rank)
        q=evaluate(t.stmt_functor.substitute(rank,mapping))
        assert q not in expected
        expected[q]=values
    for q in range(view.bounds[0]-2,view.bounds[1]+3):
        assert bool(at(view,view.image,q))==(q in expected)
        if q in expected:
            assert tuple(at(view,v,q) for _,v in view.coordinates)==expected[q]


def test_constant_and_singleton_keep_original_axes():
    b=barrier(slots=1);i=t.Var('i','int32')
    result=streams([b],t.SeqStmt([arrive(b),t.For(i,7,1,t.ForKind.SERIAL,arrive(b))]))
    first,second=maps(result)
    assert not first.gaps and first.bounds==(0,0) and first.coordinates==()
    assert not second.gaps and second.bounds==(1,1) and len(second.coordinates)==1
    assert at(second,second.coordinates[0][1],1)==7


@pytest.mark.parametrize('outer,inner',[(2,3),(3,2),(1,5)])
def test_nested_sparse_rank_images_reject_holes(outer,inner):
    b=barrier(slots=1);i=t.Var('i','int32');j=t.Var('j','int32')
    result=streams([b],loop(i,outer,t.SeqStmt([arrive(b),loop(j,inner,arrive(b))])))
    for view in maps(result):check_small(view)


def test_addressed_slot_and_negative_origins_are_symbolic():
    b=barrier(slots=3);i=t.Var('i','int32')
    result=streams([b],t.For(i,-7,12,t.ForKind.SERIAL,arrive(b,i%3)))
    assert len(maps(result))==3
    for view in maps(result):check_small(view)


def test_repeated_channel_has_distinct_sparse_ordinal_images():
    b=barrier(slots=1);i=t.Var('i','int32')
    result=streams([b],loop(i,4,t.SeqStmt([arrive(b),arrive(b)])))
    a,c=maps(result)
    check_small(a);check_small(c)
    assert [at(a,a.image,q) for q in range(8)]==[1,0,1,0,1,0,1,0]


def test_same_printed_variable_names_do_not_alias():
    b=barrier(slots=1);i=t.Var('i','int32');j=t.Var('i','int32')
    result=streams([b],loop(i,2,loop(j,3,arrive(b))))
    view,=maps(result);check_small(view)
    assert len(view.coordinates)==2 and view.coordinates[0][0] is not view.coordinates[1][0]


def test_named_nonblocking_prime_offsets_arrival_but_not_release():
    prime=t.Evaluate(call('tl.named_barrier_arrive',1,32))
    sync=t.Evaluate(call('tirx.tvm_storage_sync',t.StringImm('shared'),1,32))
    i=t.Var('i','int32');result=streams([],t.SeqStmt([prime,loop(i,4,sync)]))
    s,=result.summaries;f=s.families[1]
    arrival=build_sync_ordinal_map(result,s,f)
    release=build_sync_ordinal_map(result,s,f,'release')
    assert not arrival.gaps and not release.gaps
    assert arrival.bounds==(1,4) and release.bounds==(0,3)
    assert at(arrival,arrival.coordinates[0][1],1)==0
    assert at(release,release.coordinates[0][1],1)==1
    assert build_sync_ordinal_map(result,s,s.families[0],'release').gaps


def test_initialization_epoch_is_not_inverted_or_dropped_from_family():
    b=barrier(slots=1);tx=t.Var('tx','int32');i=t.Var('i','int32');j=t.Var('j','int32')
    inv,part=collect(binding(tx,'threadIdx.x',32,loop(i,9,block([b],loop(j,3,arrive(b))))))
    view,=maps(rank_sync_streams(inv,part))
    assert not view.gaps and view.bounds==(0,2)
    assert len(view.family.epoch_axes)==1 and len(view.coordinates)==1
    assert view.family.epoch_axes[0].variable.same_as(i)
    assert view.coordinates[0][0].variable.same_as(j)


def test_coherent_guard_stays_in_original_domain():
    b=barrier(slots=1);bid=t.Var('bid','int32');tx=t.Var('tx','int32');i=t.Var('i','int32')
    inv,part=collect(block([b],binding(bid,'blockIdx.x',4,binding(tx,'threadIdx.x',32,
        t.IfThenElse(bid<2,loop(i,3,arrive(b)),None)))))
    result=rank_sync_streams(inv,part);view,=maps(result)
    assert not view.gaps
    axis=next(a for a in view.family.domain.axes if a.variable.same_as(bid))
    assert _bounds(view.family.domain,axis)==(0,2)
    assert all(a is not axis for a,_ in view.coordinates)


def test_slot_selection_on_initialization_epoch_remains_in_image():
    b=barrier(slots=3);tx=t.Var('tx','int32');i=t.Var('i','int32')
    inv,part=collect(binding(tx,'threadIdx.x',32,
        loop(i,6,block([b],arrive(b,i%3)))))
    views=maps(rank_sync_streams(inv,part))
    assert len(views)==3
    for view in views:
        assert not view.gaps and view.coordinates==()
        for epoch in range(6):
            for q in (-1,0,1):
                expr=t.stmt_functor.substitute(view.image,
                    {view.ordinal:t.IntImm('int64',q),i:t.IntImm('int32',epoch)})
                assert bool(evaluate(expr))==(q==0 and epoch%3==view.family.slot)


@pytest.mark.parametrize('dtype,begin,extent',[
    ('int32',-1_000_000_000,2_000_000_001),
    ('int64',-2_000_000_000,3_000_000_001),
])
def test_negative_origin_large_span_uses_wide_inverse_arithmetic(dtype,begin,extent):
    b=barrier(slots=1);i=t.Var('i',dtype)
    result=streams([b],t.For(i,t.IntImm(dtype,begin),
        t.IntImm(dtype,extent),t.ForKind.SERIAL,arrive(b)))
    view,=maps(result)
    assert not view.gaps,view.gaps
    assert view.bounds==(0,extent-1) and len(view.coordinates)==1
    for q in (0,-begin,extent-1):
        assert at(view,view.image,q)==1
        assert at(view,view.coordinates[0][1],q)==q+begin


@pytest.mark.parametrize('kind',['constant','nonlinear','overflow'])
def test_noninvertible_or_unsafe_rank_does_not_manufacture_coordinates(kind):
    b=barrier(slots=1);i=t.Var('i','int32');result=streams([b],loop(i,300,arrive(b)))
    s,=result.summaries;f,=s.families
    value={'constant':t.IntImm('int64',0),'nonlinear':i*i,
           'overflow':t.Cast('int8',i)-t.Cast('int8',i)}[kind]
    cursors=tuple(replace(c,value=value) if c.identity is f.effect.identity and
                  c.channel==f.channel else c for c in f.cursors)
    changed=replace(f,rank=value,cursors=cursors);summary=replace(s,families=(changed,))
    changed_result=replace(result,summaries=(summary,))
    view=build_sync_ordinal_map(changed_result,summary,changed)
    assert view.gaps and not view.coordinates and view.bounds is None


def test_unowned_occurrence_is_not_interpreted():
    b=barrier(slots=1);result=streams([b],arrive(b));s,=result.summaries;f,=s.families
    assert build_sync_ordinal_map(result,s,replace(f)).gaps==('sync_cursor_occurrence_not_owned',)


@pytest.mark.parametrize('name',['gemm','gqa','gelu','sum'])
def test_frozen_every_advancing_family_has_exact_finite_inverse(name):
    inv,part=frozen_inventory(name);result=rank_sync_streams(inv,part)
    views=maps(result)
    assert len(views)=={'gemm':12,'gqa':44,'gelu':0,'sum':0}[name]
    for view in views:check_small(view)
    for s in result.summaries:
        for f in s.families:
            if f.effect.kind=='arrive_wait':
                view=build_sync_ordinal_map(result,s,f,'release')
                assert not view.gaps,view.gaps
