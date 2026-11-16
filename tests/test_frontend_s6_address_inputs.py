"""Consume available address evidence without strengthening unknown facts."""
from dataclasses import replace
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind
from test_frontend_call_effects import intrin
from tilesight_for_tilelang.frontend import analyze_s5
from tilesight_for_tilelang.frontend.dependency.facts import Facts

pytestmark = needs_tilelang


@pytest.mark.parametrize('length', [1,2,None])
def test_atomic_pointer_preserves_symbolic_scalar_coordinates_only(length):
    _,t=api();k=t.Var('k','int32')
    shared=t.decl_buffer((2,32),'int32',name='shared',scope='shared')
    index=t.decl_buffer((1,),'int32',name='index',scope='local')
    n=index[0] if length is None else length
    ptr=intrin(t,'handle','tl.access_ptr',shared[k%2,index[0]],n,3)
    atomic=t.Evaluate(intrin(t,'int32','tl.atomic_add_elem_op',ptr,1))
    module=bind(t.For(k,0,8,t.ForKind.SERIAL,atomic))
    facts=Facts(module)
    op=next(o for o in module.operations.values() if o.semantics['opcode']=='tl.atomic_add_elem_op')
    event=facts.event(op.instance_id,{},'')
    assert len(event.accesses)==2
    read,write=event.accesses
    assert read.access_id!=write.access_id and read.event_ref==write.event_ref
    assert (read.mode,write.mode)==('read','write')
    assert not read.exact and not write.exact
    if length==1:
        assert len(read.offsets)==2 and tuple(map(int,read.extents))==(1,1)
        assert read.offsets[1].same_as(index[0]) or str(read.offsets[1])==str(index[0])
        # One known disjoint dimension is enough despite the unknown bin.
        other=replace(write,offsets=((k%2)^1,write.offsets[1]))
        assert facts.compare(read,other,{event.event_id:event})[0]=='disjoint'
    else:
        assert not read.offsets and not read.extents


@pytest.mark.parametrize('attr,value', [(None,None),('tir.noalias',False),
    ('tir.noalias',True),('tirx.noalias',True)])
def test_distinct_external_buffers_require_explicit_noalias(attr,value):
    _,t=api()
    a=t.decl_buffer((4,),'int32',name='a');b=t.decl_buffer((4,),'int32',name='b')
    prim=t.PrimFunc([a.data,b.data],t.BufferStore(b,a[0],[0]),
        buffer_map={a.data:a,b.data:b})
    if attr:
        prim=prim.with_attr(attr,value)
    module=analyze_s5(prim);facts=Facts(module)
    load=next(o for o in module.operations.values() if o.semantics['opcode']=='buffer_load')
    store=next(o for o in module.operations.values() if o.semantics['opcode']=='buffer_store')
    source=facts.event(load.instance_id,{},'');target=facts.event(store.instance_id,{},'')
    result=facts.compare(source.accesses[0],target.accesses[0],
                         {source.event_id:source,target.event_id:target})[0]
    assert result==('disjoint' if value else 'unknown')
    for storage in module.storages.values():
        assert bool(storage.get('noalias_evidence'))==bool(value)


def test_noalias_does_not_separate_views_of_same_parameter():
    _,t=api()
    a=t.decl_buffer((4,),'int32',name='a')
    view=t.decl_buffer((4,),'int32',name='view',data=a.data)
    prim=t.PrimFunc([a.data],t.BufferStore(a,view[0],[0]),
        buffer_map={a.data:a}).with_attr('tir.noalias',True)
    module=analyze_s5(prim);facts=Facts(module)
    events=[facts.event(o.instance_id,{},'') for o in module.operations.values()
            if o.semantics['opcode'] in ('buffer_load','buffer_store')]
    left,right=(e.accesses[0] for e in events)
    assert left.storage_ref==right.storage_ref
    assert facts.compare(left,right,{e.event_id:e for e in events})[0]!='disjoint'
