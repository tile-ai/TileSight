import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind
from test_frontend_loop_averaging import verify_work
from tilesight_for_tilelang.frontend.contracts import payload
from tilesight_for_tilelang.frontend.dependency import analyze_dependencies

pytestmark=needs_tilelang


@pytest.mark.parametrize('nested',[False,True])
def test_parallel_scope_contains_time_loop_without_repeating_logical_work(nested):
    _,t=api();i,j,k=[t.Var(n,'int32') for n in ('i','j','k')]
    a=t.decl_buffer((256,), 'float32',scope='local')
    main=t.For(k,0,32,t.ForKind.SERIAL,t.BufferStore(a,a[j]+1,[j]))
    body=t.SeqStmt([t.BufferStore(a,0.0,[j]),main,t.BufferStore(a,a[j]*2,[j])])
    body=t.For(j,0,256,t.ForKind.PARALLEL,body)
    if nested:body=t.For(i,0,1,t.ForKind.PARALLEL,body)
    source=bind(body);before=payload(source)
    result=analyze_dependencies(source)
    assert payload(source)==before
    scopes=[]
    def walk(n):
        if n.get('composition')=='logical_element_scope':scopes.append(n)
        for child in n.get('items',[]):walk(child)
    walk(result.dependency_plan.structure)
    assert len(scopes)==(2 if nested else 1)
    assert all(n['kind']=='scope' and n['axis'] is None and n['logical_axis_ref'] for n in scopes)
    tree=verify_work(source,result)
    assert all(len(axes)<=1 for axes in tree.enclosing_axes.values())
    main=next(r for r in result.dependency_plan.regions.values() if r.kind=='pipeline')
    assert int(main.axis['extent'].value)==32
    assert any('j' in str(a.offsets) for e in main.events.values() for a in e.accesses)
