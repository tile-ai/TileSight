"""WS publication queries and ordinary-path isolation."""
import pytest
from conftest import needs_tilelang
from test_ws_memory_values import native, ask, check

pytestmark = needs_tilelang


def threaded(tvm, t, tx, body, count=32):
    axis=t.IterVar(tvm.ir.Range(0,count),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    return t.AttrStmt(axis,'thread_extent',count,body)


def sync(t, *args):
    return t.Evaluate(t.call_intrin('int32','tirx.tvm_storage_sync','shared',*args))


@pytest.mark.parametrize('ws',[False,True])
@pytest.mark.parametrize('writer',[0,7])
def test_full_cta_sync_publishes_single_writer_to_a_different_reader(ws,writer):
    tvm,t,Context=native();tx=t.Var('lane','int32');s=t.decl_buffer((1,),'int32',scope='shared')
    body=t.SeqStmt([t.IfThenElse(tx==writer,t.BufferStore(s,tx+16,[0]),None),sync(t),check(t,s[0]==writer+16)])
    context=Context({});context.fixed_coordinates[tx]=t.IntImm('int32',17)
    result=ask(threaded(tvm,t,tx,body),ws=ws,context=context)
    if not ws:
        assert result.status=='unresolved' and result.reasons==('memory_version_unresolved',)
        assert result.value_attribution_complete and not result.publications
        return
    assert result.status=='constant' and int(result.value)==1
    assert any('shared_publish' in x for x in result.definition_ids)
    assert result.publications[-1].rule=='single_writer'
    assert result.publications[-1].examined_threads==32
    assert writer in dict(result.publications[-1].writer_bindings).values()


@pytest.mark.parametrize('ws',[False,True])
def test_reader_address_is_frozen_before_writer_context_is_selected(ws):
    tvm,t,Context=native();tx=t.Var('lane','int32');s=t.decl_buffer((32,),'int32',scope='shared')
    body=t.SeqStmt([t.IfThenElse(tx==0,t.BufferStore(s,91,[17]),None),sync(t),check(t,s[tx]==91)])
    context=Context({});context.fixed_coordinates[tx]=t.IntImm('int32',17)
    result=ask(threaded(tvm,t,tx,body),ws=ws,context=context)
    if not ws:
        assert result.status=='unresolved' and result.reasons==('memory_version_unresolved',)
        assert result.value_attribution_complete and not result.publications
        return
    assert result.status=='constant' and int(result.value)==1


@pytest.mark.parametrize('mode',['absent','partial','named','unknown_writer','multiple'])
def test_uncertain_or_incomplete_publication_is_a_local_gap(mode):
    tvm,t,_=native();tx=t.Var('lane','int32');p=t.Var('p','int32');s=t.decl_buffer((1,),'int32',scope='shared')
    condition=tx==0 if mode!='unknown_writer' else tx==p
    writes=[t.IfThenElse(condition,t.BufferStore(s,16,[0]),None)]
    if mode=='multiple':writes.append(t.IfThenElse(tx==1,t.BufferStore(s,19,[0]),None))
    barrier=[] if mode=='absent' else [t.IfThenElse(tx<16,sync(t),None)] if mode=='partial' else [sync(t,3,32)] if mode=='named' else [sync(t)]
    result=ask(threaded(tvm,t,tx,t.SeqStmt([*writes,*barrier,check(t,s[0]==16)])),ws=True)
    assert result.status=='unresolved'


def test_successive_thread_branches_writing_distinct_elements_are_separate():
    tvm,t,_=native();tx=t.Var('lane','int32');s=t.decl_buffer((2,),'int32',scope='shared')
    body=t.SeqStmt([t.IfThenElse(tx==0,t.BufferStore(s,11,[0]),None),
        t.IfThenElse(tx==1,t.BufferStore(s,19,[1]),None),sync(t),check(t,s[0]+s[1]==30)])
    result=ask(threaded(tvm,t,tx,body),ws=True)
    assert result.status=='constant' and int(result.value)==1


def test_second_sync_starts_a_distinct_publication_epoch():
    tvm,t,_=native();tx=t.Var('lane','int32');s=t.decl_buffer((1,),'int32',scope='shared')
    body=t.SeqStmt([t.IfThenElse(tx==0,t.BufferStore(s,11,[0]),None),sync(t),
        t.IfThenElse(tx==1,t.BufferStore(s,s[0]+8,[0]),None),sync(t),check(t,s[0]==19)])
    result=ask(threaded(tvm,t,tx,body),ws=True)
    assert result.status=='constant' and int(result.value)==1


def test_publication_does_not_authorize_unsynchronized_other_element_reads():
    tvm,t,_=native();tx=t.Var('lane','int32');s=t.decl_buffer((2,),'int32',scope='shared')
    body=t.SeqStmt([t.IfThenElse(tx==1,t.BufferStore(s,11,[1]),None),
        t.IfThenElse(tx==0,t.BufferStore(s,s[1],[0]),None),sync(t),check(t,s[0]==11)])
    assert ask(threaded(tvm,t,tx,body),ws=True).status=='unresolved'


@pytest.mark.parametrize('ws',[False,True])
def test_publication_does_not_hide_unknown_memory_effects(ws):
    tvm,t,_=native();tx=t.Var('lane','int32');s=t.decl_buffer((1,),'int32',scope='shared')
    body=t.SeqStmt([t.IfThenElse(tx==0,t.BufferStore(s,16,[0]),None),
        t.Evaluate(t.call_extern('int32','change',s.data)),sync(t),check(t,s[0]==16)])
    assert ask(threaded(tvm,t,tx,body),ws=ws).status=='unresolved'


def test_shared_publication_and_ws_finite_state_have_separate_boundaries():
    tvm,t,_=native();tx=t.Var('lane','int32');k=t.Var('k','int32');s=t.decl_buffer((5,),'int32',scope='shared')
    setup=t.SeqStmt([t.BufferStore(s,0,[0]),t.For(k,0,4,t.ForKind.SERIAL,t.BufferStore(s,s[k]+k+1,[k+1]))])
    body=t.SeqStmt([t.IfThenElse(tx==0,setup,None),sync(t),check(t,s[4]==10)])
    stmt=threaded(tvm,t,tx,body)
    assert ask(stmt,ws=False).status=='unresolved'
    result=ask(stmt,ws=True)
    assert result.status=='constant' and int(result.value)==1


def test_atomic_effect_cannot_be_replaced_by_a_prior_constant_at_sync():
    tvm,t,_=native();tx=t.Var('lane','int32');s=t.decl_buffer((1,),'int32',scope='shared')
    atomic=t.Evaluate(t.call_intrin('int32',tvm.ir.Op.get('tl.atomic_add_elem_op'),s[0],1))
    body=t.SeqStmt([t.IfThenElse(tx==0,t.BufferStore(s,16,[0]),None),atomic,sync(t),check(t,s[0]==16)])
    result=ask(threaded(tvm,t,tx,body),ws=True)
    assert result.status=='unresolved' and any('effect' in r for r in result.reasons)


def test_writer_authorization_does_not_escape_to_a_later_unsynchronized_write():
    tvm,t,_=native();tx=t.Var('lane','int32');s=t.decl_buffer((1,),'int32',scope='shared')
    body=t.SeqStmt([t.IfThenElse(tx==0,t.BufferStore(s,16,[0]),None),sync(t),
        t.IfThenElse(tx==1,t.BufferStore(s,19,[0]),None),check(t,s[0]==19)])
    assert ask(threaded(tvm,t,tx,body),ws=True).status=='unresolved'


def test_disjoint_write_after_publication_preserves_previous_element():
    tvm,t,_=native();tx=t.Var('lane','int32');s=t.decl_buffer((2,),'int32',scope='shared')
    body=t.SeqStmt([t.IfThenElse(tx==0,t.BufferStore(s,16,[0]),None),sync(t),
        t.IfThenElse(tx==1,t.BufferStore(s,19,[1]),None),sync(t),check(t,s[0]==16)])
    result=ask(threaded(tvm,t,tx,body),ws=True)
    assert result.status=='constant' and int(result.value)==1
    assert {p.rule for p in result.publications}=={'unchanged','single_writer'}


def test_uniform_writes_do_not_require_a_unique_thread():
    tvm,t,_=native();tx=t.Var('lane','int32');s=t.decl_buffer((1,),'int32',scope='shared')
    result=ask(threaded(tvm,t,tx,t.SeqStmt([t.BufferStore(s,16,[0]),sync(t),check(t,s[0]==16)])),ws=True)
    assert result.status=='constant' and int(result.value)==1
    assert result.publications[-1].rule=='uniform'


def test_multiple_physical_axes_and_aliases_use_the_declared_cta_domain():
    tvm,t,Context=native();tx=t.Var('x','int32');ty=t.Var('y','int32');alias=t.Var('saved','int32')
    s=t.decl_buffer((1,),'int32',scope='shared')
    body=t.SeqStmt([t.Bind(alias,tx+4*ty),t.IfThenElse(alias==4,t.BufferStore(s,alias+10,[0]),None),
                   sync(t),check(t,s[0]==14)])
    yaxis=t.IterVar(tvm.ir.Range(0,4),ty,t.IterVar.ThreadIndex,'threadIdx.y')
    stmt=threaded(tvm,t,tx,t.AttrStmt(yaxis,'thread_extent',4,body),4)
    context=Context({});context.fixed_coordinates.update({tx:t.IntImm('int32',3),ty:t.IntImm('int32',3)})
    result=ask(stmt,ws=True,context=context)
    assert result.status=='constant' and int(result.value)==1
    assert result.publications[-1].examined_threads==16


def test_flat_long_write_history_does_not_consume_python_recursion_depth():
    tvm,t,_=native();tx=t.Var('lane','int32');s=t.decl_buffer((1,),'int32',scope='shared')
    body=t.SeqStmt([*(t.BufferStore(s,i,[0]) for i in range(1200)),sync(t),check(t,s[0]==1199)])
    result=ask(threaded(tvm,t,tx,body,1),ws=True)
    assert result.status=='constant' and int(result.value)==1


def test_repeated_static_sync_does_not_stand_in_for_dynamic_epochs():
    tvm,t,_=native();tx=t.Var('lane','int32');k=t.Var('k','int32')
    s=t.decl_buffer((1,),'int32',scope='shared')
    body=t.For(k,0,2,t.ForKind.SERIAL,t.SeqStmt([
        t.IfThenElse(tx==0,t.BufferStore(s,k,[0]),None),
        sync(t),check(t,s[0]==k)]))
    result=ask(threaded(tvm,t,tx,body),ws=True)
    assert result.status=='unresolved'
    assert any('publication_epoch_loop_unresolved' in reason for reason in result.reasons)


def test_new_shared_effect_rule_does_not_change_ordinary_private_values():
    tvm,t,_=native();cell=t.decl_buffer((1,),'int32',scope='local.var')
    atomic=t.Evaluate(t.call_intrin('int32',tvm.ir.Op.get('tl.atomic_add_elem_op'),cell[0],1))
    stmt=t.SeqStmt([t.BufferStore(cell,16,[0]),atomic,check(t,cell[0]==16)])
    # Preserve the frozen ordinary-path contract; this is not a claim that
    # the old path models the numerical effect of this call.
    result=ask(stmt,ws=False)
    assert result.status=='constant' and int(result.value)==1
    assert not result.publications


@pytest.mark.parametrize('scope',['global','shared'])
def test_new_shared_effect_rule_does_not_shadow_unversioned_supplied_input(scope):
    tvm,t,Context=native();buffer=t.decl_buffer((1,),'int32',scope=scope)
    context=Context({});context.contents[buffer.data]=((1,),(16,));context.content_views[buffer.data]=buffer
    atomic=t.Evaluate(t.call_intrin('int32',tvm.ir.Op.get('tl.atomic_add_elem_op'),buffer[0],1))
    result=ask(t.SeqStmt([atomic,check(t,buffer[0]==16)]),ws=False,context=context)
    assert result.status=='constant' and int(result.value)==1
    assert not result.publications


def test_shared_atomic_index_does_not_invalidate_ordinary_private_index_cell():
    tvm,t,_=native();index=t.decl_buffer((1,),'int32',scope='local.var')
    shared=t.decl_buffer((1,),'int32',scope='shared')
    atomic=t.Evaluate(t.call_intrin('int32',tvm.ir.Op.get('tl.atomic_add_elem_op'),shared[index[0]],1))
    stmt=t.SeqStmt([t.BufferStore(index,0,[0]),t.BufferStore(shared,16,[0]),atomic,check(t,index[0]==0)])
    result=ask(stmt,ws=False)
    assert result.status=='constant' and int(result.value)==1
    assert not result.publications
