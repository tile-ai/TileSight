"""A publication writer must establish each upstream shared value separately."""
import pytest
from conftest import needs_tilelang
from test_ws_memory_values import native, ask, check
from test_shared_value_publication import threaded, sync

pytestmark = needs_tilelang


@pytest.mark.parametrize('writer', [0, 7])
def test_upstream_element_uses_the_selected_physical_writer(writer):
    tvm,t,Context=native();tx=t.Var('lane','int32')
    source=t.decl_buffer((32,),'int32',scope='shared')
    target=t.decl_buffer((1,),'int32',scope='shared')
    body=t.SeqStmt([
        t.IfThenElse(tx<32,t.BufferStore(source,tx+9,[tx]),None),
        t.IfThenElse(tx==writer,t.BufferStore(target,source[writer],[0]),None),
        sync(t),check(t,target[0]==writer+9)])
    context=Context({});context.fixed_coordinates[tx]=t.IntImm('int32',17)
    stmt=threaded(tvm,t,tx,body)
    result=ask(stmt,context=context)
    assert result.status=='constant' and int(result.value)==1
    reads=[p for p in result.publications if p.rule=='same_thread_read']
    assert reads and all(p.read_definition_id and p.read_reference_id for p in reads)
    assert all(writer in dict(p.writer_bindings).values() for p in reads)
    ordinary=ask(stmt,ws=False,context=context)
    assert ordinary.status=='unresolved' and ordinary.value_attribution_complete
    assert ordinary.publications==()


@pytest.mark.parametrize('order', ['before','after'])
def test_other_thread_writes_before_or_after_rhs_read_remain_unknown(order):
    tvm,t,_=native();tx=t.Var('lane','int32')
    s=t.decl_buffer((1,),'int32',scope='shared');out=t.decl_buffer((1,),'int32',scope='shared')
    first=t.IfThenElse(tx==0,t.BufferStore(s,16,[0]),None)
    copy=t.IfThenElse(tx==0,t.BufferStore(out,s[0],[0]),None)
    competing=t.IfThenElse(tx==1,t.BufferStore(s,19,[0]),None)
    middle=[competing,copy] if order=='before' else [copy,competing]
    result=ask(threaded(tvm,t,tx,t.SeqStmt([first,*middle,sync(t),check(t,out[0]==16)])))
    assert result.status=='unresolved'
    assert 'memory_same_thread_competing_writer' in result.reasons


def test_later_same_thread_write_does_not_replace_the_rhs_use_version():
    tvm,t,_=native();tx=t.Var('lane','int32')
    s=t.decl_buffer((2,),'int32',scope='shared');out=t.decl_buffer((1,),'int32',scope='shared')
    body=t.SeqStmt([
        t.IfThenElse(tx==0,t.BufferStore(s,16,[0]),None),
        t.IfThenElse(tx==1,t.BufferStore(s,99,[1]),None),
        t.IfThenElse(t.And(tx==0,tx<0),t.BufferStore(s,99,[0]),None),
        t.IfThenElse(tx==0,t.BufferStore(out,s[0],[0]),None),
        t.IfThenElse(tx==0,t.BufferStore(s,19,[0]),None),sync(t),check(t,out[0]==16)])
    result=ask(threaded(tvm,t,tx,body))
    assert result.status=='constant' and int(result.value)==1


def test_separate_thread_branches_connect_an_eight_round_prefix():
    tvm,t,_=native();tx=t.Var('lane','int32');g=t.Var('g','int32')
    prefix=t.decl_buffer((9,),'int32',scope='shared');total=t.decl_buffer((1,),'int32',scope='shared')
    body=t.SeqStmt([
        t.IfThenElse(tx==0,t.BufferStore(prefix,0,[0]),None),
        t.IfThenElse(tx==0,t.For(g,0,8,t.ForKind.SERIAL,
            t.BufferStore(prefix,prefix[g]+2,[g+1])),None),
        t.IfThenElse(tx==0,t.BufferStore(total,prefix[8],[0]),None),
        sync(t),check(t,total[0]==16)])
    result=ask(threaded(tvm,t,tx,body))
    assert result.status=='constant' and int(result.value)==1
    assert any(p.rule=='same_thread_read' for p in result.publications)
    assert any(s.kind.startswith('ws_demand_') for s in result.loop_summaries)


def test_an_earlier_publication_changes_then_restores_the_writer_context():
    tvm,t,Context=native();tx=t.Var('lane','int32')
    a=t.decl_buffer((1,),'int32',scope='shared');b=t.decl_buffer((1,),'int32',scope='shared')
    out=t.decl_buffer((1,),'int32',scope='shared')
    body=t.SeqStmt([
        t.IfThenElse(tx==1,t.BufferStore(a,11,[0]),None),sync(t),
        t.IfThenElse(tx==0,t.BufferStore(b,5,[0]),None),
        t.IfThenElse(tx==0,t.BufferStore(out,a[0]+tx+b[0],[0]),None),
        sync(t),check(t,out[0]==16)])
    context=Context({});context.fixed_coordinates[tx]=t.IntImm('int32',17)
    result=ask(threaded(tvm,t,tx,body),context=context)
    assert result.status=='constant' and int(result.value)==1


def test_unknown_upstream_effect_is_not_hidden_by_same_thread_selection():
    tvm,t,_=native();tx=t.Var('lane','int32')
    s=t.decl_buffer((1,),'int32',scope='shared');out=t.decl_buffer((1,),'int32',scope='shared')
    body=t.SeqStmt([
        t.IfThenElse(tx==0,t.BufferStore(s,16,[0]),None),
        t.Evaluate(t.call_extern('int32','change',s.data)),
        t.IfThenElse(tx==0,t.BufferStore(out,s[0],[0]),None),sync(t),check(t,out[0]==16)])
    result=ask(threaded(tvm,t,tx,body))
    assert result.status=='unresolved' and any('effect' in reason for reason in result.reasons)


def test_prior_publication_does_not_hide_competing_write_in_current_epoch():
    tvm,t,_=native();tx=t.Var('lane','int32')
    s=t.decl_buffer((1,),'int32',scope='shared');out=t.decl_buffer((1,),'int32',scope='shared')
    body=t.SeqStmt([
        t.IfThenElse(tx==0,t.BufferStore(s,16,[0]),None),sync(t),
        t.IfThenElse(tx==0,t.BufferStore(out,s[0],[0]),None),
        t.IfThenElse(tx==1,t.BufferStore(s,19,[0]),None),sync(t),check(t,out[0]==16)])
    result=ask(threaded(tvm,t,tx,body))
    assert result.status=='unresolved'
    assert 'memory_same_thread_competing_writer' in result.reasons


def test_rhs_census_includes_competing_writes_from_other_iterations():
    tvm,t,_=native();tx=t.Var('lane','int32');k=t.Var('k','int32')
    s=t.decl_buffer((3,),'int32',scope='shared');out=t.decl_buffer((1,),'int32',scope='shared')
    body=t.SeqStmt([
        t.For(k,0,2,t.ForKind.SERIAL,t.SeqStmt([
            t.IfThenElse(tx==0,t.SeqStmt([
                t.BufferStore(s,10+k,[k]),t.BufferStore(out,s[k],[0])]),None),
            t.IfThenElse(tx==1,t.BufferStore(s,20+k,[k+1]),None)])),
        sync(t),check(t,out[0]==11)])
    result=ask(threaded(tvm,t,tx,body))
    assert result.status=='unresolved'
    assert 'memory_same_thread_competing_writer' in result.reasons
