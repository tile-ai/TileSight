"""Symbolic recurrence values, not stage-selector or barrier closure."""

from dataclasses import replace
from itertools import product

import pytest
pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.dependencies.domains import constant, resolve
from test_recursive_scalar_state import scalar,store,read,parse,domains,loop,walk

t=tvm.tirx


def at(expr,domain,var,value):
    context=domain.expression_context.fork(range_overrides={var:tvm.ir.Range.from_min_extent(
        t.IntImm(var.dtype,value),t.IntImm('int64',1))})
    return constant(expr,replace(domain,expression_context=context))


@pytest.mark.parametrize('initial,step,start',[(2,3,0),(12,-2,3),(-7,0,-3)])
@pytest.mark.parametrize('update_first',[False,True])
def test_symbolic_values_follow_update_position_and_export_exact_exit(initial,step,start,update_first):
    s=scalar();k=t.Var('round','int32')
    update=store(s,read(s)+step)
    body=t.SeqStmt([update,t.Evaluate(read(s))] if update_first else [t.Evaluate(read(s)),update])
    result=parse(store(s,initial),loop(k,5,body,start=start),t.Evaluate(read(s)))
    uses=[n.domain for n in walk(result) if n.kind=='evaluate' and any(a.variable.same_as(k) for a in n.domain.axes)]
    assert len(uses)==1
    for i in range(5):assert at(read(s),uses[0],k,start+i)==initial+(i+int(update_first))*step
    assert constant(read(s),domains(result)[-1])==initial+5*step
    assert domains(result)[-1].expression_context.definitions[s.data] is None


def test_pre_update_lexical_capture_stays_pre_update():
    s=scalar();k=t.Var('k','int32');v=t.Var('before','int32')
    result=parse(store(s,3),loop(k,4,t.SeqStmt([t.Bind(v,read(s)),store(s,read(s)+2),t.Evaluate(v)])),t.Evaluate(read(s)))
    captured=[n.domain for n in walk(result) if n.kind=='evaluate' and n.domain.axes][0]
    assert [at(v,captured,k,i) for i in range(4)]==[3,5,7,9]
    assert constant(read(s),domains(result)[-1])==11


def test_segmented_loops_use_previous_exact_counter_exit():
    s=scalar();k=t.Var('k','int32');j=t.Var('j','int32')
    result=parse(store(s,0),loop(k,3,store(s,read(s)+1)),
                 loop(j,4,t.SeqStmt([t.Evaluate(read(s)),store(s,read(s)+1)]),start=3),t.Evaluate(read(s)))
    use=[n.domain for n in walk(result) if n.kind=='evaluate' and n.domain.axes][0]
    assert [at(read(s),use,j,i) for i in range(3,7)]==[3,4,5,6]
    assert constant(read(s),domains(result)[-1])==7


def ws_scope(body):
    return t.AttrStmt(tvm.runtime.convert([128,256]),'kWarpSpecializationScope',0,body)


@pytest.mark.parametrize('depth',[0,1,2])
def test_metadata_wrapping_preserves_recurrence_values_and_exit(depth):
    s=scalar(); k=t.Var('k','int32')
    body=t.SeqStmt([t.Evaluate(read(s)),store(s,read(s)+2),t.Evaluate(read(s))])
    for _ in range(depth): body=ws_scope(body)
    result=parse(store(s,3),loop(k,4,body),t.Evaluate(read(s)))
    uses=[n.domain for n in walk(result) if n.kind=='evaluate' and n.domain.axes]
    assert len(uses)==2
    assert [at(read(s),uses[0],k,i) for i in range(4)]==[3,5,7,9]
    assert [at(read(s),uses[1],k,i) for i in range(4)]==[5,7,9,11]
    assert constant(read(s),domains(result)[-1])==11


@pytest.mark.parametrize('mode',['branch','loop','multiple','escape','opaque','local','overflow'])
def test_metadata_wrapping_does_not_hide_counter_obstacles(mode):
    s=scalar(); k=t.Var('k','int32'); j=t.Var('j','int32'); p=t.Var('p','bool')
    update=store(s,read(s)+1)
    body=update
    if mode=='branch': body=t.IfThenElse(p,update,None)
    if mode=='loop': body=loop(j,2,update)
    if mode=='multiple': body=t.SeqStmt([ws_scope(update),update])
    if mode=='escape': body=t.SeqStmt([t.Evaluate(t.call_extern('int32','opaque',s.data)),update])
    if mode=='opaque': body=t.AttrStmt(t.IntImm('int32',0),'unknown',1,update)
    if mode=='local':
        block=t.SBlock([],[],[],'local',store(s,0),alloc_buffers=[s])
        body=t.SeqStmt([t.SBlockRealize([],t.const(True,'bool'),block),update])
    result=parse(store(s,2**31-2 if mode=='overflow' else 0),loop(k,4,ws_scope(body)),t.Evaluate(read(s)))
    assert constant(read(s),domains(result)[-1]) is None


@pytest.mark.parametrize('mode',['conditional','multiple','nested','predicated','escape','opaque','parallel'])
def test_unadmitted_counter_updates_remain_unknown(mode):
    s=scalar();k=t.Var('k','int32');j=t.Var('j','int32');p=t.Var('p','bool')
    update=store(s,read(s)+1)
    body=update
    if mode=='conditional':body=t.IfThenElse(p,update,None)
    if mode=='multiple':body=t.SeqStmt([update,update])
    if mode=='nested':body=loop(j,2,update)
    if mode=='predicated':body=t.BufferStore(s,read(s)+1,[0],predicate=read(s)==0)
    if mode=='escape':body=t.SeqStmt([t.Evaluate(t.call_extern('int32','opaque',s.data)),update])
    if mode=='opaque':body=t.SeqStmt([t.AttrStmt(t.IntImm('int32',0),'opaque',1,t.Evaluate(1)),update])
    result=parse(store(s,0),loop(k,4,body,kind=t.ForKind.PARALLEL if mode=='parallel' else None),t.Evaluate(read(s)))
    assert constant(read(s),domains(result)[-1]) is None


def test_same_backing_data_different_scalar_view_is_not_self_update():
    s=scalar();alias=t.decl_buffer((1,),'int32',data=s.data,elem_offset=1,scope='local.var',name='alias')
    k=t.Var('k','int32')
    result=parse(store(s,0),loop(k,4,store(s,read(alias)+1)),t.Evaluate(read(s)))
    assert constant(read(s),domains(result)[-1]) is None


@pytest.mark.parametrize('initial,step,expected',[(2**31-5,1,2**31-1),(2**31-4,1,None),(-2**31+4,-1,-2**31),(-2**31+3,-1,None)])
def test_final_update_must_fit_source_integer_type(initial,step,expected):
    s=scalar();k=t.Var('k','int32')
    result=parse(store(s,initial),loop(k,4,store(s,read(s)+step)),t.Evaluate(read(s)))
    assert constant(read(s),domains(result)[-1])==expected


def test_large_int64_loop_is_not_unrolled():
    s=scalar(dtype='int64');k=t.Var('k','int64')
    result=parse(store(s,3),loop(k,10**9,store(s,read(s)+t.IntImm('int64',2))),t.Evaluate(read(s)))
    assert len(domains(result))==3
    assert constant(read(s),domains(result)[-1])==2000000003


def test_subtraction_and_commuted_addition_are_source_patterns():
    for rhs,expected in ((lambda s:read(s)-2,2),(lambda s:3+read(s),22)):
        s=scalar();k=t.Var('k','int32')
        result=parse(store(s,10),loop(k,4,store(s,rhs(s))),t.Evaluate(read(s)))
        assert constant(read(s),domains(result)[-1])==expected


def test_nested_read_only_loop_keeps_outer_counter_coordinate():
    s=scalar();k=t.Var('k','int32');j=t.Var('j','int32')
    result=parse(store(s,2),loop(k,4,t.SeqStmt([
        loop(j,3,t.Evaluate(read(s))),store(s,read(s)+1)])),t.Evaluate(read(s)))
    use=[n.domain for n in walk(result) if n.kind=='evaluate' and len(n.domain.axes)==2][0]
    assert [at(read(s),use,k,i) for i in range(4)]==[2,3,4,5]
    assert constant(read(s),domains(result)[-1])==6


def test_alias_escape_prevents_restoring_counter_even_with_direct_update():
    s=scalar();k=t.Var('k','int32');ptr=t.Var('p','handle')
    result=parse(store(s,0),t.Bind(ptr,s.data),store(s,0),loop(k,4,t.SeqStmt([
        t.Evaluate(t.call_extern('int32','opaque',ptr)),store(s,read(s)+1)])),t.Evaluate(read(s)))
    assert constant(read(s),domains(result)[-1]) is None


def test_original_unsafe_index_cannot_be_simplified_into_zero():
    s=scalar();k=t.Var('k','int32')
    unsafe=t.Add(k,t.IntImm('int32',2**31-1))
    index=t.Sub(unsafe,unsafe)
    update=t.BufferStore(s,read(s)+1,[index])
    result=parse(store(s,0),loop(k,4,update),t.Evaluate(read(s)))
    assert constant(read(s),domains(result)[-1]) is None


def test_counter_storage_allocated_inside_loop_is_not_carried():
    s=scalar();k=t.Var('k','int32')
    block=t.SBlock([],[],[],'local',store(s,0),alloc_buffers=[s])
    body=t.SeqStmt([t.SBlockRealize([],t.const(True,'bool'),block),store(s,read(s)+1)])
    result=parse(store(s,0),loop(k,4,body),t.Evaluate(read(s)))
    assert constant(read(s),domains(result)[-1]) is None


def test_failed_exit_preservation_is_a_loop_gap_not_only_unknown_parent(monkeypatch):
    from tilesight_for_tilelang.semantics.dependencies import scalars
    original=scalars.store_exit
    def lose_update(node,domain):
        result,gaps=original(node,domain)
        if any(a.execution=='temporal' for a in domain.axes):
            result.invalidate_scalar(node.statement.buffer,'test_lost_exit')
        return result,gaps
    monkeypatch.setattr(scalars,'store_exit',lose_update)
    s=scalar();k=t.Var('k','int32')
    result=parse(store(s,0),loop(k,4,store(s,read(s)+1)),t.Evaluate(read(s)))
    loops=[n for n in walk(result) if n.kind=='loop']
    assert any('recurrence_preservation_not_interpreted' in g for g in loops[0].gaps)
    assert constant(read(s),domains(result)[-1]) is None


def test_independent_counters_with_same_printed_name_share_no_state():
    a,b=scalar('s'),scalar('s');k=t.Var('k','int32')
    result=parse(store(a,2),store(b,10),loop(k,4,t.SeqStmt([
        store(a,read(a)+2),store(b,read(b)-1)]),start=-3),t.Evaluate(read(a)+read(b)))
    last=domains(result)[-1]
    assert constant(read(a),last)==10 and constant(read(b),last)==6


@pytest.mark.parametrize('initial,step',[(2**62,2),(-2**62,-3)])
def test_int64_values_and_negative_axis_origin(initial,step):
    s=scalar(dtype='int64');k=t.Var('k','int64')
    result=parse(store(s,initial),loop(k,4,store(s,read(s)+t.IntImm('int64',step)),start=-5),t.Evaluate(read(s)))
    assert constant(read(s),domains(result)[-1])==initial+4*step


def test_preparation_does_not_revisit_leaf_callbacks():
    from collections import Counter
    from tilesight_for_tilelang.semantics.structure import extract_structure
    from tilesight_for_tilelang.semantics.dependencies.recursive import interpret
    s=scalar();k=t.Var('k','int32');calls=Counter()
    tree=extract_structure(t.SeqStmt([store(s,0),loop(k,10**6,t.SeqStmt([
        t.Evaluate(read(s)),store(s,read(s)+1)])),t.Evaluate(read(s))]))
    def leaf(n,d):calls[n.source]+=1;return (n.source,)
    result=interpret(tree,leaf)
    assert len(calls)==4 and set(calls.values())=={1}
    assert constant(read(s),domains(result)[-1])==10**6


def test_small_execution_oracle_for_each_symbolic_use():
    for initial,step,start,count in product((-5,0,8),(-2,0,3),(0,4),(2,5)):
        s=scalar();k=t.Var('k','int32')
        result=parse(store(s,initial),loop(k,count,t.SeqStmt([
            t.Evaluate(read(s)),store(s,read(s)+step),t.Evaluate(read(s))]),start=start),t.Evaluate(read(s)))
        uses=[n.domain for n in walk(result) if n.kind=='evaluate' and n.domain.axes]
        expected=initial
        for i in range(start,start+count):
            assert at(read(s),uses[0],k,i)==expected
            expected+=step
            assert at(read(s),uses[1],k,i)==expected
        assert constant(read(s),domains(result)[-1])==expected


def test_real_gemm_role_counters_and_stage_parity_use_original_loop_coordinate():
    from conftest import example_request
    from tilesight_for_tilelang.entry import resolve as resolve_entry
    from tilesight_for_tilelang.capture import capture
    from tilesight_for_tilelang.semantics.structure import extract_structure
    from tilesight_for_tilelang.semantics.dependencies.recursive import interpret
    request=example_request('gemm');source=resolve_entry(request)
    captured=capture(source.prim_func,target_arch=request.target_arch,pass_configs=dict(source.pass_configs))
    result=interpret(extract_structure(captured.planned.body),lambda n,d:(n.source,))
    seen=set();aliases=0
    for n in walk(result):
        if n.domain.empty:continue
        axes=[a for a in n.domain.axes if a.execution=='temporal' and a.extent==128]
        if not axes:continue
        axis=axes[-1];ctx=n.domain.expression_context
        for b in ctx.scalar_buffers.values():
            if b.name not in ('gi_prod','gi_cons'):continue
            expression,reason=resolve(read(b),n.domain)
            if reason or constant(read(b),n.domain)==0:continue # other role's untouched counter
            assert ctx.analyzer.can_prove(expression==axis.variable)
            seen.add(b.name)
        for v in ctx.vmap:
            if v.name not in ('stage','phase'):continue
            expr,reason=resolve(v,n.domain)
            if reason:continue
            expected=axis.variable%3 if v.name=='stage' else (axis.variable//3)%2
            assert ctx.analyzer.can_prove(expr==expected)
            aliases+=1
    assert seen=={'gi_prod','gi_cons'} and aliases>0
    assert not any('recurrence_preservation' in g for n in walk(result) for g in n.gaps)
