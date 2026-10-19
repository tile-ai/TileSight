"""Dependent selector coordinates preserve original source work and effects."""

from dataclasses import replace

import pytest
pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.context import ExpressionContext
from tilesight_for_tilelang.semantics.contracts import ExecutionAxis, SourceRef
from tilesight_for_tilelang.semantics.structure import extract_structure
from tilesight_for_tilelang.semantics.dependencies.recursive import interpret, root_domain, enter_axis, leaves
from tilesight_for_tilelang.semantics.dependencies.domains import constant, resolve
from test_recursive_scalar_state import scalar, store, read, parse, domains, loop, walk
from test_recursive_recurrences import at

t = tvm.tirx


def gate(s, value, body, reverse=False):
    value = t.IntImm(s.dtype, value) if type(value) is int else value
    return t.IfThenElse(t.EQ(value, s) if reverse else t.EQ(s, value), body, None)


def selected(root):
    return [n for n in walk(root) if n.kind == 'selector']


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('start,count,slot', [(0,3,1), (4,3,5), (-3,3,-2), (0,1,0)])
def test_single_gate_has_no_loop_axis_work_or_lexical_escape(reverse,start,count,slot):
    s=t.Var('s','int32');x=scalar('x')
    root=parse(store(x,0),loop(s,count,gate(s,slot,store(x,s),reverse),start=start),t.Evaluate(read(x)))
    selector,=selected(root)
    assert selector.syntax.kind=='loop' and selector.selection.source==selector.source
    assert selector.selection.start==start and selector.selection.extent==count
    item=[n for n in leaves(root) if n.syntax.kind=='store' and n.source!=next(leaves(root)).source][0]
    assert not item.domain.axes and item.measure.logical_elements==1
    assert not any(o.scope==selector.source for o in item.order)
    assert constant(s,item.domain)==slot
    assert item.domain.expression_context.definitions[s] is None
    assert constant(read(x),domains(root)[-1])==slot
    assert s not in domains(root)[-1].expression_context.vmap
    assert s not in domains(root)[-1].expression_context.definitions


def test_symbolic_repeated_gates_keep_slot_parity_and_source_order():
    k,s=t.Var('k','int32'),t.Var('s','int32')
    body=t.SeqStmt([gate(s,k%3,t.Evaluate(s)),gate(s,k%3,t.Evaluate((k//3)%2),True)])
    root=parse(loop(k,128,loop(s,3,body)))
    selector,=selected(root)
    items=list(leaves(root));assert len(items)==2
    assert selector.selection.value is not None
    for item in items:
        assert len(item.domain.axes)==1 and item.domain.axes[0].variable.same_as(k)
        assert item.measure.logical_elements==1
    assert [at(s,items[0].domain,k,i) for i in range(12)]==[i%3 for i in range(12)]
    assert [at(items[1].syntax.attribute('value'),items[1].domain,k,i) for i in range(12)]==[(i//3)%2 for i in range(12)]
    assert [n.source for n in items]==[n.source for n in walk(selector) if n.products]


def test_original_loop_oracle_compares_order_slot_and_scalar_exit():
    k,s=t.Var('k','int32'),t.Var('s','int32');x=scalar('x')
    statement=t.SeqStmt([store(x,7),loop(s,3,t.SeqStmt([
        gate(s,k%3,store(x,read(x)+s+1)),
        gate(s,k%3,t.Evaluate(read(x)*10+s)),
        gate(s,k%3,store(x,read(x)+2))])),t.Evaluate(read(x))])
    tree=extract_structure(statement)
    domain=enter_axis(root_domain(),ExecutionAxis(SourceRef(('outer',)),k,0,12,'temporal'))
    root=interpret(tree,lambda n,d:(n.source,),domain=domain)
    assert len(selected(root))==1
    # Independent tiny concrete evaluator over original Stmt nodes; it does not
    # use selector recognition, the expression context, or recursive products.
    def expression(e,values,state):
        if isinstance(e,t.IntImm):return int(e)
        if isinstance(e,t.Var):return values[e]
        if isinstance(e,t.BufferLoad):return state[e.buffer.data]
        a,b=expression(e.a,values,state),expression(e.b,values,state)
        if isinstance(e,t.Add):return a+b
        if isinstance(e,t.Mul):return a*b
        if isinstance(e,t.FloorMod):return a%b
        if isinstance(e,t.EQ):return a==b
        raise AssertionError(type(e))
    def execute(n,values,state,trace):
        if n.kind=='loop':
            for value in range(int(n.attribute('min')),int(n.attribute('min'))+int(n.attribute('extent'))):
                execute(n.child('body'),{**values,n.attribute('loop_var'):value},state,trace)
        elif n.kind=='branch':
            if expression(n.attribute('condition'),values,state):execute(n.child('then'),values,state,trace)
        elif n.kind in ('store','evaluate'):
            value=expression(n.attribute('value'),values,state)
            trace.append((n.source,values.get(s),value))
            if n.kind=='store':state[n.statement.buffer.data]=value
        else:
            for _,child in n.children:execute(child,values,state,trace)
    for iteration in range(12):
        expected=[];state={};execute(tree,{k:iteration},state,expected)
        actual=[(n.source,at(s,n.domain,k,iteration) if s in n.domain.expression_context.vmap else None,
                 at(n.syntax.attribute('value'),n.domain,k,iteration)) for n in leaves(root)]
        assert actual==expected
        assert actual[-1][2]==state[x.data]


@pytest.mark.parametrize('mode',['else','different','unconditional','bind','outside','mutable',
    'data','opaque','unsafe','parallel','reuse_loop','reuse_bind','call','aliased_data','cross_gate_mutation'])
def test_unmatched_selector_retains_original_loop(mode):
    s=t.Var('s','int32');x=scalar('x');v=t.Var('v','int32')
    data=t.decl_buffer((1,),'int32',name='data')
    condition=t.EQ(s,t.IntImm('int32',1));body=t.Evaluate(s)
    pre=[store(x,1)];ctx=ExpressionContext({})
    if mode=='mutable':condition=t.EQ(s,read(x));body=store(x,read(x)+1)
    if mode in ('data','aliased_data'):
        expression=t.BufferLoad(data,[0])
        if mode=='aliased_data':ctx.vmap[v]=expression;expression=v
        condition=t.EQ(s,expression)
        ctx.contents[data.data]=((1,),('fill',1))
    if mode=='opaque':body=t.AttrStmt(t.IntImm('int32',0),'unknown',1,body)
    if mode=='unsafe':condition=t.EQ(s,t.Sub(t.Add(s,t.IntImm('int32',2**31-1)),s))
    if mode=='reuse_loop':body=loop(s,2,t.Evaluate(s))
    if mode=='reuse_bind':body=t.SeqStmt([t.Bind(s,t.IntImm('int32',2)),t.Evaluate(s)])
    if mode=='call':condition=t.EQ(s,t.call_extern('int32','opaque'))
    if mode=='outside':condition=t.EQ(s,t.IntImm('int32',3))
    branch=t.IfThenElse(condition,body,t.Evaluate(2) if mode=='else' else None)
    if mode=='different':branch=t.SeqStmt([branch,gate(s,2,t.Evaluate(s))])
    if mode=='unconditional':branch=t.SeqStmt([branch,t.Evaluate(9)])
    if mode=='bind':branch=t.SeqStmt([t.Bind(v,t.IntImm('int32',1)),branch])
    if mode=='cross_gate_mutation':branch=t.SeqStmt([gate(s,1,store(x,2)),gate(s,read(x),t.Evaluate(s))])
    root=parse(*pre,loop(s,3,branch,kind=t.ForKind.PARALLEL if mode=='parallel' else None),context=ctx)
    candidate=root.children[-1][1]
    assert candidate.kind=='loop' and candidate.selection is None
    assert candidate.syntax.kind=='loop'


def test_lexical_snapshot_is_stable_when_original_scalar_changes():
    s=t.Var('s','int32');slot=t.Var('slot','int32');x=scalar('x')
    root=parse(store(x,1),t.Bind(slot,read(x)),loop(s,3,t.SeqStmt([
        gate(s,slot,store(x,2)),gate(s,slot,t.Evaluate(s))])),t.Evaluate(read(x)))
    assert len(selected(root))==1
    assert constant(read(x),domains(root)[-1])==2


@pytest.mark.parametrize('kind',['thread','parallel_element','serial_element','coherent_parameter','temporal'])
def test_selector_must_be_uniform_over_physical_and_element_axes(kind):
    v,s=t.Var('v','int32'),t.Var('s','int32')
    domain=enter_axis(root_domain(),ExecutionAxis(SourceRef(('outer',)),v,0,8,kind))
    root=interpret(extract_structure(loop(s,3,gate(s,v%3,t.Evaluate(s)))),
                   lambda n,d:(n.source,),domain=domain)
    assert bool(selected(root))==(kind in ('coherent_parameter','temporal'))


def test_singleton_participant_and_same_name_distinct_var():
    v,s,other=t.Var('s','int32'),t.Var('s','int32'),t.Var('s','int32')
    domain=enter_axis(root_domain(),ExecutionAxis(SourceRef(('outer',)),v,1,1,'thread'))
    root=interpret(extract_structure(loop(s,3,gate(s,v,loop(other,2,t.Evaluate(s))))),
                   lambda n,d:(n.source,),domain=domain)
    assert len(selected(root))==1


@pytest.mark.parametrize('name,expected',[('gemm',2),('gqa',0),('gelu',0),('sum',0)])
def test_frozen_examples_select_only_gemm_slot_loops(name,expected):
    from conftest import example_request
    from tilesight_for_tilelang.entry import resolve as resolve_entry
    from tilesight_for_tilelang.capture import capture
    request=example_request(name);source=resolve_entry(request)
    captured=capture(source.prim_func,target_arch=request.target_arch,pass_configs=dict(source.pass_configs))
    variables=list(captured.planned.params)
    for buffer in captured.planned.buffer_map.values():
        for dim in buffer.shape:
            t.stmt_functor.post_order_visit(dim,lambda n:variables.append(n) if isinstance(n,t.Var) else None)
    ctx=ExpressionContext({v:request.bindings[str(v.name)] for v in variables if str(v.name) in request.bindings})
    root=interpret(extract_structure(captured.planned.body),lambda n,d:(n.source,),domain=root_domain(ctx))
    selectors=selected(root);assert len(selectors)==expected
    if name=='gemm':
        temporal=[n for n in walk(root) if n.kind=='loop'
                  and n.syntax.attribute('kind')==t.ForKind.SERIAL
                  and int(n.syntax.attribute('extent'))==128]
        assert len(temporal)==2
        for selector in selectors:
            assert selector.selection.extent==3
            outer=[a for a in selector.domain.axes if a.execution=='temporal' and a.extent==128]
            assert len(outer)==1
            assert selector.domain.expression_context.analyzer.can_prove(selector.selection.value==outer[0].variable%3)
            assert all(not any(a.source==selector.source for a in n.domain.axes) for n in leaves(selector))
            assert not any(n.domain.gaps for n in leaves(selector))


def test_selector_transfer_and_real_program_work_are_not_multiplied(monkeypatch):
    from conftest import needs_tilesight
    if needs_tilesight.args[0]:pytest.skip('needs pinned TileSight environment')
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.semantics import program
    from tilesight_for_tilelang.semantics.dependencies.choices import selected_summary
    from test_choice_transfers import build
    from test_sequence_transfers import storage,access,project_for_test
    def retired(*a,**k):raise AssertionError('old resolver must not run')
    for name in ('prepare_program','_ssa','_mark_carried','_structure_tagged'):
        if hasattr(program,name):monkeypatch.setattr(program,name,retired)
    s=t.Var('s','int32');buf=storage()
    facts={0:(access(buf,'write'),),1:(access(buf,'read'),access(storage('Y'),'write'))}
    _,root,calls=build(loop(s,3,t.SeqStmt([gate(s,1,t.Evaluate(0)),gate(s,1,t.Evaluate(1))])),facts)
    assert len(selected(root))==1 and len(calls)==2
    summary=selected_summary(root)
    assert summary.complete,summary.gaps
    assert len(summary.dependencies)==1 and summary.dependencies[0].kind=='RAW'
    ts=backend.load()
    official,originals,edges,_,baselines=project_for_test(tuple(leaves(root)),summary,ts)
    arch=backend.arch(ts);result=backend.analyze(ts,official,arch)
    assert sum(op.executed_flops for op in result.ops.values())==16
    assert result.launch('main').kernel_body_s>0
    assert len(edges)==1
    for actual,original,baseline in zip(official.op_sites(),originals,baselines):
        assert actual.op.spec==original.spec and actual.op.timing is None
        reference,=backend.analyze(ts,baseline,arch).ops.values()
        observed=next(op for op in result.ops.values() if op.op_id==actual.op.op_id)
        assert observed.executed_flops==reference.executed_flops
        assert observed.traffic_total==reference.traffic_total
