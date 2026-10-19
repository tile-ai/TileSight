"""Exact conditional boxes and selected real TIR paths, not branch-state joins."""

from collections import Counter
from dataclasses import replace
from itertools import product
import operator as pyops

import pytest

pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.contracts import ExecutionAxis, Op, SourceRef
from tilesight_for_tilelang.semantics.dependencies.domains import (
    domain_gaps, partition, restrict, resolve)
from tilesight_for_tilelang.semantics.dependencies.recursive import (
    enter_axis, interpret, leaves, root_domain)
from tilesight_for_tilelang.semantics.dependencies.regions import normalize
from tilesight_for_tilelang.semantics.dependencies.sequence import transfer
from tilesight_for_tilelang.semantics.structure import extract_structure
from test_sequence_transfers import access, cells, project_for_test, storage

t = tvm.tirx


def domain_for(*variables, start=-2, extent=6):
    result = root_domain()
    for i, var in enumerate(variables):
        result = enter_axis(result, ExecutionAxis(SourceRef(('axis', str(i))), var,
                            start, extent, 'temporal'))
    return result


def points(domain, variables):
    if domain.empty:
        return ()
    bounds = [domain.expression_context.ranges[v] for v in variables]
    return product(*(range(int(b.min), int(b.min)+int(b.extent)) for b in bounds))


def truth(expr, values):
    """Independent point oracle: do not reuse TVM's range simplifier."""
    if isinstance(expr,t.IntImm):
        return int(expr)
    if isinstance(expr,t.Var):
        return values[expr]
    if isinstance(expr,t.Not):
        return not truth(expr.a,values)
    if isinstance(expr,t.And):
        return bool(truth(expr.a,values)) and bool(truth(expr.b,values))
    if isinstance(expr,t.Or):
        return bool(truth(expr.a,values)) or bool(truth(expr.b,values))
    compare={t.LT:pyops.lt,t.LE:pyops.le,t.GT:pyops.gt,t.GE:pyops.ge,t.EQ:pyops.eq,t.NE:pyops.ne}
    assert type(expr) in compare, type(expr)
    return compare[type(expr)](truth(expr.a,values),truth(expr.b,values))


def check_boxes(domain, variables, predicate):
    result = partition(domain, predicate)
    assert result.complete, result.unresolved
    actual = Counter(x for d in result.domains for x in points(d, variables))
    assert all(count == 1 for count in actual.values())
    expected = {x for x in points(domain, variables) if truth(predicate,dict(zip(variables,x)))}
    assert set(actual) == expected
    assert all(not domain_gaps(d) for d in result.domains)
    return result


@pytest.mark.parametrize('operator', [t.LT,t.LE,t.GT,t.GE,t.EQ,t.NE])
def test_comparisons_reversed_operands_and_negation(operator):
    k = t.Var('k', 'int64')
    domain = domain_for(k)
    for c in range(-4,6):
        for a,b in ((k,t.IntImm('int64',c)), (t.IntImm('int64',c),k)):
            predicate = operator(a,b)
            check_boxes(domain,(k,),predicate)
            check_boxes(domain,(k,),t.Not(predicate))
    assert domain.predicates == () and domain.gaps == ()
    assert (int(domain.expression_context.ranges[k].min), int(domain.expression_context.ranges[k].extent)) == (-2,6)


def test_boolean_boxes_disjoint_in_multiple_dimensions():
    i,j = t.Var('i','int64'),t.Var('j','int64')
    domain = domain_for(i,j)
    atoms = (i<0, i>=1, j==0, j!=1)
    for a,b in product(atoms,repeat=2):
        for predicate in (t.And(a,b),t.Or(a,b),t.Not(t.And(a,b)),t.Not(t.Or(a,b))):
            check_boxes(domain,(i,j),predicate)
    check_boxes(domain,(i,j),t.Or(t.And(i<2,j!=1),t.And(i>=0,j<=2)))


def test_multibox_not_replaced_by_hull_or_serial_choice():
    k=t.Var('k','int64')
    domain=domain_for(k,start=0,extent=10**9)
    result=partition(domain,k!=2)
    assert result.complete and len(result.domains)==2
    assert [(int(d.expression_context.ranges[k].min),int(d.expression_context.ranges[k].extent))
            for d in result.domains]==[(0,2),(3,10**9-3)]
    restricted=restrict(domain,k!=2)
    assert not restricted.empty and domain_gaps(restricted)
    assert restricted.axes == domain.axes
    assert int(restricted.expression_context.ranges[k].extent)==10**9


def test_unknown_composition_preserves_entire_predicate_and_domain():
    k=t.Var('k','int64')
    domain=domain_for(k)
    unknown=(k%2)==0
    for predicate in (t.Or(k<0,unknown),t.And(k>=0,unknown),t.Not(t.Or(k<0,unknown))):
        result=partition(domain,predicate)
        assert not result.complete and not result.domains and len(result.unresolved)==1
        kept=result.unresolved[0]
        assert tvm.ir.structural_equal(kept.predicates[-1],predicate)
        assert list(points(kept,(k,)))==list(points(domain,(k,)))
    assert partition(replace(domain,empty=True),unknown).complete
    assert not partition(domain,t.const(False,'bool')).domains


def test_known_contents_are_single_effective_proof_but_missing_values_stay_unknown():
    flags=t.decl_buffer((1,),'int32',name='flags')
    predicate=t.BufferLoad(flags,[0])>0
    original=root_domain()
    for p in (predicate,t.Or(predicate,t.const(True,'bool')),t.And(predicate,t.const(False,'bool'))):
        result=partition(original,p)
        assert not result.complete and result.unresolved[0].predicates[-1].same_as(p)
    known=root_domain()
    known.expression_context.contents[flags.data]=((1,),[1])
    chosen=restrict(known,predicate)
    assert not chosen.empty and not domain_gaps(chosen)
    found=[]
    t.stmt_functor.post_order_visit(chosen.predicates[-1],
        lambda x:found.append(x) if isinstance(x,t.BufferLoad) else None)
    assert not found
    s=storage()
    assert normalize(access(s,'read'),chosen).bounds is not None
    assert not known.predicates and not original.expression_context.contents


def test_unsafe_arithmetic_and_load_index_not_cancelled_before_check():
    k=t.Var('k','int8')
    domain=domain_for(k,start=120,extent=8)
    ten=t.IntImm('int8',10)
    unsafe=(k+ten)-ten
    assert not partition(domain,unsafe>=t.IntImm('int8',120)).complete
    flags=t.decl_buffer((1,),'int32',name='flags')
    domain.expression_context.contents[flags.data]=((1,),[1])
    index=(k+ten)-k-ten
    result=partition(domain,t.BufferLoad(flags,[t.Cast('int32',index)])>0)
    assert not result.complete
    assert 'load_index_or_predicate_not_interpreted' in result.unresolved[0].gaps
    # No index wrap is involved in an exclusive mathematical interval endpoint.
    u=t.Var('u','uint8')
    d=domain_for(u,start=250,extent=6)
    assert len(check_boxes(d,(u,),u<=t.IntImm('uint8',255)).domains)==1
    full=domain_for(u,start=0,extent=256)
    assert len(check_boxes(full,(u,),t.NE(u,t.IntImm('uint8',128))).domains)==2


def test_private_value_gap_retains_reason_and_does_not_catch_programming_errors(monkeypatch):
    flag=t.decl_buffer((1,),'int32',name='flag',scope='local.var')
    domain=root_domain()
    result=partition(domain,t.BufferLoad(flag,[0])>0)
    assert not result.complete
    assert any('SCALAR_STATE_UNRESOLVED' in reason for reason in result.unresolved[0].gaps)
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    def unexpected(*args,**kwargs):raise RuntimeError('implementation failure')
    monkeypatch.setattr(ExpressionContext,'subst',unexpected)
    with pytest.raises(RuntimeError,match='implementation failure'):
        resolve(t.const(True,'bool'),domain)


def selected_tree(enabled=1):
    flags=t.decl_buffer((1,),'int32',name='flags')
    condition=t.BufferLoad(flags,[0])>0
    statement=t.SeqStmt([t.Evaluate(0),t.IfThenElse(condition,t.Evaluate(1),None),t.Evaluate(2)])
    context=root_domain()
    if enabled is not None:context.expression_context.contents[flags.data]=((1,),[enabled])
    s,y=storage(),storage('Y')
    facts={0:(access(s,'write'),),1:(access(s,'write',2,5),),2:(access(s,'read'),access(y,'write'))}
    def leaf(node,domain):
        i=int(node.statement.value)
        return (Op('elementwise','op_'+str(i),accesses=facts[i],sources=(node.source,)),)
    tree=extract_structure(statement)
    result=interpret(tree,leaf,domain=context)
    return tree,result,context


@pytest.mark.parametrize('enabled',[0,1])
def test_selected_partial_write_scope_exit_and_real_backend(enabled):
    from conftest import needs_tilesight
    if needs_tilesight.args[0]:pytest.skip('needs pinned TileSight environment')
    from tilesight_for_tilelang import backend
    source,root,context=selected_tree(enabled)
    summary=transfer(root)
    assert summary.complete,summary.gaps
    nodes=list(leaves(root))
    assert len(nodes)==2+enabled
    producers={}
    for d in summary.dependencies:
        if d.kind=='RAW' and d.target.source==nodes[-1].source:
            producers.setdefault(d.source.source,set()).update(cells(d.intersection))
    assert producers[nodes[0].source]==({(0,),(1,),(5,),(6,),(7,)} if enabled else {(i,) for i in range(8)})
    assert not context.predicates
    assert isinstance(source.children[1][1].attribute('condition').a,t.BufferLoad)
    ts=backend.load()
    official,_,expected,_,_=project_for_test(nodes,summary,ts)
    analysis=backend.analyze(ts,official,backend.arch(ts))
    assert len(analysis.ops)==len(nodes)
    assert sum(op.executed_flops for op in analysis.ops.values())==16+3*enabled
    assert analysis.launch('main').kernel_body_s>0
    assert all(site.op.timing is None for site in official.op_sites())
    effective=official.launches[0].body.body.dependencies
    assert len(effective)==len(expected)
    from tilesight.modeling.program.lowering import lower_launch
    from tilesight.modeling.lowering import lower_periodic
    from tilesight.modeling.program.generic_oracle import GenericOracle, BindingContext, WaveView
    lowered=lower_launch(official.launches[0],'choice',ts.sight.WorkGroup(),backend.options(ts))
    provenance=dict(analysis.launch('main').provenance)
    oracle=GenericOracle(backend.arch(ts),backend.options(ts),ts.sight.Context())
    wave=WaveView(**(provenance['tail_wave_context'] or provenance['wave_context']))
    binding=BindingContext('main','choice',lowered.trip_counts,(),wave,
                           'fixture',oracle.view.arch_id,'fixture','fixture')
    dag=lower_periodic(lowered.kernel,'sequence_probe',oracle=oracle.bind(lowered.sites,binding,None))
    assert {(d.source,d.target,d.iteration_distance) for d in dag.dependencies}==expected


def test_missing_input_does_not_become_both_arms_or_success():
    _,root,_=selected_tree(None)
    result=transfer(root)
    assert not result.complete and result.gaps


def test_bound_input_in_loop_and_lexical_choice_uses_existing_closure():
    flags=t.decl_buffer((2,),'int32',name='flags')
    k=t.Var('k','int32')
    alias=t.Var('enabled','int32')
    # Loop in a selected branch, and another selected branch inside its body.
    statement=t.SeqStmt([t.Bind(alias,t.BufferLoad(flags,[1])),t.IfThenElse(alias>0,
        t.For(k,0,t.BufferLoad(flags,[0]),t.ForKind.SERIAL,
              t.IfThenElse(alias==1,t.Evaluate(10),t.Evaluate(20))),t.Evaluate(30))])
    domain=root_domain()
    domain.expression_context.contents[flags.data]=((2,),[3,1])
    s=storage()
    calls=[]
    def leaf(node,current):
        calls.append(int(node.statement.value))
        return (Op('elementwise','rmw',accesses=(access(s,'read'),access(s,'write')),
                   sources=(node.source,)),)
    root=interpret(extract_structure(statement),leaf,domain=domain)
    result=transfer(root)
    assert result.complete,result.gaps
    assert calls==[10]
    assert {d.kind for d in result.dependencies}=={'RAW','WAW'}
    assert all(d.axis_relations[0].coordinate_delta==1 for d in result.dependencies)
    assert all(d.axis_relations[0].target_interval==(1,3) for d in result.dependencies)
    assert not domain.expression_context.vmap and not domain.expression_context.ranges
