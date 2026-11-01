"""Task-level ownership and single-axis protocol view invariants."""
from dataclasses import replace
from types import SimpleNamespace as NS
from collections import Counter
import pytest
from conftest import needs_tilelang

pytestmark=needs_tilelang


def fixture(*,serial=False):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import extract_structure
    from tilesight_for_tilelang.semantics.structure_pass import normalize_structure,walk_structure
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.contracts import (
        PreparedNode,PreparedOperation,PreparedRole,RoleLoop,WSPreparedScope)
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.contracts import (
        TaskAxis,RoleTask,PersistentCandidate,TaskDomain,TaskInstance)
    from tilesight_for_tilelang.semantics.scheduling_plan.contracts import IterationBinding
    t=tvm.tirx;w=t.Var('w','int32');j=t.Var('j','int32');k=t.Var('k','int32');h=t.Var('h','int32')
    body=t.For(h,0,2,t.ForKind.SERIAL,t.IfThenElse(h==0,t.Evaluate(14),t.Evaluate(18))) if serial else t.Evaluate(14)
    inner=t.For(k,0,w+j+1,t.ForKind.SERIAL,body)
    sub=t.For(j,0,3,t.ForKind.SERIAL,t.SeqStmt([t.Evaluate(13),inner,t.Evaluate(15)]))
    outer=t.For(w,0,2,t.ForKind.SERIAL,t.SeqStmt([t.Evaluate(12),sub,t.Evaluate(16)]))
    tree=extract_structure(t.SeqStmt([t.Evaluate(11),outer,t.Evaluate(17)]))
    structure=normalize_structure(tree)
    def scoped(n):
        return replace(n,context=replace(n.context,ws_scope=tree.source),
            children=tuple((label,scoped(c)) for label,c in n.children))
    root=scoped(structure.normalized_root);nodes=tuple(walk_structure(root))
    loops={n.loop.variable:n for n in nodes if n.loop is not None}
    axes=tuple(TaskAxis(loops[v].occurrence,loops[v].source.node_id,None,v,
                       loops[v].loop.minimum.value,loops[v].loop.extent.value) for v in (w,j))
    inner=loops[k];ops=[];loop_list=[]
    def prepared(n,local=()):
        identity='node:'+n.source.node_id;own=()
        if n.loop is not None and n.loop.variable.same_as(h):
            children=tuple((str(i),prepared(c,local+(IterationBinding(n.source.node_id,n.occurrence,h,0,2,i,2,i),)))
                for i in range(2) for _,c in n.children)
            return PreparedNode(identity,'serial_instances',n.occurrence,children,role_ref='r',original=n,bindings=local)
        if n.syntax.kind=='evaluate':
            value=int(n.syntax.attribute('value'));source_id='op:'+str(value)
            opid=source_id+''.join(':h'+str(b.actual_value) for b in local)
            site=NS(name='test',expression=t.IntImm('int32',value),occurrence=n.occurrence,
                source=n.source,expression_path=('evaluate',),accesses=())
            ops.append(PreparedOperation(opid,source_id,identity,'r','active',local,(1,1),None,None,site,n))
            own=(opid,)
        loop_ref='inner' if n is inner else None
        if loop_ref:
            ordinal=t.Var('ordinal','int32')
            loop_list.append(RoleLoop('inner','r',n.occurrence,n.loop,ordinal,ordinal,
                                     effective_minimum=n.loop.minimum.value,effective_extent=n.loop.extent.value))
        fact=n.domain_fact
        condition=fact.condition.value if fact else None
        if condition is not None:
            condition=tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(condition,
                {b.variable:t.IntImm(b.variable.dtype,b.actual_value) for b in local}))
        return PreparedNode(identity,'role_loop' if loop_ref else 'guarded_group' if fact else n.kind,n.occurrence,
            tuple((label,prepared(c,local)) for label,c in n.children),own,'r',loop_ref,
            condition,'coordinate' if fact else '',original=n,bindings=local)
    p=prepared(root)
    role=RoleTask('r','source-r',axes,'inner',inner.occurrence,(),())
    domain=TaskDomain('r',tuple(a.occurrence for a in axes),
        tuple(TaskInstance((a,b),'active',0,a+b+1) for a in range(2) for b in range(3)),
        'complete',6,15,(5,2),True,4096)
    candidate=PersistentCandidate('candidate','group',(role,),(0,),domains=(domain,))
    scope=WSPreparedScope('scope','source','boundary',p,
        (PreparedRole('r',None,(p.node_id,),('inner',),tuple(o.instance_id for o in ops),'active'),),
        tuple(loop_list),tuple(ops),(),(),persistent_candidates=(candidate,))
    return scope,nodes,structure.queries.index


def test_nested_task_axes_preserve_each_prefix_and_drain_multiplicity():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.normalization import normalize_tasks
    scope,nodes,index=fixture();view=normalize_tasks(scope,nodes,index)
    assert view.status=='prepared' and not view.diagnostics
    counts=Counter(old for _,old,_,_ in view.operation_instances)
    assert counts=={'op:11':1,'op:12':2,'op:13':6,'op:14':6,'op:15':6,'op:16':2,'op:17':1}
    assert [row[-1] for row in view.loop_instances]==[1,2,3,2,3,4]
    assert len({o.instance_id for o in view.scope.operations})==24
    body=[o for o in view.scope.operations if o.source_operation_id=='op:14']
    assert all(len(o.bindings)==2 and o.cost_weight==(1,1) for o in body)
    assert all(str(a.variable)!='k' for o in body for a in o.bindings)
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.rounds import register
    rounds,endpoints,findings=register(view.scope)
    assert len(rounds)==6 and not findings
    assert all(len(e.loop_refs)<=1 for e in endpoints)
    assert len(scope.operations)==7 and len(scope.loops)==1


def test_incomplete_task_domain_retains_a_local_preparation_gap():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.normalization import normalize_tasks
    scope,nodes,index=fixture();candidate=scope.persistent_candidates[0]
    candidate=replace(candidate,domains=(replace(candidate.domains[0],status='partial'),))
    view=normalize_tasks(replace(scope,persistent_candidates=(candidate,)),nodes,index)
    assert view.status=='partial' and view.scope is None and view.diagnostics


def test_previously_expanded_serial_coordinates_survive_condition_requery():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.normalization import normalize_tasks
    scope,nodes,index=fixture(serial=True);view=normalize_tasks(scope,nodes,index)
    assert view.status=='prepared' and not view.diagnostics
    for op in view.scope.operations:
        if op.source_operation_id not in ('op:14','op:18'):continue
        h=next(b.actual_value for b in op.bindings if str(b.variable)=='h')
        assert (op.activation=='active')==((op.source_operation_id=='op:14')==(h==0))
        assert all(expr is not None for expr,_,_,_ in op.predicates)


def test_unrelated_role_loop_retains_its_count():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.normalization import normalize_tasks
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.contracts import PreparedNode
    scope,nodes,index=fixture()
    old=scope.loops[0];extra=replace(old,loop_ref='extra',occurrence=(999,),effective_minimum=2,effective_extent=3)
    node=PreparedNode('extra','role_loop',(999,),loop_ref='extra',original=nodes[0])
    scope=replace(scope,loops=scope.loops+(extra,),root=replace(scope.root,children=scope.root.children+(('extra',node),)))
    view=normalize_tasks(scope,nodes,index)
    loop=next(l for l in view.scope.loops if l.loop_ref.startswith('extra:'))
    assert int(loop.effective_minimum)==2 and int(loop.effective_extent)==3 and loop.activation=='active'
