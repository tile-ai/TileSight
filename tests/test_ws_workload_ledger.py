"""Ownership and arithmetic checks, independent of backend scheduling."""
from dataclasses import replace
from types import SimpleNamespace as NS
import pytest
from conftest import needs_tilelang
from test_ws_protocol_solver import Fixture
from tilesight_for_tilelang.semantics.contracts import LocalWorkQuantity, LocalWorkFormula
from tilesight_for_tilelang.semantics.workload.binding import SourceWork, BoundWorkload
from tilesight_for_tilelang.semantics.workload.projection import evaluate
from tilesight_for_tilelang.semantics.workload.ws_ledger import build_ledger

pytestmark=needs_tilelang


def test_constant_value_identity_survives_workload_p1_and_backend_without_cost():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    from tilesight_for_tilelang.semantics.value_binding import operation_identity
    from tilesight_for_tilelang.semantics.workload import extract_operation_work
    from tilesight_for_tilelang.semantics.workload.binding import bind_source_work
    from tilesight_for_tilelang.semantics.scheduling_plan import normalize_execution_structure
    from tilesight_for_tilelang.semantics.workload.ws_ledger import project_ws_work
    from tilesight_for_tilelang.semantics.program_binding.operations import emit_operations
    from tilesight_for_tilelang.semantics.program_binding.regions import build_binding_index
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.normalize import normalize_program
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import ProgramTable, Region, Operation, Pipeline, Launch
    from tilesight_for_tilelang.backend import load
    t=tvm.tirx
    tx,k=t.Var('tx','int32'),t.Var('k','int32')
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    a=t.decl_buffer((4,),'float32',scope='local')
    infinity=t.Call('float32',tvm.ir.Op.get('tl.infinity'),[])
    value=t.if_then_else(a[0]>0,a[0],infinity)
    body=t.For(k,0,4,t.ForKind.SERIAL,t.BufferStore(a,value,[0]))
    source=t.AttrStmt(iv,'thread_extent',256,t.AttrStmt(tx,WS_SCOPE_ATTRIBUTE,1,
        t.IfThenElse(tx<128,body,t.Evaluate(tx+1))))
    selected=select_branches(analyze_structure(source))
    work=bind_source_work(selected,extract_operation_work(selected))
    site=next(s for s in selected.operation_sites if s.name=='tl.infinity')
    fact=next(w for w in work.operations if w.source_id==operation_identity(site))
    assert fact.fact.family=='value_reference' and not fact.formulas and not fact.issues
    assert fact.fact.guards==site.guards and site.guards
    p1=normalize_execution_structure(selected)
    op=next(o for s in p1.ws_scopes for o in s.operations if o.source_operation_id==fact.source_id)
    row=next(r for l in project_ws_work(work,p1) for r in l.rows if r.source_id==fact.source_id)
    assert row.instance_id==op.instance_id and not row.total_quantities and not row.issues
    table=ProgramTable('test',Region('root','pipeline',pipeline='p'),
        (Pipeline('p',('constant',),()),),
        (Operation('constant',fact.source_id,'actor','value_reference','tl.infinity','float32',()),),
        Launch('main',(('blockIdx.x',1),),256))
    table=normalize_program(table).table
    sight=load().sight
    result=emit_operations(table,sight,build_binding_index(table))
    assert len(result.operations)==1
    endpoint=result.operations['constant']
    assert not endpoint.reads and not endpoint.writes
    from tilesight.modeling.ir import Timing
    assert endpoint.timing==Timing(0.)


def work_for(scope, formulas=None, scalar=False):
    formulas=formulas or {}
    rows=[]
    for op in scope.operations:
        formula=formulas.get(op.source_operation_id, 4)
        q=LocalWorkQuantity('operation_count','operations',formula,'symbolic',
                            'scalar_invocation' if scalar else 'collective_invocation')
        fact=NS(quantities=(q,),attributes=(),family='scalar',name='test')
        rows.append(SourceWork(op.source_operation_id,fact,'physical_threads' if scalar else 'logical_elements',
                               128,(formula,)))
    return BoundWorkload(tuple({r.source_id:r for r in rows}.values()))


def test_ordinary_ws_header_is_once_body_uses_rounds_and_physical_threads():
    f=Fixture(); k=f.t.Var('k','int32')
    pre=f.op('prefix','test.scalar','a',(0,128))
    body=f.op('body','test.scalar','a',(0,128))
    loop=f.loop('loop','a',k,0,5,[body])
    header=f.op('header','test.scalar','a',(0,128))
    loop=replace(loop,operations=header.operations)
    scope=f.scope([pre,loop])
    ledger=build_ledger(scope,work_for(scope,scalar=True))
    assert ledger.status=='complete'
    rows={r.source_id:r for r in ledger.rows}
    assert rows['header'].invocation_count==rows['prefix'].invocation_count==1
    assert rows['body'].invocation_count==5
    assert rows['body'].total_quantities[0].value==5*128*4
    collective=build_ledger(scope,work_for(scope))
    assert next(r for r in collective.rows if r.source_id=='body').total_quantities[0].value==20


def test_variable_work_is_integrated_per_operation_and_serial_weight_once():
    f=Fixture(); k=f.t.Var('k','int32')
    op=f.op('body','test.scalar','a',(0,128))
    f.operations[0]=replace(f.operations[0],cost_weight=(3,2))
    scope=f.scope([f.loop('loop','a',k,0,4,[op])])
    ledger=build_ledger(scope,work_for(scope,{'body':k+1}))
    row,=ledger.rows
    assert row.total_quantities[0].value==15 and row.represented_count==(6,1)
    assert row.average_invocation_quantities[0].value==3.75 and row.variable_quantities


def test_known_lazy_selection_is_zero_unknown_values_keep_declared_basis():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.contracts import PreparedGuard
    f=Fixture(); k=f.t.Var('k','int32'); data=f.t.Var('data','int32')
    a=f.op('first','test.scalar','a',(0,128)); b=f.op('other','test.scalar','a',(0,128))
    f.operations[0]=replace(f.operations[0],operand_guards=(PreparedGuard('lazy_branch','value',(),True,
        f.t.EQ(k,0),f.t.EQ(k,0),'prepared'),))
    f.operations[1]=replace(f.operations[1],operand_guards=(PreparedGuard('lazy_branch','value',(),True,
        data>0,data>0,'prepared'),))
    scope=f.scope([f.loop('loop','a',k,0,5,[a,b])])
    rows={r.source_id:r for r in build_ledger(scope,work_for(scope)).rows}
    assert rows['first'].invocation_count==1 and rows['first'].total_quantities[0].value==4
    assert rows['other'].invocation_count==5 and rows['other'].basis=='possible_declared_value_work'
    assert rows['other'].assumptions


def test_structural_unknown_and_numeric_unknown_are_distinct_and_not_zero():
    f=Fixture(); x=f.t.Var('data','int32')
    a=f.op('condition','test.scalar','a',(0,128)); b=f.op('quantity','test.scalar','a',(0,128))
    f.operations[0]=replace(f.operations[0],predicates=((x>0,True,(),'data'),))
    scope=f.scope([a,b])
    ledger=build_ledger(scope,work_for(scope,{'quantity':x}))
    rows={r.source_id:r for r in ledger.rows}
    assert ledger.status=='partial'
    assert rows['condition'].invocation_count is None and rows['condition'].total_quantities[0].value is None
    assert rows['quantity'].invocation_count==1 and rows['quantity'].total_quantities[0].value is None


def test_formula_conditional_short_circuits_unknown_unchosen_branch():
    f=Fixture(); k=f.t.Var('k','int32'); x=f.t.Var('unknown','int32')
    formula=LocalWorkFormula('if_then_else',(f.t.EQ(k,0),0,x))
    assert evaluate(formula,{k:0})==0
    assert evaluate(formula,{k:1}) is None


def test_common_operation_and_source_value_reuse_are_not_duplicated():
    f=Fixture()
    common=f.op('common','test.scalar',None,(0,256))
    a=f.op('a','test.scalar','a',(0,128)); b=f.op('b','test.scalar','b',(128,256))
    scope=f.scope([common,a,b]); work=work_for(scope,{'b':0})
    work=replace(work,operations=tuple(replace(w,fact=NS(**(vars(w.fact)|{
        'attributes':(('reuse_source','a'),)}))) if w.source_id=='b' else w for w in work.operations))
    ledger=build_ledger(scope,work)
    assert ledger.status=='complete' and len(ledger.rows)==3
    common_row=next(r for r in ledger.rows if r.source_id=='common')
    assert common_row.invocation_count==1 and common_row.total_quantities[0].value==4
    reused=next(s for s in ledger.sources if s.source_id=='b')
    assert reused.total_quantities[0].value==0 and dict(reused.attributes)['reuse_source']=='a'


@pytest.mark.parametrize('kind',['access_predicate','unknown_call_evaluation'])
def test_unknown_nonlazy_guard_is_not_a_value_work_assumption(kind):
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.contracts import PreparedGuard
    f=Fixture(); node=f.op('guarded','test.scalar','a',(0,128))
    f.operations[0]=replace(f.operations[0],operand_guards=(PreparedGuard(kind,'value',(),None,None,None,'unresolved'),))
    scope=f.scope([node]); ledger=build_ledger(scope,work_for(scope))
    row,=ledger.rows
    assert ledger.status=='partial' and row.invocation_count is None
    assert not row.assumptions and row.total_quantities[0].value is None


def persistent_fixture():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.contracts import TaskAxis, ExactTaskView
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.contracts import PreparedNode
    from tilesight_for_tilelang.semantics.scheduling_plan.contracts import IterationBinding
    f=Fixture(); w=f.t.Var('w','int32'); s=f.t.Var('sub','int32'); k=f.t.Var('k','int32')
    prefix=f.op('prefix','test.scalar','a',(0,128));body=f.op('body','test.scalar','a',(0,128))
    outer=TaskAxis((0,),'w',None,w,0,2);inner=TaskAxis((0,1),'sub',None,s,0,2)
    f.operations[0]=replace(f.operations[0],site=NS(**vars(f.operations[0].site),occurrence=(0,0)))
    f.operations[1]=replace(f.operations[1],site=NS(**vars(f.operations[1].site),occurrence=(0,1,0)))
    original=f.scope([PreparedNode('outer','sequence',(0,),children=(('inner',PreparedNode('inner','sequence',(0,1))),))])
    role=NS(role_ref='a',task_axes=(outer,inner),setup_refs=(),finalization_refs=(),
            regions=(NS(phase='prefix',operation_refs=('prefix',)),NS(phase='body',operation_refs=('body',))))
    original=replace(original,persistent_candidates=(NS(roles=(role,)),))
    operations=[];nodes=[];loops=[];mapping=[];axes=[('out','outer',(),0,2)]
    for wi in range(2):
        wb=IterationBinding('w',(0,),w,0,2,wi,2,wi)
        axes.append(('in'+str(wi),'inner',(('w',wi),),0,2))
        p=replace(f.operations[0],instance_id='prefix'+str(wi),bindings=(wb,))
        operations.append(p);nodes.append(replace(prefix,node_id=p.instance_id,operations=(p.instance_id,)))
        mapping.append((p.instance_id,'prefix','prefix',(('w',wi),)))
        for si in range(2):
            sb=IterationBinding('sub',(0,1),s,0,2,si,2,si)
            identity=f'body{wi}{si}'
            op=replace(f.operations[1],instance_id=identity,bindings=(wb,sb),
                       predicates=((si==0,True,(),'task'),))
            operations.append(op);mapping.append((identity,'body','body',(('w',wi),('sub',si))))
            node=replace(body,node_id=identity,operations=(identity,))
            lp=f.loop('loop'+identity,'a',k,0,wi+1,[node]);loops.append(f.loops[-1]);nodes.append(lp)
    normalized=replace(f.scope(nodes),operations=tuple(operations),loops=tuple(loops))
    view=ExactTaskView('prepared',normalized,tuple(mapping),task_axes=tuple(axes))
    return replace(original,persistent_normalization=view)


def test_outer_prefix_denominator_and_inactive_leaf_tasks_are_preserved():
    scope=persistent_fixture()
    ledger=build_ledger(scope,work_for(scope))
    assert ledger.status=='complete'
    aggregates={s.source_id:s for s in ledger.sources}
    assert len(aggregates['prefix'].owned_tasks)==2
    assert aggregates['prefix'].total_quantities[0].value==8
    assert aggregates['prefix'].mean_task_quantities[0].value==4
    assert len(aggregates['body'].owned_tasks)==4
    assert aggregates['body'].total_quantities[0].value==12
    assert aggregates['body'].mean_task_quantities[0].value==3
    assert aggregates['body'].task_nonuniform
    assert len(ledger.rows)==6  # Source instances, never multiplied by actors/events.


def test_empty_task_domain_retains_zero_source_inventory():
    scope=persistent_fixture(); view=scope.persistent_normalization
    empty=replace(view.scope,operations=(),loops=(),root=replace(view.scope.root,children=()))
    scope=replace(scope,persistent_normalization=replace(view,scope=empty,operation_instances=(),
        task_axes=(('out','outer',(),0,0),)))
    ledger=build_ledger(scope,work_for(scope))
    assert ledger.status=='complete' and not ledger.rows and len(ledger.sources)==2
    assert all(s.invocation_count==0 and not s.owned_tasks for s in ledger.sources)
    assert all(s.total_quantities[0].value==0 and s.mean_task_quantities[0].value is None for s in ledger.sources)
    # Two P1 serial representatives may share one original source workload.
    repeated=replace(scope.operations[0],instance_id='another-prefix')
    role=scope.persistent_candidates[0].roles[0]
    role=NS(**(vars(role)|{'regions':role.regions+(NS(phase='prefix',operation_refs=('another-prefix',)),)}))
    scope=replace(scope,operations=scope.operations+(repeated,),persistent_candidates=(NS(roles=(role,)),))
    duplicate=build_ledger(scope,work_for(scope))
    assert duplicate.status=='complete' and len(duplicate.sources)==2
