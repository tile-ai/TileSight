"""Conditional scope transfers checked against original-source executions."""

from dataclasses import replace
import pytest

pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.contracts import ExecutionAxis,Op,SourceRef
from tilesight_for_tilelang.semantics.structure import extract_structure
from tilesight_for_tilelang.semantics.dependencies.recursive import enter_axis,interpret,leaves,root_domain
from tilesight_for_tilelang.semantics.dependencies.domains import intersect,with_range
from tilesight_for_tilelang.semantics.dependencies.choices import summarize_cases
from tilesight_for_tilelang.semantics.dependencies.participation import refine_node
from tilesight_for_tilelang.semantics.dependencies.sequence import transfer
from tilesight_for_tilelang.semantics.dependencies.loops import close_loop
from tilesight_for_tilelang.semantics.dependencies.projection import periodic_distance
from test_sequence_transfers import access,cells,project_for_test,storage
from test_loop_summaries import boundary,edges
from test_conditional_domains import truth

t=tvm.tirx


def build(statement,facts,domain=None):
    source=extract_structure(statement)
    calls=[]
    def leaf(node,current):
        calls.append(node.source)
        return (Op('elementwise','tile',accesses=facts[int(node.statement.value)],sources=(node.source,)),)
    root=interpret(source,leaf,domain=domain)
    return source,root,calls


def source_events(node,facts,values=None,coordinates=None):
    values={} if values is None else values
    coordinates={} if coordinates is None else coordinates
    if node.kind=='loop':
        var=node.attribute('loop_var')
        start=int(node.attribute('min'))
        count=int(node.attribute('extent'))
        for k in range(start,start+count):
            yield from source_events(node.child('body'),facts,{**values,var:k},{**coordinates,node.source:k})
    elif node.kind=='branch':
        role='then' if truth(node.attribute('condition'),values) else 'else'
        child=next((c for r,c in node.children if r==role),None)
        if child is not None:yield from source_events(child,facts,values,coordinates)
    elif node.kind=='evaluate':
        key=(node.source,tuple(sorted((s.path,k) for s,k in coordinates.items())))
        operands=[]
        substitutions={var:t.IntImm(var.dtype,value) for var,value in values.items()}
        for fact in facts[int(node.statement.value)]:
            if fact.normalized_expressions:
                starts=tuple(str(int(tvm.arith.Analyzer().simplify(
                    t.stmt_functor.substitute(expr,substitutions))))
                    for expr in fact.normalized_expressions)
                fact=replace(fact,normalized_indices=starts)
            operands.append(fact)
        yield key,tuple(operands)
    else:
        for _,child in node.children:yield from source_events(child,facts,values,coordinates)


def check(summary,trace):
    assert summary.complete,summary.gaps
    writers,readers,first={},{},{}
    expected,entry=set(),set()
    for key,facts in trace:
        reads,writes=set(),set()
        for fact in facts:
            assert fact.storage.storage_id=='S'
            start=int(fact.normalized_indices[0])
            (reads if fact.mode=='read' else writes).update((x,) for x in range(start,start+fact.extents[0]))
        for x in reads:
            if x in writers:expected.add((writers[x],key,'RAW',x))
            else:entry.add((key,x))
        for x in writes:
            if x in writers:expected.add((writers[x],key,'WAW',x))
            expected.update((r,key,'WAR',x) for r in readers.get(x,()))
            first.setdefault(x,key)
            writers[x],readers[x]=key,set()
        for x in reads-writes:readers.setdefault(x,set()).add(key)
    assert edges(summary)==expected
    assert boundary(summary.entry_reads)==entry
    assert boundary(summary.first_writes)=={(key,x) for x,key in first.items()}
    assert boundary(tuple(f for b in summary.state.allocations for f in b.writers))=={(key,x) for x,key in writers.items()}
    assert boundary(tuple(f for b in summary.state.allocations for f in b.readers))=={(key,x) for x,ks in readers.items() for key in ks}


def config(variable,kind='coherent_parameter'):
    return enter_axis(root_domain(),ExecutionAxis(SourceRef(('config',)),variable,0,4,kind))


def chosen_nodes(root,domain):
    return [refine_node(n,intersect(n.domain,domain)) for n in leaves(root)
            if not intersect(n.domain,domain).empty]


@pytest.mark.parametrize('missing_else',[True,False])
def test_external_choice_partial_overwrite_and_missing_else(missing_else):
    p=t.Var('p','int64');s=storage()
    facts={0:(access(s,'write'),),1:(access(s,'write',2,5),),
           2:(access(s,'read'),),3:(access(s,'write',0,2),)}
    statement=t.SeqStmt([t.Evaluate(0),t.IfThenElse(p<2,t.Evaluate(1),None if missing_else else t.Evaluate(3)),t.Evaluate(2)])
    source,root,_=build(statement,facts,config(p))
    result=summarize_cases(root)
    assert result.complete and len(result.cases)==2
    for case in result.cases:
        bounds=case.domain.expression_context.ranges[p]
        for value in range(int(bounds.min),int(bounds.min)+int(bounds.extent)):
            check(case.transfer,source_events(source,facts,{p:value}))
        assert all(not d.source.iterations and not d.target.iterations for d in case.transfer.dependencies)
    compatibility=transfer(root)
    assert not compatibility.complete and not compatibility.state.unknown_effects
    assert any(g.category=='target_representation' for g in compatibility.gaps)


@pytest.mark.parametrize('kind',['thread','parallel_element','serial_element','unclassified'])
def test_thread_element_and_unclassified_ranges_are_not_uniform_scenarios(kind):
    p=t.Var('not_a_thread_name','int64');s=storage()
    domain=config(p,kind) if kind!='unclassified' else with_range(root_domain(),p,0,4)
    _,root,_=build(t.IfThenElse(p<2,t.Evaluate(0),t.Evaluate(1)),
                  {0:(access(s,'write'),),1:(access(s,'read'),)},domain)
    assert not summarize_cases(root).complete


@pytest.mark.parametrize('count',[0,1,2,5])
@pytest.mark.parametrize('start',[0,3])
def test_branch_inside_loop_matches_original_source_trace(count,start):
    k=t.Var('k','int64');s=storage()
    facts={0:(access(s,'read'),),1:(access(s,'write',2,5),),2:(access(s,'read'),access(s,'write'))}
    body=t.SeqStmt([t.Evaluate(0),t.IfThenElse(k!=start+2,t.Evaluate(1),None),t.Evaluate(2)])
    source,root,_=build(t.For(k,start,count,t.ForKind.SERIAL,body),facts)
    summary=transfer(root)
    check(summary,source_events(source,facts))
    selections=[a for d in summary.dependencies for endpoint in (d.source,d.target) for a in endpoint.iterations]
    assert all((a.axis.start,a.axis.extent)==(start,count) for a in selections)
    if count>=5:
        cross=[d for d in summary.dependencies if d.source.operation_key==d.target.operation_key and not d.axis_relations]
        assert cross


def test_nested_loop_and_sibling_scope_exits():
    i,k=t.Var('i','int64'),t.Var('k','int64');s=storage()
    facts={0:(access(s,'write',1,6),),1:(access(s,'read'),access(s,'write')),2:(access(s,'read'),)}
    inner=t.For(k,2,4,t.ForKind.SERIAL,t.SeqStmt([t.IfThenElse(k==3,t.Evaluate(0),None),t.Evaluate(1)]))
    source,root,_=build(t.SeqStmt([t.For(i,7,2,t.ForKind.SERIAL,inner),t.Evaluate(2)]),facts)
    check(transfer(root),source_events(source,facts))


def test_loop_inside_branch_preserves_original_definition_in_other_case():
    p,k=t.Var('p','int64'),t.Var('k','int64');s=storage()
    facts={0:(access(s,'write'),),1:(access(s,'write',2,5),),2:(access(s,'read'),)}
    statement=t.SeqStmt([t.Evaluate(0),t.IfThenElse(p!=2,t.For(k,2,3,t.ForKind.SERIAL,t.Evaluate(1)),None),t.Evaluate(2)])
    source,root,_=build(statement,facts,config(p))
    result=summarize_cases(root)
    assert result.complete and len(result.cases)==3
    for case in result.cases:
        value=int(case.domain.expression_context.ranges[p].min)
        check(case.transfer,source_events(source,facts,{p:value}))


def test_large_loop_does_not_visit_or_close_each_round():
    s=storage();sizes=[]
    for count in (10,10**9):
        k=t.Var('k','int64')
        _,root,calls=build(t.For(k,0,count,t.ForKind.SERIAL,
            t.SeqStmt([t.IfThenElse(k!=2,t.Evaluate(0),None),t.Evaluate(1)])),
            {0:(access(s,'write',2,5),),1:(access(s,'read'),access(s,'write'))})
        summary=transfer(root)
        assert summary.complete,summary.gaps
        sizes.append((len(calls),len(summary.dependencies),len(summary.children)))
    assert sizes[0]==sizes[1]


def test_selected_case_reaches_real_consumer_but_compatibility_does_not():
    from conftest import needs_tilesight
    if needs_tilesight.args[0]:pytest.skip('needs pinned TileSight environment')
    from tilesight_for_tilelang import backend
    p=t.Var('p','int64');s=storage()
    facts={0:(access(s,'read'),access(s,'write')),1:(access(s,'write',2,5),)}
    _,root,_=build(t.SeqStmt([t.IfThenElse(p<2,t.Evaluate(1),None),t.Evaluate(0)]),facts,config(p))
    result=summarize_cases(root);ts=backend.load()
    assert result.complete
    with pytest.raises(AssertionError,match='partial scope'):
        project_for_test(list(leaves(root)),transfer(root),ts)
    for case in result.cases:
        nodes=chosen_nodes(root,case.domain)
        program,_,_,_,_=project_for_test(nodes,case.transfer,ts)
        analysis=backend.analyze(ts,program,backend.arch(ts))
        assert sum(x.executed_flops for x in analysis.ops.values())==8+(3 if len(nodes)==2 else 0)
        assert analysis.launch('main').kernel_body_s>0


def test_adjacent_nested_choices_refine_one_frontier_per_execution():
    p=t.Var('p','int64');s=storage()
    facts={0:(access(s,'write'),),1:(access(s,'write',1,4),),
           2:(access(s,'read',0,3),),3:(access(s,'read',2,7),access(s,'write',2,7)),
           4:(access(s,'write',5,8),),5:(access(s,'read'),)}
    statement=t.SeqStmt([
        t.Evaluate(0),
        t.IfThenElse(t.Or(p==0,p==2),t.Evaluate(1),t.Evaluate(2)),
        t.IfThenElse(p<3,t.IfThenElse(p!=1,t.Evaluate(3),None),t.Evaluate(4)),
        t.Evaluate(5)])
    source,root,_=build(statement,facts,config(p))
    result=summarize_cases(root)
    assert result.complete
    seen=set()
    for case in result.cases:
        bounds=case.domain.expression_context.ranges[p]
        for value in range(int(bounds.min),int(bounds.min)+int(bounds.extent)):
            assert value not in seen
            seen.add(value)
            check(case.transfer,source_events(source,facts,{p:value}))
    assert seen==set(range(4))


def test_sibling_conditional_loops_keep_distinct_coordinate_scopes():
    k,j=t.Var('k','int64'),t.Var('j','int64');s=storage()
    facts={0:(access(s,'write'),),1:(access(s,'write',2,5),),
           2:(access(s,'read'),),3:(access(s,'read'),access(s,'write'))}
    statement=t.SeqStmt([
        t.Evaluate(0),
        t.For(k,3,5,t.ForKind.SERIAL,t.IfThenElse(k!=5,t.Evaluate(1),None)),
        t.For(j,8,3,t.ForKind.SERIAL,t.SeqStmt([
            t.Evaluate(2),t.IfThenElse(j==9,t.Evaluate(3),None)])),
        t.Evaluate(2)])
    source,root,_=build(statement,facts)
    check(transfer(root),source_events(source,facts))


def test_later_choice_specializes_symbolic_prefix_before_loop_exit():
    k=t.Var('k','int64');s=storage()
    indexed=replace(access(s,'write',0,1),normalized_expressions=(k,))
    facts={0:(indexed,),1:(access(s,'read',7,8),),2:(access(s,'read',6,7),)}
    statement=t.For(k,0,2,t.ForKind.SERIAL,t.SeqStmt([
        t.Evaluate(0),t.IfThenElse(k==0,t.Evaluate(1),t.Evaluate(2))]))
    source,root,_=build(statement,facts)
    summary=transfer(root)
    check(summary,source_events(source,facts))
    assert not any(d.kind=='WAW' for d in summary.dependencies)


def test_specialization_preserves_cut_prefix_fragments():
    k=t.Var('k','int64');s=storage()
    indexed=replace(access(s,'write',0,1),normalized_expressions=(k,))
    facts={0:(access(s,'write'),),1:(indexed,),2:(access(s,'read'),)}
    statement=t.For(k,0,2,t.ForKind.SERIAL,t.SeqStmt([
        t.Evaluate(0),t.Evaluate(1),t.IfThenElse(k==0,t.Evaluate(2),None)]))
    source,root,_=build(statement,facts)
    check(transfer(root),source_events(source,facts))


def test_close_singleton_uses_interval_not_wide_caller_context():
    k=t.Var('k','int64');s=storage()
    indexed=replace(access(s,'write',0,1),normalized_expressions=(k,))
    _,root,_=build(t.For(k,0,3,t.ForKind.SERIAL,t.Evaluate(0)),{0:(indexed,)})
    body=root.children[0][1]
    axis=body.domain.axes[-1]
    summary=close_loop(transfer(body),axis,body.domain.expression_context,active_interval=(1,2))
    assert summary.complete
    writer=summary.state.allocations[0].writers[0]
    assert cells(writer.region)=={(1,)}
    assert writer.occurrence.iterations[0].axis is axis
    assert writer.occurrence.iterations[0].interval==(1,2)
    assert (axis.start,axis.extent)==(0,3)
    unclosed=close_loop(transfer(body),axis,body.domain.expression_context,active_interval=(0,2))
    assert not unclosed.complete
    assert any(g.reason=='varying_loop_region_not_closed' for g in unclosed.gaps)


def test_unresolved_condition_keeps_original_reason_and_source():
    flag=t.decl_buffer((1,),'int32',name='flag',scope='local.var');s=storage()
    _,root,_=build(t.SeqStmt([t.Evaluate(0),t.IfThenElse(t.BufferLoad(flag,[0])>0,t.Evaluate(1),None)]),
        {0:(access(s,'write'),),1:(access(s,'read'),)})
    summary=transfer(root)
    assert not summary.complete
    gaps=[g for g in summary.gaps if 'SCALAR_STATE_UNRESOLVED' in g.reason]
    assert gaps and all(g.sources for g in gaps)


def test_external_loop_case_boundary_preserves_child_access_gap():
    k,p=t.Var('k','int64'),t.Var('p','int64');s=storage()
    unknown=replace(access(s,'write'),normalized_indices=('unmapped_address',))
    _,root,_=build(t.For(k,0,2,t.ForKind.SERIAL,
        t.IfThenElse(p<2,t.Evaluate(0),t.Evaluate(1))),
        {0:(unknown,),1:(access(s,'read'),)},config(p))
    source=list(leaves(root))[0].source
    summary=transfer(root)
    assert not summary.complete
    assert any(g.reason=='loop_external_case_partition_not_closed' for g in summary.gaps)
    assert any(g.reason=='address_or_finite_width_not_interpreted' and g.sources==(source,)
               for g in summary.gaps)


def test_serial_segments_real_backend_work_and_explicit_interval_projection():
    from conftest import needs_tilesight
    if needs_tilesight.args[0]:pytest.skip('needs pinned TileSight environment')
    from tilesight_for_tilelang import backend
    k=t.Var('k','int64');s=storage()
    facts={0:(access(s,'write',2,5),),1:(access(s,'read'),access(s,'write'))}
    _,root,_=build(t.For(k,2,5,t.ForKind.SERIAL,
        t.SeqStmt([t.IfThenElse(k!=4,t.Evaluate(0),None),t.Evaluate(1)])),facts)
    assert transfer(root).complete
    body=root.children[0][1]
    axis=next(a for a in body.domain.axes if a.source==root.source)
    cases=sorted(summarize_cases(body).cases,key=lambda c:int(c.domain.expression_context.ranges[k].min))
    ts=backend.load();programs=[];expected=[];mappings=[]
    for index,case in enumerate(cases):
        bounds=case.domain.expression_context.ranges[k]
        interval=(int(bounds.min),int(bounds.min)+int(bounds.extent))
        summary=close_loop(case.transfer,axis,case.domain.expression_context,active_interval=interval)
        assert all(periodic_distance(d,axis)[0] is None for d in summary.dependencies)
        program,_,deps,_,_=project_for_test(chosen_nodes(body,case.domain),summary,ts,axis,
                                           active_interval=interval,prefix=f'seg{index}_')
        programs.append(program);expected.append(deps)
        mappings.append((program.launches[0].body.loop_id,axis,interval))
    launch=programs[0].launches[0]
    combined=replace(programs[0],launches=(replace(launch,
        body=ts.sight.Sequence(tuple(p.launches[0].body for p in programs))),))
    arch=backend.arch(ts)
    analysis=backend.analyze(ts,combined,arch)
    assert sum(x.executed_flops for x in analysis.ops.values())==52
    assert analysis.launch('main').kernel_body_s>0
    assert all(site.op.timing is None for site in combined.op_sites())
    from tilesight.modeling.program.lowering import lower_launch
    from tilesight.modeling.lowering import lower_periodic
    from tilesight.modeling.program.generic_oracle import GenericOracle,BindingContext,WaveView
    lowered=lower_launch(combined.launches[0],'segments',ts.sight.WorkGroup(),backend.options(ts))
    provenance=dict(analysis.launch('main').provenance)
    oracle=GenericOracle(arch,backend.options(ts),ts.sight.Context())
    wave=WaveView(**(provenance['tail_wave_context'] or provenance['wave_context']))
    binding=BindingContext('main','segments',lowered.trip_counts,(),wave,'fixture',oracle.view.arch_id,'fixture','fixture')
    bound=oracle.bind(lowered.sites,binding,None)
    for (name,original,interval),deps in zip(mappings,expected):
        assert original is axis and (axis.start,axis.extent)==(2,5)
        dag=lower_periodic(lowered.kernel,name,oracle=bound)
        assert {(d.source,d.target,d.iteration_distance) for d in dag.dependencies}==deps
