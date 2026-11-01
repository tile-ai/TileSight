"""Audit real persistent GQA counter/phase values at every valid task and round.

This is a P1 query acceptance check, not a P2 generation or timing test.
Run in the native TileLang environment; no GPU or kernel execution is needed.
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    from tilelang import tvm
    from tools.tileops_cases.run import find_case,build_source,profile_case
    from tilesight_for_tilelang.semantics.expression_query import ExpressionResolver
    from tilesight_for_tilelang.semantics.expression_index import expression_children
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent import queries
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.query_facts import loop_domain_facts,task_query_context
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.reporting import ws_prepared_report
    t=tvm.tirx;original=queries.prepare_task_queries;summary={}

    def buffer_paths(expr,path=()):
        if isinstance(expr,t.BufferLoad):return [path]
        return [p for key,child in expression_children(expr) for p in buffer_paths(child,path+(key,))]

    for case_id in ('unmapped-gqa-ws-persistent-noncausal-8192',
                    'unmapped-gqa-ws-persistent-causal-8192','shared-expert-dense-down'):
        seen=set();counts=dict(tasks=0,phase_queries=0,counter_queries=0,round_value_checks=0)
        def audit(scope,nodes,index):
            candidates=original(scope,nodes,index)
            if scope.scope_id in seen:return candidates
            seen.add(scope.scope_id)
            prepared=replace(scope,persistent_candidates=candidates)
            (args.output_dir/(case_id+'.json')).write_text(json.dumps(ws_prepared_report(prepared),indent=2))
            ops={o.instance_id:o for o in scope.operations};by_path={n.occurrence:n for n in nodes}
            resolver=ExpressionResolver(index)
            for candidate in candidates:
                assert candidate.task_query_state=='operands_prepared',(case_id,candidate.task_query_state,
                    [(p.call_name,p.issues) for task in candidate.task_protocols for p in task.protocols if p.issues])
                assert candidate.template_state=='not_normalized' and candidate.protocol_state=='not_rebased'
                counts['tasks']+=len(candidate.task_protocols)
                if case_id=='shared-expert-dense-down':
                    assert len(candidate.task_protocols)==3
                    assert len({task.role_ref for task in candidate.task_protocols})==3
                    assert all(task.inner_minimum==0 and task.inner_extent==2 for task in candidate.task_protocols)
                    continue
                domains={d.role_ref:d for d in candidate.domains};roles={r.role_ref:r for r in candidate.roles}
                facts=loop_domain_facts(candidate,nodes,index)
                expected_counts=([1,64,2,63,3,62,4,61] if 'noncausal' not in case_id else [64]*8)
                assert len(roles)==3
                for task in candidate.task_protocols:
                    role=roles[task.role_ref];active=[r for r in domains[task.role_ref].instances if r.status=='active']
                    assert [r.inner_extent for r in active]==expected_counts
                    ordinal=next(i for i,r in enumerate(active) if r.coordinates==task.coordinates)
                    row=active[ordinal];entry=sum(expected_counts[:ordinal]);N=row.inner_extent
                    axis=by_path[role.inner_occurrence].loop.variable
                    for protocol in task.protocols:
                        if protocol.call_name!='tl.mbarrier_wait_parity':continue
                        scalar=next(s for s in protocol.scalars if s.path[-1]=='arg:1')
                        text=str(scalar.original)
                        kind='K' if 'gi_k' in text else 'V' if 'gi_v' in text else 'Q' if 'gi_q' in text else None
                        assert kind is not None,(case_id,text)
                        producer='gi_kp' in text or 'gi_vp' in text
                        op=ops[protocol.operation_ref]
                        inside=op.site.occurrence[:len(role.inner_occurrence)]==role.inner_occurrence
                        rounds=range(1 if kind=='V' else 0,N) if inside else (0,)
                        paths=buffer_paths(scalar.original);assert len(paths)==1
                        context=task_query_context(op,role,row)
                        counter=resolver.resolve(replace(scalar.query.request,
                            child_path=scalar.query.request.child_path+paths[0]),context,ws_loop_domains=facts,
                            protected_coordinates=tuple(a.variable for a in op.context.context.axes
                                if a.variable not in context.fixed_coordinates),
                            assumptions=tuple(p.value for p in op.context.context.predicates))
                        assert counter.status in ('constant','symbolic'),(case_id,task.coordinates,text,counter.reasons)
                        counts['phase_queries']+=1;counts['counter_queries']+=1
                        for n in rounds:
                            expected=ordinal if kind=='Q' else entry+n if kind=='K' else entry+(n-1 if inside else N-1)
                            env={axis:t.IntImm(axis.dtype,n)}
                            actual_counter=tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(counter.value,env))
                            actual_phase=tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(scalar.value,env))
                            assert isinstance(actual_counter,t.IntImm) and int(actual_counter)==expected,(
                                case_id,task.coordinates,text,n,str(actual_counter),expected)
                            assert isinstance(actual_phase,t.IntImm) and int(actual_phase)==(expected+producer)%2,(
                                case_id,task.coordinates,text,n,str(actual_phase),expected)
                            counts['round_value_checks']+=2
            return candidates
        with patch.object(queries,'prepare_task_queries',audit):
            case,_=find_case(case_id);jit,prim=build_source(case)
            profile_case(case,jit,prim,None,stop_after='execution-structure')
        assert counts['tasks']>0,(case_id,'no candidate audited')
        if case_id!='shared-expert-dense-down':
            assert counts['tasks']==24 and counts['phase_queries']==88
        summary[case_id]=dict(status='passed',**counts)
        (args.output_dir/'summary.json').write_text(json.dumps(summary,indent=2))
        print(case_id,summary[case_id],flush=True)


if __name__=='__main__':
    main()
