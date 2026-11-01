"""Inspect exact persistent task views before P2 consumption; no GPU required."""
import argparse
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--p2',action='store_true',help='Also inspect P2 on the prepared task view')
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    from tools.tileops_cases.run import find_case,build_source,profile_case
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent import normalization
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.reporting import ws_prepared_report
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.rounds import register
    from dataclasses import replace
    original=normalization.normalize_tasks;summary={}
    for case_id in ('unmapped-gqa-ws-persistent-noncausal-8192','unmapped-gqa-ws-persistent-causal-8192','shared-expert-dense-down'):
        results=[];errors=[]
        def audit(scope,nodes,index):
            view=original(scope,nodes,index)
            if view is None:return view
            payload=ws_prepared_report(replace(scope,persistent_normalization=view))
            (args.output_dir/(case_id+'.json')).write_text(json.dumps(payload,indent=2))
            assert view.status=='prepared',(case_id,view.diagnostics)
            normalized=view.scope
            assert normalized.barrier_declarations==scope.barrier_declarations
            assert len(normalized.barrier_declarations)==len(scope.barrier_declarations)
            assert normalized.incoming_operations==scope.incoming_operations
            assert normalized.incoming_protocol_inputs==scope.incoming_protocol_inputs
            assert normalized.incoming_structure==scope.incoming_structure
            counts=Counter(old for _,old,_,_ in view.operation_instances)
            roles={r.role_ref:r for c in scope.persistent_candidates for r in c.roles}
            domains={d.role_ref:d for c in scope.persistent_candidates for d in c.domains}
            for op in scope.operations:
                role=roles.get(op.role_ref)
                depth=sum(len(op.site.occurrence)>len(a.occurrence) and
                    op.site.occurrence[:len(a.occurrence)]==a.occurrence for a in role.task_axes) if role else 0
                expected=len({row.coordinates[:depth] for row in domains[op.role_ref].instances if row.status=='active'}) if depth else 1
                assert counts[op.instance_id]==expected,(case_id,op.instance_id,counts[op.instance_id],expected)
            assert set(counts)=={o.instance_id for o in scope.operations}
            ids={o.instance_id for o in normalized.operations}
            assert len(ids)==len(normalized.operations)
            assert all(e.operation_ref in ids for e in normalized.handoff_endpoints)
            assert all(p.operation_ref in ids for p in normalized.protocol_inputs)
            originals={l.loop_ref:l for l in scope.loops}
            normalized_loops={l.loop_ref:l for l in normalized.loops}
            assert set(normalized_loops)=={new for new,_,_,_,_ in view.loop_instances}
            assert all(old in originals and normalized_loops[new].header is originals[old].header
                       for new,old,_,_,_ in view.loop_instances)
            rounds,endpoints,findings=register(normalized)
            assert not findings,(case_id,findings)
            assert all(len(e.loop_refs)<=1 for e in endpoints)
            expected=([2] if case_id=='shared-expert-dense-down' else [64]*8 if 'noncausal' in case_id else [1,64,2,63,3,62,4,61])
            for role in normalized.roles:
                values=[int(r.extent) for r in rounds if r.role_ref==role.role_ref and r.activation=='active']
                assert values==expected,(case_id,role.role_ref,values)
            missing=[(o.instance_id,'predicate') for o in normalized.operations if o.activation=='active'
                     and any(e is None for e,_,_,_ in o.predicates)]
            missing += [(p.operation_ref,p.issues) for p in normalized.protocol_inputs if p.activation=='active' and p.issues]
            missing += [(o.instance_id, 'operand_guard',g.status,g.reasons)
                        for o in normalized.operations if o.activation=='active'
                        for g in o.operand_guards
                        if g.effective_expression is None or g.status!='prepared']
            assert not missing,(case_id,missing[:5])
            results.append(dict(operations=len(ids),inner_loops=len(rounds),retired=len(view.retired_diagnostics),
                inherited_diagnostics=Counter(d.code for d in normalized.diagnostics),
                input_provenance='final_incoming_registry',workload_averaging='not_applied',status='passed'))
            if args.p2:
                from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.analysis import analyze_ws_scope
                from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.reporting import ws_dependency_report
                plan=analyze_ws_scope(replace(scope,persistent_normalization=view))
                (args.output_dir/(case_id+'-p2.json')).write_text(json.dumps(ws_dependency_report(plan),indent=2))
                assert plan.prepared is normalized
                events={e.event_id for e in plan.events};flips={f.event_id for f in plan.flips}
                assert all(r.source in events|flips and r.target in events|flips for r in plan.protocol_relations)
                results[-1]['p2']=dict(status='partial' if plan.diagnostics or normalized.diagnostics else 'complete',
                    diagnostics=Counter(code for _,code in plan.diagnostics),
                    stages=dict(plan.stages),flips=len(flips),relations=len(plan.protocol_relations),
                    generations=[dict(barrier=g.key,closed=None if g.closed_generations is None else g.closed_generations.count,requirements=g.requirements)
                                 for g in plan.barrier_result.generations])
            return view
        def checked(*a,**kw):
            try:
                return audit(*a,**kw)
            except Exception as exc:
                errors.append(exc)
                raise
        with patch.object(normalization,'normalize_tasks',checked):
            case,_=find_case(case_id);jit,prim=build_source(case)
            profile_case(case,jit,prim,None,stop_after='execution-structure')
        if errors:
            raise errors[0]
        assert results,(case_id,'no normalization audited')
        summary[case_id]=results
        (args.output_dir/'summary.json').write_text(json.dumps(summary,indent=2))
        print(case_id,results,flush=True)


if __name__=='__main__':main()
