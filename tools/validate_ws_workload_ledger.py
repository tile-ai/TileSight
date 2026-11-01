"""Native P1/workload ledger inspection for the fixed WS fixtures; no GPU."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch


CASES=('unmapped-gqa-ws-persistent-noncausal-8192',
       'unmapped-gqa-ws-persistent-causal-8192','shared-expert-dense-down')


def summarize_report(report, case_id):
    families=defaultdict(lambda:dict(invocations=0,flops=0.,unresolved=0))
    for ledger in report['scopes']:
        assert len({r['instance_id'] for r in ledger['rows']})==len(ledger['rows'])
        for s in ledger['sources']:
            values=families[s['family']]
            if s['invocation_count'] is not None:values['invocations']+=s['invocation_count']
            values['unresolved']+=sum(q['value'] is None for q in s['total_quantities'])
            values['flops']+=sum(q['value'] for q in s['total_quantities'] if q['metric']=='flops' and q['value'] is not None)
            if s['owned_tasks']:
                for total,mean in zip(s['total_quantities'],s['mean_task_quantities']):
                    if total['value'] is not None and mean['value'] is not None:
                        assert abs(mean['value']*len(s['owned_tasks'])-total['value'])<=1e-8*max(1,abs(total['value']))
    findings=Counter(reason for l in report['scopes'] for row in l['rows'] for reason in row['issues'])
    findings.update(reason for l in report['scopes'] for row in l['sources'] for reason in row['issues'])
    findings.update(reason for l in report['scopes'] for reason in l['issues'])
    summary=dict(status=report['status'],scopes=len(report['scopes']),rows=sum(len(l['rows']) for l in report['scopes']),
        findings=findings,families=dict(families),
        nonuniform_sources=sum(s['task_nonuniform'] is True for l in report['scopes'] for s in l['sources']))
    if 'gqa' in case_id:
        rounds=260 if 'noncausal' not in case_id else 512
        # Two consumers each perform QK and PV for every KV tile.
        assert families['gemm']['invocations']==4*rounds,(case_id,summary)
        # half_m=64, head_dim=128, block_n=128 for both GEMMs.
        assert families['gemm']['flops']==4*rounds*2*64*128*128,(case_id,summary)
        assert families['gemm']['unresolved']==0,(case_id,summary)
        roles=defaultdict(Counter)
        for ledger in report['scopes']:
            for s in ledger['sources']:
                if s['family']!='gemm':continue
                transpose=dict(s['attributes'])['transpose_b']
                kind='QK' if int(transpose) else 'PV'
                assert s['invocation_count'] is not None
                roles[s['role_ref']][kind]+=s['invocation_count']
                roles[s['role_ref']][kind+':'+s['phase']]+=s['invocation_count']
        assert len(roles)==2
        for role,counts in roles.items():
            assert counts['QK']==counts['PV']==rounds,(case_id,role,counts)
            assert counts['PV:body']==rounds-8 and counts['PV:suffix']==8,(case_id,role,counts)
        summary['consumer_checks']=dict(roles)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--reports-only', action='store_true', help='Audit existing detached reports without recapturing IR')
    parser.add_argument('--case', action='append', choices=CASES, help='Restrict validation to a fixed fixture')
    args=parser.parse_args(); args.output_dir.mkdir(parents=True,exist_ok=True)
    cases=args.case or CASES
    if args.reports_only:
        summaries={case:[summarize_report(json.loads((args.output_dir/(case+'.json')).read_text()),case)] for case in cases}
        (args.output_dir/'summary.json').write_text(json.dumps(summaries,indent=2))
        print(json.dumps(summaries,indent=2)); return
    from tools.tileops_cases.run import find_case,build_source,profile_case
    from tilesight_for_tilelang.semantics import scheduling_plan
    from tilesight_for_tilelang.semantics.workload import extract_operation_work
    from tilesight_for_tilelang.semantics.workload.binding import bind_source_work
    from tilesight_for_tilelang.semantics.workload.ws_ledger import project_ws_work,ledger_report
    original=scheduling_plan.normalize_execution_structure
    summaries={}
    for case_id in cases:
        captured=[]; errors=[]
        def inspect(selected,**kwargs):
            try:
                # Same ordering as staged.py: source work precedes P1.
                work=bind_source_work(selected,extract_operation_work(selected))
                p1=original(selected,**kwargs)
                ledgers=project_ws_work(work,p1)
                report=ledger_report(ledgers)
                (args.output_dir/(case_id+'.json')).write_text(json.dumps(report,indent=2))
                summary=summarize_report(report,case_id)
                captured.append(summary)
                return p1
            except Exception as error:
                errors.append(error)
                raise
        with patch.object(scheduling_plan,'normalize_execution_structure',inspect):
            case,_=find_case(case_id); jit,prim=build_source(case)
            profile_case(case,jit,prim,None,stop_after='execution-structure')
        if errors:raise errors[0]
        assert captured,(case_id,'workload ledger not reached')
        summaries[case_id]=captured
        (args.output_dir/'summary.json').write_text(json.dumps(summaries,indent=2))
        print(case_id,captured,flush=True)


if __name__=='__main__':main()
