"""Inspect real WS output binding and verify semantic identity, without GPU runs."""
import argparse
from dataclasses import fields
import json
from math import isclose
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--case',action='append',required=True)
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    from tools.tileops_cases.core import load_suite,build_source,bindings
    from tilesight_for_tilelang.entry import ResolvedKernel
    from tilesight_for_tilelang.staged import profile_staged_request
    from tilesight_for_tilelang.semantics.program_binding.reporting import write_staged_bundle
    from tilesight_for_tilelang.semantics.ws_projection.binding import attach_workload
    suite,_=load_suite();cases={c['id']:c for c in suite['cases']}
    for name in args.case:
        case=cases[name];jit,prim=build_source(case)
        kernel=SimpleNamespace(target_arch=case['target']['architecture'],bindings=bindings(case,prim))
        resolved=ResolvedKernel(prim,tuple(dict(getattr(jit,'pass_configs',None) or {}).items()),'fixture_jit','fixture',name)
        checks=[]
        def inspect(plan,scope,ledger,average):
            result=attach_workload(plan,scope,ledger,average)
            for field in fields(plan):
                if field.name!='workload_binding':
                    assert getattr(result,field.name) is getattr(plan,field.name),field.name
            binding=result.workload_binding
            conserved=0
            for row in binding.average.operations:
                if row.issues:continue
                for q,total in zip(row.quantities,row.total_quantities):
                    assert q.value is not None and total.value is not None
                    assert isclose(q.value*row.owner_tasks,total.value,rel_tol=1e-10,abs_tol=1e-10)
                    conserved+=1
            checks.append(dict(scope=plan.scope_id,semantic_fields_unchanged=True,
                P2_diagnostics=len(plan.diagnostics),average_status=average.status,
                average_rows=len(average.operations),count_status=average.counts.status,
                rows_with_issues=sum(bool(o.issues) for o in average.operations),
                conserved_quantities=conserved,links=len(binding.links),link_issues=binding.issues))
            return result
        with patch('tilesight_for_tilelang.entry.resolve',return_value=resolved), \
             patch('tilesight_for_tilelang.semantics.ws_projection.binding.attach_workload',inspect):
            profile=profile_staged_request(kernel,table_only=True)
        payload=write_staged_bundle(profile,args.output_dir/name)
        assert profile.failure is None,profile.failure
        assert checks,(name,'WS binding not reached')
        timing=[]
        for report in profile.ws_projection_report:
            binding=report.get('workload_binding')
            if not binding or not binding['average_enabled']:
                continue
            stage=report['conversion_stages']['template_work']
            reconstruction=[row for row in stage['audit']
                            if row and row[0]=='average_source_reconstruction']
            assert binding['replacement']=='applied',(name,binding['replacement'],report['requirements'])
            assert report['summary']['template_work_status']=='complete',(name,report['requirements'])
            assert not report['requirements'],(name,report['requirements'])
            assert reconstruction and all(row[-1] is True for row in reconstruction),name
            timing.append(dict(scope=report['scope_id'],replacement=binding['replacement'],
                source_work_status=report['summary']['source_work_status'],
                template_work_status=report['summary']['template_work_status'],
                reconstructed_quantities=len(reconstruction)))
        assert timing,(name,'averaged WS timing consumer not reached')
        checks.append(dict(timing=timing))
        (args.output_dir/(name+'-audit.json')).write_text(json.dumps(checks,indent=2),encoding='utf-8')
        print(name,json.dumps(checks),flush=True)


if __name__=='__main__':main()
