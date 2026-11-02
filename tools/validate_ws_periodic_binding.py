"""Targeted compact WS binding audit, optionally running the common backend."""
import argparse
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--example',action='append',choices=('gemm','gqa'))
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--timing',action='store_true')
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    from examples.run import request
    from tilesight_for_tilelang.staged import profile_staged_request
    from tilesight_for_tilelang.semantics.ws_projection import periodic
    from tilesight_for_tilelang.progress import fact
    original=periodic.project_periodic
    for name in args.example or ('gemm','gqa'):
        captured=[]
        def inspect(plan,candidate,projected,work,workload,execution):
            result=original(plan,candidate,projected,work,workload,execution)
            source={s.source_id:s.fact.name for s in workload.operations}
            names={e.event_id:source.get(e.source.source_work_ref,'') for e in plan.events}
            captured.append(dict(product=fact(result),issues=[
                dict(reason=i[-1],names=[names.get(v,'') for v in i[:-1]],refs=i[:-1]) for i in result.requirements]))
            return result
        with patch.object(periodic,'project_periodic',inspect),patch(
            'tilesight_for_tilelang.semantics.ws_projection.finite.build_finite_mapping',
            side_effect=AssertionError('production must not expand the main loop')):
            profile=profile_staged_request(request(name),table_only=not args.timing)
        payload=profile.payload()
        (args.output_dir/(name+'.json')).write_text(json.dumps(dict(profile=payload,conversion=captured),indent=2))
        print(name,'failure',profile.failure,flush=True)
        print(name,'status',payload['status'],'estimate',payload['estimate'],'requirements',payload['requirements'],flush=True)
        if args.timing:
            from tilesight_for_tilelang.semantics.program_binding.reporting import write_staged_bundle
            write_staged_bundle(profile,args.output_dir/name)
        for c in captured:
            print(name,'requirements',dict(Counter(i['reason'] for i in c['issues'])),flush=True)
            for reason in dict.fromkeys(i['reason'] for i in c['issues']):
                sample=next(i for i in c['issues'] if i['reason']==reason)
                print('sample',reason,sample['names'],[r[-130:] for r in sample['refs']],flush=True)
        if profile.failure:
            raise RuntimeError(profile.failure)


if __name__=='__main__':main()
