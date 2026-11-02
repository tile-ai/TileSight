"""Inspect new population metadata before exact-task normalization (P1 only).

The interception is an audit boundary, not a production-route option. Exact
normalization is prohibited; the existing structure/P1 parsing is unchanged.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--case',action='append',required=True)
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    from tools.tileops_cases.run import find_case,build_source,profile_case
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.template import describe_population,plan_repetition
    from tilesight_for_tilelang.progress import fact
    for name in args.case:
        records=[]
        def inspect(scope,nodes,index):
            population=describe_population(scope)
            repetition=plan_repetition(population)
            records.append(dict(population=fact(population),repetition=fact(repetition),
                owner_counts=[(o.population_count,o.execution_count,o.local_count) for o in repetition.owners],
                source_operations=len(scope.operations),components=len(population.components),
                status=repetition.status,protocol_entry='not_bound',production_route='unchanged'))
            return scope
        with patch('tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.finalize',inspect), \
             patch('tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.normalization.normalize_tasks',
                   side_effect=AssertionError('population audit cannot expand task trees')):
            case,_=find_case(name);jit,prim=build_source(case)
            profile_case(case,jit,prim,None,stop_after='execution-structure')
        assert records, (name,'P1 WS input not reached')
        assert all(r['source_operations']==r['components'] for r in records)
        (args.output_dir/(name+'.json')).write_text(json.dumps(records,indent=2),encoding='utf-8')
        print(name,json.dumps([{k:r[k] for k in ('status','owner_counts','source_operations','components')} for r in records]),flush=True)


if __name__=='__main__':main()
