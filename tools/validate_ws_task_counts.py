"""Audit original-P1 count tables while prohibiting exact-task tree expansion."""
import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--case',action='append',required=True)
    args=parser.parse_args(); args.output_dir.mkdir(parents=True,exist_ok=True)
    from tools.tileops_cases.run import find_case,build_source,profile_case
    from tilesight_for_tilelang.semantics.scheduling_plan import normalize_execution_structure
    from tilesight_for_tilelang.semantics.workload import extract_operation_work
    from tilesight_for_tilelang.semantics.workload.binding import bind_source_work
    from tilesight_for_tilelang.semantics.workload.ws_counts import project_ws_counts,count_report
    for name in args.case:
        reports=[]
        def inspect(selected,**kwargs):
            work=bind_source_work(selected,extract_operation_work(selected))
            execution=normalize_execution_structure(selected,**kwargs)
            tables=project_ws_counts(work,execution)
            reports.append(count_report(tables))
            return execution
        with patch('tilesight_for_tilelang.semantics.scheduling_plan.normalize_execution_structure',inspect), \
             patch('tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.finalize',lambda scope,nodes,index:scope), \
             patch('tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.normalization.normalize_tasks',
                   side_effect=AssertionError('count table cannot clone task trees')):
            case,_=find_case(name);jit,prim=build_source(case)
            profile=profile_case(case,jit,prim,None,stop_after='execution-structure')
        if not reports:
            raise AssertionError((name,'count stage not reached',str(profile)))
        (args.output_dir/(name+'.json')).write_text(json.dumps(reports,indent=2),encoding='utf-8')
        rows=[r for report in reports for scope in report['scopes'] for r in scope['operations']]
        print(name,json.dumps(dict(rows=len(rows),samples=sum(len(r['samples']) for r in rows),
            issues=dict(Counter(i for r in rows for i in r['issues'])),
            nonuniform=sum(r['nonuniform'] is True for r in rows))),flush=True)


if __name__=='__main__':main()
