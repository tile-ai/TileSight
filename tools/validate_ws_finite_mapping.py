"""Inspect solved WS finite event mappings on the two primary WS examples."""
import argparse
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    from examples.run import request
    from tilesight_for_tilelang.staged import profile_staged_request
    from tilesight_for_tilelang.semantics.scheduling_plan import ws_dependency
    from tilesight_for_tilelang.semantics.ws_projection import build_finite_mapping,mapping_report
    original=ws_dependency.analyze_ws_scope
    summaries={}
    for name in ('gemm','gqa'):
        captured=[]
        def inspect(scope):
            plan=original(scope)
            mapping=build_finite_mapping(plan)
            captured.append((plan,mapping))
            return plan
        with patch.object(ws_dependency,'analyze_ws_scope',inspect):
            profile=profile_staged_request(request(name),table_only=True)
        assert profile.failure is None,(name,profile.failure)
        assert len(captured)==1,(name,len(captured))
        plan,mapping=captured[0]
        payload=mapping_report(mapping)
        (args.output_dir/(name+'.json')).write_text(json.dumps(payload,indent=2),encoding='utf-8')
        reasons=Counter(reason for r in mapping.relations for reason in r.issues)
        summary=dict(status=mapping.status,**payload['summary'],issues=mapping.issues,
            relation_findings=dict(reasons),domain_statuses=dict(Counter(d.status for d in plan.event_domains)),
            timing='not_applied',protocol_diagnostics=plan.diagnostics)
        summaries[name]=summary
        print(name,summary,flush=True)
        (args.output_dir/'summary.json').write_text(json.dumps(summaries,indent=2))
    assert all(s['status']=='complete' for s in summaries.values()),summaries


if __name__=='__main__':main()
