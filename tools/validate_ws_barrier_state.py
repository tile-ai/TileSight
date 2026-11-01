"""Audit WS state-stage contracts and unchanged completed protocol graphs.

python -m tools.validate_ws_barrier_state --scan-dir <targeted> --baseline <scan>
"""
import argparse
import json
from pathlib import Path


def relation_signature(plan):
    names={f['event_id']:'flip:'+json.dumps([f['storage_ref'],f['slot'],f['protocol']])
           for f in plan['barrier_flips']}
    names.update({'barrier:'+old:'barrier:'+new for old,new in tuple(names.items())})
    def canonical(value):
        if isinstance(value,str):return names.get(value,value)
        if isinstance(value,list):return [canonical(v) for v in value]
        if isinstance(value,dict):return {k:canonical(v) for k,v in value.items()}
        return value
    return {json.dumps(canonical(r),sort_keys=True) for r in plan['protocol_relations']}


def audit(root, baseline=None):
    results=[]
    for path in sorted(root.glob('*/report/report.json')):
        case=path.parents[1].name
        report=json.loads(path.read_text())
        old_path=baseline/case/'report/report.json' if baseline else None
        old=json.loads(old_path.read_text()) if old_path and old_path.exists() else {}
        old_plans={p['scope_id']:p for p in (old.get('pipeline_analysis') or {}).get('ws_scopes',[])}
        for plan in (report.get('pipeline_analysis') or {}).get('ws_scopes',[]):
            state=plan['barrier_state']
            assert state['schema']=='ws-barrier-state/v1'
            events={e['event_id'] for e in plan['events']}
            flips={f['event_id'] for f in plan['barrier_flips']}
            streams={s['stream_id']:s for s in state['streams']['items']}
            for effect in state['normalization']['effects']:
                assert effect['event_id'] in events
            for stream in streams.values():
                assert all(e['event_id'] in events and e['counter'] is not None for e in stream['effects'])
            for generation in state['generations']['items']:
                assert all(s in streams and streams[s]['barrier']==generation['barrier'] for s in generation['streams'])
                if generation['requirements']:
                    assert generation['status']=='partial' and generation['plan_id'] not in flips
                else:
                    assert generation['status']=='complete'
                    assert (generation['plan_id'] in flips)==bool(generation['closed_generations']['count'])
                for requirement in state['normalization']['requirements']:
                    if requirement['storage']==generation['barrier'][0] and (
                            requirement['slot'] is None or requirement['slot']==generation['barrier'][1]):
                        assert generation['requirements']
            for relation in plan['protocol_relations']:
                assert relation['source'] in events|flips and relation['target'] in events|flips
            previous=old_plans.get(plan['scope_id'])
            compared=False
            if previous and previous['execution_status']=='complete':
                assert plan['execution_status']=='complete',case
                assert relation_signature(plan)==relation_signature(previous),case
                compared=True
            results.append(dict(case=case,status=plan['execution_status'],
                normalized_effects=len(state['normalization']['effects']),streams=len(streams),
                generations=len(state['generations']['items']),closed_flips=len(flips),
                baseline_complete_graph_unchanged=compared,
                diagnostics=sorted({code for _,code in plan['diagnostics']})))
    assert results,'no WS products found'
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scan-dir',type=Path,required=True)
    parser.add_argument('--baseline',type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.scan_dir,args.baseline),indent=2))


if __name__=='__main__':main()
