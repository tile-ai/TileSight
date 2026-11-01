"""Audit representative frozen P1/P2 protocol products, not report existence.

Run after a pipeline-analysis scan containing Conv1D and sliding Attention:
  python -m tools.validate_ws_protocol_wiring --scan-dir /path/to/scan
"""
import argparse
import json
from pathlib import Path


def load(root, case):
    report=json.loads((root/case/'report/report.json').read_text())
    prepared,=report['execution_structure']['ws_scopes']
    plan,=report['pipeline_analysis']['ws_scopes']
    assert not plan['diagnostics'], (case,plan['diagnostics'])
    return prepared,plan


def audit(root):
    s,p=load(root,'conv1d_kernel-explicit-f16')
    noinc,=[v['operation_ref'] for v in s['protocol_inputs'] if v['call_name'].endswith('ptx_cp_async_barrier_noinc')]
    event_ids={e['event_id'] for e in p['events'] if e['endpoint_ref']==noinc}
    actions=[a for a in p['protocol_actions'] if a['kind']=='async_arrival']
    assert {tuple(a['barrier'][1]) for a in actions}=={(0,),(1,),(2,)}
    assert all(a['arrival_weight']==128 for a in actions)
    flips={f['event_id']:f for f in p['barrier_flips']}
    deferred=[r for r in p['protocol_relations'] if r['reason']=='cp_async_deferred_arrival_completion']
    assert deferred and any(r['source'] not in event_ids and r['target'] in event_ids for r in deferred)
    ready=[r for r in p['protocol_relations'] if r['reason']=='arrival_contribution' and r['source'] in event_ids]
    assert {tuple(flips[r['target']]['slot']) for r in ready}=={(0,),(1,),(2,)}
    assert all(r['source_event']=='done' for r in ready)
    issue=[r for r in p['protocol_relations'] if r['reason']=='role_issue_next_round' and r['source'] in event_ids]
    assert issue and all(r['source_event']=='start' for r in issue)
    s,p=load(root,'attention-sliding-f16-s8192')
    incoming,=s['incoming_protocol_inputs']
    event,=[e for e in p['events'] if e['endpoint_ref']==incoming['operation_ref']]
    assert event['work_ownership']=='external_reference' and not event['loop_refs']
    transactions=[a for a in p['protocol_actions'] if a['event_id']==event['event_id'] and a['kind']=='transaction']
    arrivals=[a for a in p['protocol_actions'] if a['event_id']==event['event_id'] and a['kind']=='arrival']
    assert len(transactions)==len(arrivals)==1
    assert arrivals[0]['arrival_weight']==1 and arrivals[0]['coordinates']['count']==1
    flip,=[f for f in p['barrier_flips'] if f['slot']==[12]]
    sources=[r for r in p['protocol_relations'] if r['target']==flip['event_id']]
    assert {r['reason'] for r in sources}=={'arrival_contribution','transaction_completion'}
    assert all(r['source']==event['event_id'] and r['source_loop'] is None for r in sources)
    waits=[r for r in p['protocol_relations'] if r['source']==flip['event_id']]
    assert waits and all(r['target_coordinates']['first']==0 and r['target_coordinates']['count']==1 for r in waits)
    return {'conv1d':'three 128-thread deferred ready contributions; nonblocking issue',
            'sliding_attention':'one external Q transaction and elected arrival; generation 0 to first wait'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scan-dir',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(audit(args.scan_dir),indent=2))


if __name__=='__main__':
    main()
