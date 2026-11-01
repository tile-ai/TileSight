"""Independent finite oracle for the two fixed Persistent GQA fixtures.

Checks solved mbarrier generations and cross-task handoffs, without claiming
that unrelated named/CTA barriers or data guards are complete.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def values(series):
    return [series['first']+i*series['step'] for i in range(series['count'])]


def audit(root,case):
    source=json.loads((root/(case+'.json')).read_text())['persistent_normalization']['prepared_scope']
    plan=json.loads((root/(case+'-p2.json')).read_text())
    ops={o['instance_id']:o for o in source['operations']}
    events={e['event_id']:e for e in plan['events']}
    causal='noncausal' not in case
    counts=[1,64,2,63,3,62,4,61] if causal else [64]*8
    prefix=[sum(counts[:i]) for i in range(8)]
    # Bind fixture semantics through the source addressed calls, not registry order.
    storage_roles={}
    for role,name in enumerate(('k_empty','k_full','v_empty','v_full','q_full_1','q_full_2')):
        matching={address['storage_ref'] for protocol in source['protocol_inputs']
                  if ops[protocol['operation_ref']]['operation_expression']=='T.ptx_arrive_barrier('+name+'[0])'
                  for address in protocol['addresses']}
        assert len(matching)==1,(case,name,matching)
        storage_roles[next(iter(matching))]=role
    assert len(storage_roles)==6
    generations=[g for g in plan['barrier_state']['generations']['items'] if g['barrier'][2]=='mbarrier']
    assert len(generations)==6
    assert len({(g['barrier'][0],tuple(g['barrier'][1])) for g in generations})==6
    for g in generations:
        slot=storage_roles[g['barrier'][0]]
        assert g['barrier'][1]==[0]
        assert not g['requirements'] and g['closed_generations']['count']==(sum(counts) if slot<4 else 8)
    flips={(f['storage_ref'],tuple(f['slot'])):f['event_id'] for f in plan['barrier_flips'] if f['protocol']=='mbarrier'}
    graph=defaultdict(set)
    for relation in plan['protocol_relations']:
        if relation['reason'] not in ('arrival_contribution','transaction_completion','barrier_wait_completion'):continue
        a,b=relation['source_coordinates'],relation['target_coordinates']
        assert a['count']==b['count']
        graph[(relation['source'],relation['target'],relation['reason'])].update(zip(values(a),values(b)))
    arrivals=defaultdict(set);waits=[];checks=0
    for action in plan['protocol_actions']:
        if action['barrier'][2]!='mbarrier':continue
        slot=storage_roles[action['barrier'][0]]
        flip=flips[(action['barrier'][0],tuple(action['barrier'][1]))]
        op=ops[events[action['event_id']]['endpoint_ref']]
        bindings={b['variable']['expression']:b['actual_value'] for b in op['bindings']}
        task=bindings['w']*2+bindings['sub_idx'] if causal else bindings['w']
        assert action['coordinates']['count']==action['generations']['count']
        for coordinate,generation in zip(values(action['coordinates']),values(action['generations'])):
            if slot>=4:expected=task
            else:
                local=coordinate if slot<2 else coordinate-1 if action['loop_ref'] else counts[task]-1
                expected=prefix[task]+local-int(slot in (0,2) and action['kind']=='wait')
            assert generation==expected,(case,slot,task,action['kind'],coordinate,generation,expected)
            if action['phase'] is not None:
                assert action['phase']==generation%2
            if generation<0:
                assert any(s[0]==action['event_id'] and s[2]==coordinate for s in plan['initial_satisfactions'])
            elif action['kind']=='wait':
                assert (generation,coordinate) in graph[(flip,action['event_id'],'barrier_wait_completion')]
            else:
                reason='transaction_completion' if action['kind']=='transaction' else 'arrival_contribution'
                assert (coordinate,generation) in graph[(action['event_id'],flip,reason)]
            if action['kind']=='arrival':arrivals[(slot,generation)].add(task)
            if action['kind']=='wait':waits.append((slot,generation,task))
            checks+=1
    boundaries=set()
    for slot,generation,task in waits:
        if slot in (0,2) and task>0 and generation==prefix[task]-1:
            assert task-1 in arrivals[(slot,generation)]
            boundaries.add((slot,task))
    assert boundaries=={(slot,task) for slot in (0,2) for task in range(1,8)}
    return dict(mbarrier_numeric_checks=checks,cross_task_free_handoffs=len(boundaries),
                kv_generations=sum(counts),q_generations=8,
                remaining_diagnostics=len(plan['diagnostics']),status='mbarrier_oracle_passed')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir',type=Path,required=True)
    args=parser.parse_args()
    result={case:audit(args.report_dir,case) for case in (
        'unmapped-gqa-ws-persistent-noncausal-8192','unmapped-gqa-ws-persistent-causal-8192')}
    (args.report_dir/'generation-oracle.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
