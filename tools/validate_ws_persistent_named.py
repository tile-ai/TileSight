"""Fixture oracle for named/CTA generations and the emitted dependency graph.

Uses source task bindings and closed-form fixture equations, not solver ranks.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from tools.validate_ws_persistent_generations import values


def audit(root, case):
    source=json.loads((root/(case+'.json')).read_text())['persistent_normalization']['prepared_scope']
    plan=json.loads((root/(case+'-p2.json')).read_text())
    assert not plan['diagnostics'], (case,plan['diagnostics'])
    ops={o['instance_id']:o for o in source['operations']}
    events={e['event_id']:e for e in plan['events']}
    causal='noncausal' not in case
    counts=[1,64,2,63,3,62,4,61] if causal else [64]*8
    prefix=[sum(counts[:i]) for i in range(8)]
    graph=defaultdict(set)
    for r in plan['protocol_relations']:
        if r['reason'] in ('arrival_contribution','barrier_wait_completion'):
            a,b=r['source_coordinates'],r['target_coordinates']
            assert a['count']==b['count']
            graph[r['source'],r['source_event'],r['target'],r['target_event'],r['reason']].update(zip(values(a),values(b)))
    named=[g for g in plan['barrier_state']['generations']['items'] if g['barrier'][2]=='named']
    assert {tuple(g['barrier'][1]) for g in named}=={(1,),(2,),(3,),(4,)}
    checks=0; tails=0
    for g in named:
        slot=g['barrier'][1][0]
        assert g['rule']=='ordered_named_certified' and not g['requirements']
        closed=sum(counts) if slot in (1,2) else 8
        assert tuple(g['closed_generations'][k] for k in ('first','step','count'))==(0,1,closed)
        assert g['threshold']==(256 if slot in (1,2) else 128)
        credits=defaultdict(int)
        for action in g['arrival_maps']:
            op=ops[events[action['event_id']]['endpoint_ref']]
            bindings={b['variable']['expression']:b['actual_value'] for b in op['bindings']}
            task=(bindings['w']*2+bindings['sub_idx'] if causal else bindings['w']) if 'w' in bindings else None
            sync=action['kind']=='arrive_wait'
            assert action['weight']==128
            assert action['coordinates']['count']==action['counter']['count']
            for coordinate,generation in zip(values(action['coordinates']),values(action['counter'])):
                if task is None:
                    assert slot==1 and not sync
                    expected=0
                elif slot in (3,4):
                    expected=task
                else:
                    expected=prefix[task]+coordinate+int(slot==1 and not sync)
                assert generation==expected,(case,slot,task,coordinate,generation,expected)
                credits[generation]+=action['weight']
                if generation<closed:
                    phase='start' if sync else 'done'
                    assert (coordinate,generation) in graph[action['event_id'],phase,g['plan_id'],'done','arrival_contribution']
                    if sync:
                        assert (generation,coordinate) in graph[g['plan_id'],'done',action['event_id'],'done','barrier_wait_completion']
                else:
                    assert slot==1 and not sync and generation==closed
                    assert (coordinate,generation) not in graph[action['event_id'],'done',g['plan_id'],'done','arrival_contribution']
                    tails+=1
                checks+=1
        assert all(credits[i]==g['threshold'] for i in range(closed))
        assert credits[closed]==(128 if slot==1 else 0)
        assert sum(e['coordinates']['count'] for e in g['pending_effects'])==(1 if slot==1 else 0)
    assert tails==1
    cta,=[g for g in plan['barrier_state']['generations']['items'] if g['barrier'][2]=='cta']
    assert cta['threshold']==384 and tuple(cta['closed_generations'][k] for k in ('first','step','count'))==(0,1,1)
    assert len(cta['arrival_maps'])==len(cta['wait_maps'])==3
    assert sum(e['weight'] for e in cta['arrival_maps'])==384
    for action in cta['arrival_maps']:
        assert action['work_ownership']=='external_reference' and action['weight']==128
        assert (0,0) in graph[action['event_id'],'start',cta['plan_id'],'done','arrival_contribution']
        assert (0,0) in graph[cta['plan_id'],'done',action['event_id'],'done','barrier_wait_completion']
    return dict(status='named_and_CTA_oracle_passed',named_numeric_checks=checks,
                unawaited_tail_credits=128,cta_participants=384,cta_shards=3)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir',type=Path,required=True)
    args=parser.parse_args()
    result={case:audit(args.report_dir,case) for case in (
        'unmapped-gqa-ws-persistent-noncausal-8192','unmapped-gqa-ws-persistent-causal-8192')}
    (args.report_dir/'named-oracle.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
