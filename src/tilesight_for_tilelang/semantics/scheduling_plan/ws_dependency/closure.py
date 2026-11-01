"""Close physical-thread issue frontiers using original loop coordinates."""
from dataclasses import replace
from .domains import occurrences, DomainPending
from .series import successors
from .protocol_values import mapped
from .edges import issue_blocks


def close(closures,events,rounds):
    events={e.event_id:e for e in events}
    domains={}
    findings=[]
    edges=[]
    def domain(identity):
        if identity not in domains:
            domains[identity]=occurrences(events[identity],rounds)
        return domains[identity]
    for source,target,loop in dict.fromkeys(closures):
        try:
            for a in domain(source):
                for b in domain(target):
                    for matched in successors(a.coordinates,b.coordinates):
                        edges.append(mapped(a,b,matched,'role_issue_next_round',
                            'done' if issue_blocks(a.event) else 'start','start'))
        except DomainPending as exc:
            findings.append((loop,str(exc)))
    return tuple(dict.fromkeys(edges)),tuple(dict.fromkeys(findings))
