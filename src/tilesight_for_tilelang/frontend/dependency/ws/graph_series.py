"""Finite occurrence-domain operations; never expand temporal iterations."""
from .series import intersection, last
from .normalize import Pending


def subtract(source, cover, budget=256):
    hit=intersection(source,cover)
    if hit is None:return (source,)
    first=(hit['first']-source['first'])//source['step']
    stride=hit['step']//source['step'];end=(last(hit)-source['first'])//source['step']
    if stride>budget:raise Pending('ws_graph_domain_piece_budget')
    def piece(i,step,n):
        return dict(first=source['first']+i*source['step'],step=step*source['step'],count=n)
    result=[]
    if first:result.append(piece(0,1,first))
    for residue in range(1,min(stride,end-first+1)):
        i=first+residue
        result.append(piece(i,stride,(end-i)//stride+1))
    if end+1<source['count']:result.append(piece(end+1,1,source['count']-end-1))
    return tuple(result)


def coordinate(view, domain):
    return dict(domain,kind='iteration' if view['loop_ref'] else 'once',
                step=domain['step'] if view['loop_ref'] else 0)


def singleton(view, *, tail=False):
    domain=view['coordinates']
    return coordinate(view,dict(first=last(domain) if tail else domain['first'],step=1,count=1))
