"""FIFO commit-group completion for explicit WGMMA, including wait depth.

Ranks count commits, not atom instructions. A wait retires the oldest groups
and leaves its requested number of newest groups outstanding. Finite prefix
and suffix events use the same accounting with their own source coordinates.
"""
from dataclasses import replace
from collections import defaultdict
from .domains import occurrences, affine_rank, DomainPending
from .series import Series, equal_values, select
from .protocol_values import scalar, mapped


def solve(scope, events, rounds):
    protocols={p.operation_ref:p for p in scope.protocol_inputs}
    order={e.event_id:i for i,e in enumerate(events)}
    cells=defaultdict(lambda: [[],[]])
    findings=[]
    for event in events:
        p=protocols.get(event.endpoint_ref)
        if p is None or event.disposition!='active':
            continue
        try:
            cell=(event.participants.frame,event.participants.box.bounds)
            if p.implicit_commits:
                if p.implicit_commits!=1:
                    raise DomainPending('WGMMA_commit_multiplicity_pending')
                occ=occurrences(event,rounds,(scalar(p,('arg:15',)),))
                cells[cell][0].extend(occ)
                for o in occ:
                    if o.values[0]>=0:
                        cells[cell][1].append((o,o.values[0],True))
            elif p.call_name.split('.')[-1]=='wait_wgmma':
                cells[cell][1].extend((o,o.values[0],False)
                    for o in occurrences(event,rounds,(scalar(p,('arg:0',)),)))
        except DomainPending as exc:
            findings.append((event.event_id,str(exc)))
    # A warp wait consumes its warpgroup's FIFO, not a separate warp queue.
    # Keep wait streams separate: four wait warps are not four commits.
    commit_cells = {cell: tuple(value[0]) for cell,value in cells.items() if value[0]}
    implicit_waits = {cell: tuple(w for w in value[1] if w[2])
                      for cell,value in cells.items() if value[0]}
    for cell, value in cells.items():
        if value[0] or not value[1]:
            continue
        frame, bounds = cell
        for (cf, cb), commits in commit_cells.items():
            if cf == frame and all(a <= x and y <= b for (a,b),(x,y) in zip(cb,bounds)):
                value[0].extend(commits)
                value[1].extend(implicit_waits[(cf,cb)])
    edges=[]
    for cell,(commits,waits) in cells.items():
        if not commits:
            if waits: findings.append((waits[0][0].event.event_id,'WGMMA_wait_without_prepared_commit'))
            continue
        try:
            groups=[(o,affine_rank(o,commits,order,rounds)) for o in commits]
            records=[]
            for o,depth,implicit in waits:
                if depth<0 or depth>7:
                    raise DomainPending('WGMMA_wait_depth_outside_supported_queue')
                wrank=affine_rank(o,[x for x,_,_ in waits],order,rounds)
                count=affine_rank(o,commits,order,rounds)
                frontier=replace(count,first=count.first+int(implicit)-depth-1)
                records.append((o,wrank,frontier))
            for o,wrank,frontier in records:
                chunks=[]
                if wrank.first==0:
                    chunks.append((Series(0,1,1),None))
                for previous,prank,pfrontier in records:
                    matched=equal_values(replace(wrank,first=wrank.first-1),prank)
                    if matched:
                        chunks.append((matched[0],select(pfrontier,matched[1])))
                for indices,previous_frontier in chunks:
                    current=select(frontier,indices)
                    width=current.first+1 if previous_frontier is None else current.first-previous_frontier.first
                    if (previous_frontier is not None and current.count>1 and current.step!=previous_frontier.step):
                        raise DomainPending('WGMMA_nonstationary_retirement_width')
                    if width<0 or width>8:
                        raise DomainPending('WGMMA_retirement_width_pending')
                    target=replace(o,coordinates=select(o.coordinates,indices))
                    for j in range(width):
                        wanted=replace(current,first=current.first-j)
                        covered=0
                        for source,rank in groups:
                            match=equal_values(rank,wanted)
                            if match:
                                covered+=match[0].count
                                if source.event.event_id==target.event.event_id:
                                    # An implicit wait belongs to the tile's
                                    # own completion, not a self dependency.
                                    continue
                                edges.append(mapped(source,target,match,'WGMMA_group_retirement'))
                        if covered!=wanted.count:
                            raise DomainPending('WGMMA_retirement_owner_missing')
        except DomainPending as exc:
            findings.append((str(cell),str(exc)))
    return tuple(dict.fromkeys(edges)),tuple(findings)
