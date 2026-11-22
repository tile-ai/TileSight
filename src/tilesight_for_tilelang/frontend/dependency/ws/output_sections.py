"""Place independent loops beside the WS core, using common S6 composition.

Only finite boundary operations are serialized here. A section is an opaque
unit for inter-section order and retains its own loop/pipeline tree inside.
"""
from ..contracts import Region, Constraint
from heapq import heapify, heappop, heappush


def assemble_boundaries(prepared, finite, sections, boundary, compose_loop):
    graph = prepared.graph_analysis
    regions, sides, requirements = {}, {'prefix': [], 'suffix': []}, []
    for part in sides:
        source = finite.get(part)
        events = source.events if source else {}
        loops = {'section:' + s['loop_ref']: s for s in sections
                 if s['part'] == part and s['domain_refs']}
        order = {eid: min(graph['domains'][d['domain_ref']]['order']
                          for d in e.work_allocation['source_domains']) for eid, e in events.items()}
        order.update({ref: min(graph['domains'][d]['order'] for d in s['domain_refs'])
                      for ref, s in loops.items()})
        following = {ref: set() for ref in order}
        degree = dict.fromkeys(order, 0)
        for row in boundary:
            if row['source_partition'] != part or row['target_partition'] != part:
                continue
            a, b = row['source_event_ref'], row['target_event_ref']
            if a != b and b not in following[a]:
                following[a].add(b); degree[b] += 1
        ready = [(order[ref],ref) for ref in order if degree[ref] == 0]
        heapify(ready)
        sequence = []
        while ready:
            _,ref = heappop(ready)
            sequence.append(ref)
            for target in sorted(following[ref]):
                degree[target] -= 1
                if degree[target] == 0:
                    heappush(ready,(order[target],target))
        if len(sequence) != len(order):
            requirements.append(dict(code='ws_output_finite_order_unresolved', owner=prepared.source_node_ref))
            continue
        pending, chunk = [], 0
        def flush():
            nonlocal chunk
            if not pending:
                return
            rid = source.region_id + (('/chunk:' + str(chunk)) if chunk else '')
            r = Region(rid, 'segment', source.source_node_ref, 'finite_ws_boundary')
            r.events = {ref: events[ref] for ref in pending}
            r.execution_mode = 'sequence'
            r.constraints = tuple(Constraint(a, 'done', b, 'start', 0, ('finite_serial_boundary',))
                                  for a, b in zip(pending, pending[1:]))
            r.boundary = dict(completion_policy='all_retained_occurrences_complete', async_protocol=dict(actions=()))
            r.assumptions.append('finite_ws_boundary_serialized')
            r.status = 'completed'; regions[rid] = r
            sides[part].append(dict(kind='region', region_ref=rid))
            chunk += 1; pending.clear()
        for ref in sequence:
            if ref in loops:
                flush()
                emitted, tree = compose_loop(loops[ref]['loop_ref'])
                regions.update(emitted); sides[part].append(tree)
            else:
                pending.append(ref)
        flush()
    return regions, sides, requirements
