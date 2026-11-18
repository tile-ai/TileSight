"""Project solved WS occurrence facts into the common S6 Region contract.

No protocol solver, address comparison, workload query or main-loop expansion
is performed here. Template folding requires an exact, disjoint domain cover.
"""
from collections import defaultdict
from dataclasses import replace

from ...contracts import Fact
from ..contracts import Region, Constraint
from .series import lattice


def families(views, partitions, *, lower, upper, excluded=()):
    """Fold exclusive source variants; never merge simultaneous replicas."""
    groups = defaultdict(list)
    for ref, view in views.items():
        if ref in excluded:
            continue
        for part in partitions[ref]:
            if part['part'] == 'core':
                key = (view['source_event_ref'], tuple(view['actor_cells']),
                       view.get('internal_kind'), view['loop_ref'])
                groups[key].append((ref, part['coordinates']))
    result, requirements = [], []
    expected = dict(first=lower, step=1, count=upper-lower)
    def dense(rows):
        span = lattice([d for _, d in rows])
        return span == expected or (upper-lower == 1 and span is not None
                                    and span['first'] == lower and span['count'] == 1)
    for key, rows in groups.items():
        if dense(rows):
            result.append(tuple(rows))
            continue
        # A source instruction may execute repeatedly in an inner loop. Its
        # independent scheduling replicas are not mutually exclusive slots.
        copies = defaultdict(list)
        for ref, span in rows:
            view = views[ref]
            token = tuple((i['loop_ref'], i['representative_index'])
                          for i in view.get('inner_iterations', ()))
            copies[token].append((ref, span))
        if len(copies) > 1 and all(dense(copy) for copy in copies.values()):
            result.extend(tuple(copy) for copy in copies.values())
        else:
            requirements.append(dict(code='ws_output_template_domain_unresolved',
                                     owner=key[0], domain_refs=tuple(r for r, _ in rows)))
    return tuple(result), requirements


def constant_distance(source, target):
    """A paired source map, not an address offset or a hand-tuned window."""
    if source['count'] != target['count']:
        raise ValueError('paired occurrence counts differ')
    if source['count'] > 1 and source['step'] != target['step']:
        return None
    return target['first'] - source['first']


def cyclic_envelope(edges):
    """Detect directed cycles with nonpositive total iteration distance.

    A simple cycle has at most N edges; scaling distance by N+1 and
    subtracting one detects zero as well as negative distance cycles. This
    is a structural check on extrapolation, not a backend resource schedule.
    """
    nodes = {key[i] for key in edges for i in (0, 2)}
    potential = dict.fromkeys(nodes, 0)
    for _ in nodes:
        changed = False
        for a, _, b, _, distance in edges:
            value = potential[a] + distance * (len(nodes)+1) - 1
            if potential[b] > value:
                potential[b] = value
                changed = True
        if not changed:
            return False
    return bool(nodes)


def implied_same_round(key, edges):
    """A sparse direct edge may already be covered by a dense dependency path."""
    if key[4] != 0:
        return False
    following = defaultdict(set)
    for a, ae, b, be, distance in edges:
        if distance == 0:
            following[a, ae].add((b, be))
        following[a, 'start'].add((a, 'done'))
        following[b, 'start'].add((b, 'done'))
    target, pending, seen = (key[2], key[3]), [(key[0], key[1])], set()
    while pending:
        current = pending.pop()
        if current == target:
            return True
        if current not in seen:
            seen.add(current)
            pending.extend(following[current] - seen)
    return False


def export(prepared, *, module=None):
    """Return common Regions plus their placement; preserve failed facts locally."""
    controls = ()
    if module is not None and prepared.graph_analysis.get('events'):
        from .output_controls import project
        prepared, controls = project(module, prepared)
    graph, projection = prepared.graph_analysis, prepared.projection_analysis
    owner = prepared.source_node_ref
    requirements = list(projection.get('requirements', ()))
    for result in (prepared.protocol_analysis, prepared.queue_analysis,
                   prepared.named_analysis, prepared.memory_analysis, graph):
        requirements.extend(r for r in result.get('requirements', ()) if r not in requirements)
    core = projection.get('candidate_core')
    if core is None:
        requirements.append(dict(code='ws_output_core_domain_missing', owner=owner))
    if projection.get('serial_sections'):
        requirements.append(dict(code='ws_output_serial_sections_pending', owner=owner))
    if requirements:
        return {}, dict(kind='deferred_ws', source_node_ref=owner), requirements
    lo, hi = core['lower'], core['upper']
    groups, pending = families(graph['domains'], projection['domains'], lower=lo, upper=hi)
    requirements.extend(pending)
    regions, aliases, ledger = {}, {}, []
    axis = dict(axis_id='ws-axis:' + owner, kind='temporal_loop',
                lower=Fact.known(lo), extent=Fact.known(hi-lo), step=1)
    rid = 'dependency:ws:' + owner
    main = Region(rid, 'pipeline', owner, 'solved_ws', axis)
    for i, members in enumerate(groups):
        refs = tuple(r for r, _ in members)
        events = [graph['events'][r] for r in refs]
        first = events[0]
        if any((e.operation_ref, e.work_profile_refs) != (first.operation_ref, first.work_profile_refs)
               for e in events):
            requirements.append(dict(code='ws_output_template_identity_mismatch', owner=refs[0]))
            continue
        eid = rid + '/event:' + str(i)
        allocation = dict(first.work_allocation,
            source_domains=tuple(dict(domain_ref=r, axis_id=prepared.loops[graph['domains'][r]['loop_ref']]['axis']['axis_id'],
                                     coordinates=d, allocation=graph['events'][r].work_allocation)
                                 for r, d in members),
            normalization_count=hi-lo, quantity_view='per_region_round')
        allocation['normalized_axis_id'] = axis['axis_id']
        main.events[eid] = replace(first, event_id=eid, work_allocation=allocation)
        for ref in refs:
            aliases[ref, 'core'] = eid
        ledger.append(dict(event_ref=eid, source_domain_refs=refs, rule='disjoint_dense_source_family'))

    # Finite pre/post work is deliberately sequential. Its protocol state is
    # retained at the core boundary; it is never a recurring constraint.
    finite = {}
    for part in ('prefix', 'suffix'):
        r = Region(rid + '/' + part, 'segment', owner, 'finite_ws_boundary')
        selected = [(ref, p) for ref, pieces in projection['domains'].items()
                    for p in pieces if p['part'] == part]
        for i, (ref, p) in enumerate(sorted(selected, key=lambda row: graph['domains'][row[0]]['order'])):
            event = graph['events'][ref]
            eid = r.region_id + '/event:' + str(i)
            r.events[eid] = replace(event, event_id=eid, work_allocation=dict(event.work_allocation,
                source_domains=(dict(domain_ref=ref, axis_id=(prepared.loops[graph['domains'][ref]['loop_ref']]['axis']['axis_id']
                                                           if graph['domains'][ref]['loop_ref'] else None),
                                     coordinates=p['coordinates'], allocation=event.work_allocation),),
                normalization_count=1, quantity_view='finite_total'))
            aliases[ref, part] = eid
        if r.events:
            finite[part] = r
    edges, evidence, boundary = {}, defaultdict(list), []
    for piece in projection['relations']:
        original = graph['relations'][piece['relation_ref']]
        a = aliases.get((piece['source_domain_ref'], piece['source_partition']))
        b = aliases.get((piece['target_domain_ref'], piece['target_partition']))
        if a is None or b is None:
            requirements.append(dict(code='ws_output_relation_endpoint_missing', owner=owner,
                                     relation_ref=piece['relation_ref']))
            continue
        if (piece['scope'] != 'candidate_core' or set(original['reasons']) <=
                {'section_entry_issue', 'section_exit_issue'}):
            order = {'prefix': 0, 'core': 1, 'suffix': 2}
            if order[piece['source_partition']] > order[piece['target_partition']]:
                requirements.append(dict(code='ws_output_boundary_state_unresolved', owner=owner,
                    relation_ref=piece['relation_ref'], source_partition=piece['source_partition'],
                    target_partition=piece['target_partition'], reasons=original['reasons']))
            boundary.append(dict(piece, source_event_ref=a, target_event_ref=b))
            continue
        distance = constant_distance(piece['source_coordinates'], piece['target_coordinates'])
        if distance is None:
            requirements.append(dict(code='ws_output_distance_not_constant', owner=owner,
                                     relation_ref=piece['relation_ref'], relation=original))
            continue
        if a == b and distance == 0:
            # Distinct occurrences must not disappear through a bad alias.
            requirements.append(dict(code='ws_output_same_round_alias_dependency', owner=a,
                                     relation_ref=piece['relation_ref']))
            continue
        key = (a, original['source_event'], b, original['target_event'], distance)
        reasons, assumptions = edges.setdefault(key, (set(), set()))
        reasons.update(original['reasons']); assumptions.update(original['assumptions'])
        evidence[key].append(piece['source_coordinates'])
    # Event-family coverage does not prove edge coverage: opposite directions
    # on alternating slots must not become a same-round cycle after folding.
    # Reuse the predecessor's pure finite-domain arithmetic, not its parser.
    from ....semantics.ws_projection.template_relations import periodic_coverage
    from ....semantics.scheduling_plan.ws_dependency.series import Series
    # Some rounds require completion while others require issue order for the
    # same endpoints. Keep their common conservative event envelope, then
    # prove coverage of the combined evidence. Opposite directions and
    # different distances must remain separate.
    buckets = defaultdict(list)
    for key in edges:
        buckets[key[0], key[2], key[4]].append(key)
    merged, merged_evidence = {}, {}
    for (a, b, distance), keys in buckets.items():
        source_phase = 'done' if any(k[1] == 'done' for k in keys) else 'start'
        target_phase = 'start' if any(k[3] == 'start' for k in keys) else 'done'
        key = (a, source_phase, b, target_phase, distance)
        reasons = set().union(*(edges[k][0] for k in keys))
        assumptions = set().union(*(edges[k][1] for k in keys))
        if len(keys) > 1:
            assumptions.add('conservative_event_envelope')
        merged[key] = reasons, assumptions
        merged_evidence[key] = [d for k in keys for d in evidence[k]]
        ledger.append(dict(rule='event_envelope', input_endpoints=tuple(keys), endpoints=key))
    recurring, uncovered = {}, []
    for key, values in merged.items():
        distance = key[-1]
        lower, upper = max(lo, lo-distance), min(hi, hi-distance)
        status, detail = periodic_coverage(tuple(Series(d['first'], d['step'], d['count'])
                                                  for d in merged_evidence[key]), lower, max(0, upper-lower))
        if status in ('exact', 'exact_with_boundary'):
            recurring[key] = values
        elif status == 'extrapolated':
            reasons, assumptions = values
            assumptions.add('dense_interior_relation_extrapolated')
            recurring[key] = values
        else:
            uncovered.append(dict(code='ws_output_periodic_relation_coverage_unresolved', owner=owner,
                                  endpoints=key, coverage=detail, classification=status))
        ledger.append(dict(rule='periodic_relation_coverage', endpoints=key, coverage=detail, classification=status))
    for row in uncovered:
        if implied_same_round(row['endpoints'], recurring):
            ledger.append(dict(rule='covered_by_recurring_path', endpoints=row['endpoints']))
        else:
            requirements.append(row)
    main.constraints = tuple(Constraint(*k, tuple(sorted(v[0])), tuple(sorted(v[1])))
                             for k, v in recurring.items())
    if any('dense_interior_relation_extrapolated' in v[1] or 'conservative_event_envelope' in v[1]
           for v in recurring.values()) and cyclic_envelope(recurring):
        requirements.append(dict(code='ws_output_periodic_envelope_cycle', owner=owner))
    main.boundary = dict(projection_ledger=tuple(ledger), selector_projection=controls, finite_relations=tuple(boundary),
        entry=graph.get('boundary', {}).get('entry_domains', ()),
        exit=graph.get('boundary', {}).get('exit_obligations', ()),
        completion_policy='all_retained_occurrences_complete', async_protocol=dict(actions=()))
    for part, r in finite.items():
        # Serialize in a dependency-compatible order, not source order across
        # different actors. A wait's lexical location does not order its peer.
        successors = {eid: set() for eid in r.events}
        degree = dict.fromkeys(r.events, 0)
        for row in boundary:
            if row['source_partition'] != part or row['target_partition'] != part:
                continue
            a, b = row['source_event_ref'], row['target_event_ref']
            if a != b and b not in successors[a]:
                successors[a].add(b); degree[b] += 1
        ready = [eid for eid in r.events if degree[eid] == 0]
        ids = []
        while ready:
            eid = ready.pop(0); ids.append(eid)
            for target in sorted(successors[eid]):
                degree[target] -= 1
                if degree[target] == 0:
                    ready.append(target)
        if len(ids) != len(r.events):
            requirements.append(dict(code='ws_output_finite_order_unresolved', owner=r.region_id))
            continue
        r.events = {eid: r.events[eid] for eid in ids}
        r.execution_mode = 'sequence'
        r.constraints = tuple(Constraint(a, 'done', b, 'start', 0, ('finite_serial_boundary',))
                              for a, b in zip(ids, ids[1:]))
        r.boundary = dict(completion_policy='all_retained_occurrences_complete', async_protocol=dict(actions=()))
        r.assumptions.append('finite_ws_boundary_serialized')
    if requirements:
        return {}, dict(kind='deferred_ws', source_node_ref=owner), requirements
    for r in (*finite.values(), main):
        r.status = 'completed'; regions[r.region_id] = r
    items = [dict(kind='region', region_ref=finite['prefix'].region_id)] if 'prefix' in finite else []
    items.append(dict(kind='region', region_ref=rid))
    if 'suffix' in finite:
        items.append(dict(kind='region', region_ref=finite['suffix'].region_id))
    return regions, dict(kind='sequence', source_node_ref=owner, items=items), []
