"""S6.4 invocation-domain partition, before periodic template folding.

This product is projection evidence, not a second S7 input. Every endpoint is
kept in its source coordinate frame. Equal integer coordinates alone do not
prove role alignment, a periodic dependency, or equivalent slot templates.
"""
from collections import defaultdict
from ..facts import integer
from .series import lattice


def steady_interval(views, loops, lower, upper):
    """Select an exact constant-membership interval after dependency solving.

    This partitions source occurrences, not the source loops or protocol state.
    Slot variants are unioned first. Sparse/nonuniform families still need their
    existing projection proof and are never silently filled in.
    """
    families=defaultdict(list)
    for view in views.values():
        if view['loop_ref'] not in loops:continue
        token=(view['source_event_ref'],tuple(view['actor_cells']),view.get('internal_kind'),
               view['loop_ref'],tuple((i['loop_ref'],i['representative_index'])
                                     for i in view.get('inner_iterations',())))
        families[token].append(view['coordinates'])
    intervals=[];cuts={lower,upper}
    for rows in families.values():
        span=lattice(rows)
        if span is None or span['step']!=1:continue
        a=max(lower,span['first']);b=min(upper,span['first']+span['count'])
        if a<b:intervals.append((a,b));cuts.update((a,b))
    cuts=sorted(cuts)
    candidates=[(b-a,sum(x<=a and b<=y for x,y in intervals),-a,a,b)
                for a,b in zip(cuts,cuts[1:])]
    if not candidates:return dict(lower=lower,upper=upper)
    _,_,_,a,b=max(candidates)
    return dict(lower=a,upper=b)


def temporal_reachability(graph, loop_refs):
    """Conservative node reachability, used only to place finite-only strands.

    It never proves an occurrence dependency or eliminates an edge. Ignoring
    coordinates here can retain an ambiguous placement, but cannot erase a
    path tying a finite-only actor to a temporal actor.
    """
    forward, backward = defaultdict(set), defaultdict(set)
    for row in graph['relations']:
        a, b = row['source_domain_ref'], row['target_domain_ref']
        forward[a].add(b); backward[b].add(a)
    seeds = {ref for ref,v in graph['domains'].items() if v['loop_ref'] in loop_refs}
    def reachable(edges):
        seen = set(seeds); stack = list(seeds)
        while stack:
            for ref in edges[stack.pop()]:
                if ref not in seen:
                    seen.add(ref); stack.append(ref)
        return seen
    return reachable(forward), reachable(backward)


def clip(span, lower, upper):
    """Return a compact half-open interval slice of a positive-step AP."""
    first, step, count = (span[k] for k in ('first', 'step', 'count'))
    if step <= 0 or count <= 0:
        raise ValueError('occurrence span must have positive step and count')
    begin = max(0, (lower - first + step - 1) // step)
    end = min(count, (upper - first + step - 1) // step)
    if begin >= end:
        return None
    return dict(span, first=first + begin * step, count=end - begin)


def pair_slice(span, begin, end):
    return dict(span, first=span['first'] + begin * span['step'], count=end - begin)


def pair_ranks(pair, part):
    """Ranks of an endpoint lying in a partition of its occurrence domain.

    Parts are interval cuts of the original AP, never arbitrary residue
    subsets. Consequently rank intersections are intervals too. A constant
    endpoint broadcasts to all paired ranks, not one synthetic occurrence.
    """
    first, step, count = (pair[k] for k in ('first', 'step', 'count'))
    lo = part['first']
    hi = lo + (part['count'] - 1) * part['step']
    if step == 0:
        return (0, count) if lo <= first <= hi and (first-lo) % part['step'] == 0 else None
    begin = max(0, (lo - first + step - 1) // step)
    end = min(count, (hi - first) // step + 1)
    return (begin, end) if begin < end else None


def split_relation(row, source_parts, target_parts):
    """Partition paired ranks, without taking a Cartesian product of rounds."""
    a, b = row['source_coordinates'], row['target_coordinates']
    if a['count'] != b['count']:
        raise ValueError('paired endpoint counts differ')
    result = []
    for source in source_parts:
        left = pair_ranks(a, source['coordinates'])
        if left is None:
            continue
        for target in target_parts:
            right = pair_ranks(b, target['coordinates'])
            if right is None:
                continue
            begin, end = max(left[0], right[0]), min(left[1], right[1])
            if begin >= end:
                continue
            result.append(dict(source_partition=source['part'], target_partition=target['part'],
                source_coordinates=pair_slice(a, begin, end),
                target_coordinates=pair_slice(b, begin, end), pair_ranks=(begin, end)))
    return tuple(sorted(result, key=lambda r: r['pair_ranks']))


def analyze(prepared):
    graph = prepared.graph_analysis
    views = graph['domains']
    requirements = []

    def require(code, owner, **fields):
        row = dict(code=code, owner=owner, **fields)
        if row not in requirements:
            requirements.append(row)

    selection = prepared.loop_selection
    loops = selection.get('candidate_loop_refs', ())
    auxiliary = set(selection.get('auxiliary_loop_refs', ()))
    requirements.extend(selection.get('requirements', ()))
    if len(selection.get('components', ())) != 1:
        require('ws_projection_multiple_loop_components' if selection.get('components')
                else 'ws_projection_main_loop_group_unresolved', prepared.source_node_ref)
    bounds = {}
    for ref in loops:
        axis = prepared.loops[ref]['axis']
        lower = integer(axis['lower'].value) if axis else None
        extent = integer(axis['extent'].value) if axis else None
        if lower is None or extent is None or extent < 0 or axis.get('step', 1) != 1:
            require('ws_projection_axis_domain_unresolved', ref)
        else:
            bounds[ref] = dict(lower=lower, upper=lower+extent)

    # Multiple successive temporal sections owned by the same physical actor
    # need separate components. Do not silently align them as concurrent roles.
    for index, cell in enumerate(graph['actor_cells']):
        owned = {views[r]['loop_ref'] for r in cell['domain_refs'] if views[r]['loop_ref'] in loops}
        if len(owned) > 1:
            require('ws_projection_multiple_actor_sections', prepared.source_node_ref,
                    actor_cell=index, loop_refs=tuple(sorted(owned)))
    eligible = bool(bounds) and len(bounds) == len(loops) and not requirements
    core = None
    if eligible:
        lower = max(b['lower'] for b in bounds.values())
        upper = min(b['upper'] for b in bounds.values())
        if lower < upper:
            # This is a candidate intersection in source units. It does not
            # infer axis offsets from latency or declare protocol alignment.
            core = steady_interval(views, loops, lower, upper)
        else:
            require('ws_projection_no_common_source_interval', prepared.source_node_ref)

    by_cell = {}
    for ref, view in views.items():
        if view['loop_ref'] in loops:
            for cell in view['actor_cells']:
                by_cell.setdefault(cell, []).append(view['order'])

    after_temporal, before_temporal = temporal_reachability(graph, loops)

    partitions = {}
    for ref, view in views.items():
        span = view['coordinates']
        pieces = []
        if view['loop_ref'] in loops and core is not None:
            end = span['first'] + span['step'] * span['count']
            for part, lower, upper in (('prefix', span['first'], core['lower']),
                                       ('core', core['lower'], core['upper']),
                                       ('suffix', core['upper'], end)):
                if piece := clip(span, lower, upper):
                    pieces.append(dict(part=part, coordinates=piece))
        elif (view['loop_ref'] is None or view['loop_ref'] in auxiliary) and core is not None:
            locations = set()
            for cell in view['actor_cells']:
                orders = by_cell.get(cell, ())
                # A thread with no temporal body does not vote against the
                # placement established by participating temporal threads.
                if not orders:
                    continue
                locations.add('prefix' if view['order'] < min(orders)
                              else 'suffix' if view['order'] > max(orders)
                              else 'unclassified')
            basis = 'actor_section_order'
            if locations:
                part = next(iter(locations)) if len(locations) == 1 else 'unclassified'
            else:
                before, after = ref in before_temporal, ref in after_temporal
                part = 'unclassified' if before and after else 'suffix' if after else 'prefix'
                basis = 'finite_strand_dependency' if before or after else 'independent_finite_strand_serial_prefix'
            pieces.append(dict(part=part, coordinates=span, placement_basis=basis))
            if part == 'unclassified':
                require('ws_projection_finite_placement_unresolved', ref)
        else:
            pieces.append(dict(part='unclassified', coordinates=span))
        if sum(p['coordinates']['count'] for p in pieces) != span['count']:
            raise AssertionError('invocation partition lost or duplicated occurrences')
        partitions[ref] = tuple(pieces)

    # Pure auxiliary loops retain ordinary loop composition. Protocol-bearing
    # sections already belong to the scope-wide ledger/queue solve: reparsing
    # them in isolation loses their external commit/wait state. Their solved
    # finite occurrences must travel through the same boundary export.
    independent_sections = []
    for loop in sorted(auxiliary):
        refs = tuple(ref for ref,v in views.items() if v['loop_ref'] == loop)
        places = {p['part'] for ref in refs for p in partitions[ref]}
        part = next(iter(places)) if len(places) == 1 else 'unclassified'
        if refs and len(places) > 1:
            require('ws_projection_serial_section_placement_unresolved', loop)
        independent_sections.append(dict(loop_ref=loop,domain_refs=refs,part=part,
            axis=prepared.loops[loop]['axis'],structure_ref=loop,
            representation=('solved_finite_protocol' if prepared.loops[loop].get('protocol_event_refs')
                            else 'common_loop_selection'),main_loop_expansion=False))

    relations = []
    for index, row in enumerate(graph['relations']):
        pieces = split_relation(row, partitions[row['source_domain_ref']],
                                partitions[row['target_domain_ref']])
        cursor = 0
        for piece in pieces:
            begin, end = piece['pair_ranks']
            if begin != cursor:
                raise AssertionError('relation partition lost or duplicated paired ranks')
            cursor = end
            relations.append(dict(piece, relation_ref=index,
                source_domain_ref=row['source_domain_ref'], target_domain_ref=row['target_domain_ref'],
                source_event=row['source_event'], target_event=row['target_event'],
                scope='candidate_core' if piece['source_partition'] == piece['target_partition'] == 'core'
                      else 'finite_boundary',
                # Not a common-axis distance. Keep both source frames until
                # template/coordinate proofs have established that mapping.
                source_loop_ref=row['source_loop_ref'], target_loop_ref=row['target_loop_ref']))
        if cursor != row['source_coordinates']['count']:
            raise AssertionError('relation partition does not cover original pair domain')

    return dict(schema='frontend-ws-domain-partition/v1', source_bounds=bounds,
        candidate_core=core, core_selection='longest_proved_constant_membership_interval',
        domains=partitions, relations=tuple(relations),
        main_loop_refs=tuple(loops),independent_sections=tuple(independent_sections),
        requirements=requirements, status='partitioned_with_requirements' if requirements else 'partitioned',
        source_graph_ref=prepared.source_node_ref, main_loop_expansion=False,
        pending=('periodic_template_and_coordinate_proof', 'common_region_export'))
