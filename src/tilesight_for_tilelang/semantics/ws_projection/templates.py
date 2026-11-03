"""Symbolic WS template candidates; no per-round instances or backend edges.

Source-coordinate alignment is an explicit input. Grouping records provenance
and domain coverage only; it does not certify operation equivalence or erase
boundary/conditional relations.
"""
from collections import defaultdict
from dataclasses import dataclass
from .coordinates import (FiniteCoordinateMap, PhasedCoordinateMap,
                          OneTimeCoordinateMap, project_relation)
from .generation_coordinates import resolve_generation_coordinates
from ..scheduling_plan.ws_dependency.series import equal_values


@dataclass(frozen=True)
class FamilyMember:
    event_ref: str
    endpoint_ref: str
    loop_ref: str | None
    coordinates: tuple
    status: str
    participation_fraction: tuple | None
    issues: tuple = ()
    assumptions: tuple = ()


@dataclass(frozen=True)
class EventFamily:
    family_id: str
    source_work_ref: str
    role_ref: str | None
    loop_ref: str | None
    partition_kind: str
    participants: tuple
    work_ownership: str
    members: tuple
    dense_domain: bool
    coverage_issues: tuple
    equivalence_status: str = 'not_checked'


@dataclass(frozen=True)
class GenerationAnchor:
    axis_ref: str
    relation_ref: str
    source_event: str
    mapping: object


@dataclass(frozen=True)
class TemplateCandidate:
    scope_id: str
    alignment_basis: str
    loop_bounds: tuple
    coordinate_maps: tuple
    generation_anchors: tuple
    generation_resolutions: tuple
    families: tuple
    projected_relations: tuple
    guarded_relations: tuple
    boundary_relations: tuple
    initial_satisfactions: tuple
    barrier_flips: tuple
    inventory: tuple
    issues: tuple
    upstream: tuple = ()
    backend_status: str = 'not_projected'


def integer(value):
    if type(value) is int:
        return value
    # Consume an already resolved scalar; do not invoke the expression parser.
    if type(getattr(value, 'value', None)) is int:
        return value.value
    return None


def overlap(a, b):
    if not a.count or not b.count:
        return False
    if a.step == 0 or a.count == 1:
        return contains(b, a.first)
    if b.step == 0 or b.count == 1:
        return contains(a, b.first)
    return equal_values(a, b) is not None


def contains(series, point):
    if not series.count:
        return False
    return point == series.first if series.step == 0 else (
        series.first <= point <= series.last and (point - series.first) % series.step == 0)


def domain_coverage(series, minimum, extent):
    """Exact interval cover using finite progression intersections, not samples."""
    if type(minimum) is not int or type(extent) is not int or extent < 0:
        return False, ('loop_bounds_unresolved',)
    values = tuple(s for s in series if s.count)
    issues = []
    if any(s.step == 0 and s.count > 1 for s in values):
        issues.append('domain_repeats_coordinate')
    if any(s.first < minimum or s.last >= minimum + extent for s in values):
        issues.append('domain_outside_loop')
    if any(overlap(a, b) for i, a in enumerate(values) for b in values[i+1:]):
        issues.append('member_domains_overlap')
    if sum(s.count for s in values) != extent:
        issues.append('domain_count_differs_from_loop')
    return not issues, tuple(issues)


def build_candidate(plan, loop_maps, *, alignment_basis):
    """Register families and convert protocol coordinates under explicit maps."""
    if not alignment_basis:
        raise ValueError('template candidate requires an explicit alignment basis')
    rounds = {r.loop_ref: r for r in plan.rounds}
    maps = dict(loop_maps)
    if maps.keys() - rounds.keys() or any(key != m.axis_ref for key, m in maps.items()):
        raise ValueError('candidate loop mapping does not reference a P2 round axis')
    events = {e.event_id: e for e in plan.events}
    domains = {d.event_id: d for d in plan.event_domains}
    if len(events) != len(plan.events) or len(domains) != len(plan.event_domains) or domains.keys() - events.keys():
        raise ValueError('candidate event inventory has duplicate or foreign domains')
    groups = defaultdict(list)
    issues = []
    for r in plan.rounds:
        if r.activation != 'inactive' and integer(r.extent) != 0 and r.loop_ref not in maps:
            issues.append((r.loop_ref, 'loop_coordinate_map_missing'))
    for event in plan.events:
        d = domains.get(event.event_id)
        if d is None:
            issues.append((event.event_id, 'event_domain_missing'))
        axis = d.loop_ref if d else None
        p = event.participants
        participants = (tuple(p.frame), tuple(p.box.bounds)) if p is not None and p.box is not None else ()
        # One-time sites remain distinct even if they share source provenance.
        unique_once = event.event_id if axis is None else None
        key = (event.source.source_work_ref, event.role_ref, axis,
               event.partition_kind, participants, event.source.work_ownership, unique_once)
        member = FamilyMember(event.event_id, event.endpoint_ref, axis,
            d.coordinates if d else (), d.status if d else 'unresolved', event.participation_fraction,
            d.issues if d else ('event_domain_missing',), d.assumptions if d else ())
        groups[key].append(member)
    families = []
    for key, members in groups.items():
        source, role, axis, kind, participants, ownership, _ = key
        if axis is None:
            dense, coverage = False, ()
        elif axis not in rounds:
            dense, coverage = False, ('event_loop_not_registered',)
        elif any(m.status == 'unresolved' for m in members):
            dense, coverage = False, ('member_domain_unresolved',)
        else:
            r = rounds[axis]
            dense, coverage = domain_coverage(tuple(s for m in members for s in m.coordinates),
                                              integer(r.minimum), integer(r.extent))
        families.append(EventFamily(plan.scope_id + ':family:' + str(len(families)),
            source, role, axis, kind, participants, ownership, tuple(members), dense, coverage))

    generation_result = resolve_generation_coordinates(plan, maps, domains)
    maps = {m.axis_ref: m for m in generation_result.maps}
    anchors = []
    relations = tuple(plan.protocol_relations)
    for resolution in generation_result.resolutions:
        if not isinstance(resolution.mapping, PhasedCoordinateMap):
            continue
        index = int(resolution.relation_refs[0].split(':')[-1])
        relation = relations[index]
        source = (relation.source if relation.source_loop in loop_maps
                  else relation.target)
        anchors.append(GenerationAnchor(resolution.axis_ref,
            resolution.relation_refs[0], source, resolution.mapping))
    issues.extend(generation_result.issues)
    projected = tuple(project_relation(r, maps, relation_ref='mapped:' + str(i))
                      for i, r in enumerate(plan.protocol_relations))
    inventory = tuple((event, family.family_id) for family in families for event in
                      (m.event_ref for m in family.members))
    assert len(inventory) == len(plan.events) and {e for e, _ in inventory} == events.keys()
    return TemplateCandidate(plan.scope_id, alignment_basis,
        tuple((r.loop_ref, integer(r.minimum), integer(r.extent), r.activation) for r in plan.rounds),
        tuple(maps.values()), tuple(anchors), generation_result.resolutions,
        tuple(families), projected,
        plan.relations, plan.boundaries, plan.initial_satisfactions, plan.flips,
        inventory, tuple(issues),
        (('P2_diagnostics', getattr(plan, 'diagnostics', ())),
         ('P1_diagnostics', getattr(getattr(plan, 'prepared', None), 'diagnostics', ())),
         ('P2_readiness', getattr(plan, 'backend_readiness', 'not_reported')),
         ('P2_assumptions', getattr(plan, 'assumptions', ()))))


def candidate_report(candidate):
    from collections import Counter
    from ...progress import fact
    def mapping(m):
        if isinstance(m, OneTimeCoordinateMap):
            return dict(axis_ref=m.axis_ref, kind='one_time', coordinate=m.coordinate)
        return dict(axis_ref=m.axis_ref,
            kind=('phased' if isinstance(m, PhasedCoordinateMap) else
                  'finite' if isinstance(m, FiniteCoordinateMap) else 'ordinary'),
            coordinate_system_id=m.coordinate_system_id, unit=m.unit,
            scale=(m.scale.numerator, m.scale.denominator), offset=(m.offset.numerator, m.offset.denominator))
    return fact(dict(schema='tilesight-ws-template-candidate/v1', scope_id=candidate.scope_id,
        summary=dict(candidate_construction='completed', backend_status=candidate.backend_status,
            family_count=len(candidate.families), source_event_count=len(candidate.inventory),
            dense_domain_families=sum(f.dense_domain for f in candidate.families),
            one_time_families=sum(f.loop_ref is None for f in candidate.families),
            generation_coordinate_classes=dict(Counter(
                r.classification for r in candidate.generation_resolutions)),
            generation_coordinate_issues=dict(Counter(
                r.issue for r in candidate.generation_resolutions if r.issue)),
            generation_affected_relations=sum(
                r.affected_relation_count for r in candidate.generation_resolutions if r.issue),
            relation_kinds=dict(Counter(r.kind for r in candidate.projected_relations)),
            relation_issues=dict(Counter(x[0] for r in candidate.projected_relations for x in r.issues)),
            source_guarded_relations=len(candidate.guarded_relations),
            source_boundary_relations=len(candidate.boundary_relations)),
        alignment_basis=candidate.alignment_basis, loop_bounds=candidate.loop_bounds,
        coordinate_maps=[mapping(m) for m in candidate.coordinate_maps],
        generation_anchors=[dict(axis_ref=a.axis_ref, relation_ref=a.relation_ref,
            source_event=a.source_event, mapping=mapping(a.mapping)) for a in candidate.generation_anchors],
        generation_resolutions=[dict(axis_ref=r.axis_ref, classification=r.classification,
            mapping=None if r.mapping is None else mapping(r.mapping),
            relation_refs=r.relation_refs, affected_relation_count=r.affected_relation_count,
            issue=r.issue) for r in candidate.generation_resolutions],
        families=candidate.families, projected_relations=candidate.projected_relations,
        guarded_relations=candidate.guarded_relations, boundary_relations=candidate.boundary_relations,
        initial_satisfactions=candidate.initial_satisfactions, barrier_flips=candidate.barrier_flips,
        event_family_map=candidate.inventory, issues=candidate.issues, upstream=candidate.upstream))
