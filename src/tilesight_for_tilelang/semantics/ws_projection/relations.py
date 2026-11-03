"""Normalize published P2 relations as bounded affine pairs, without unrolling.

Each validity alternative retains its own guard correlation. Coordinate sets
may overlap; families denote a union of edges, never an additive edge count.
"""
from dataclasses import dataclass

from ..scheduling_plan.ws_dependency.contracts import MappedRelation
from ..scheduling_plan.ws_dependency.series import Series, equal_values, select


@dataclass(frozen=True)
class RelationFamily:
    relation_ref: str
    validity_index: int | None
    relation: MappedRelation
    provenance: tuple = ()  # (source relation ref, validity index, original reasons)


@dataclass(frozen=True)
class NormalizedRelations:
    families: tuple
    issues: tuple
    source_inventory: tuple
    initial_satisfactions: tuple


def intersection(a, b):
    """Set intersection of two finite progressions, including singleton maps."""
    if not a.count or not b.count:
        return None
    if a.step == 0 or a.count == 1:
        if (b.step == 0 and a.first == b.first or b.step > 0 and
                b.first <= a.first <= b.last and (a.first - b.first) % b.step == 0):
            return Series(a.first, 0, 1)
        return None
    if b.step == 0 or b.count == 1:
        return intersection(b, a)
    indices = equal_values(a, b)
    return select(a, indices[0]) if indices else None


def shifted(series, distance):
    return Series(series.first + distance, series.step, series.count)


def normalize_relations(plan):
    domains = {d.event_id: d for d in plan.event_domains}
    if len(domains) != len(plan.event_domains):
        raise ValueError('duplicate P2 event domain')
    families, issues, inventory = [], [], []

    def selected(identity, guard, axis, anchor):
        records = [domains.get(i) for i in (identity, guard)]
        errors = []
        for record in records:
            if record is None or record.status == 'unresolved':
                errors.append('occurrence_domain_unresolved')
            elif record.loop_ref != axis:
                errors.append('relation_axis_mismatch')
            elif record.status not in ('resolved', 'empty', 'inactive'):
                raise ValueError('unknown P2 domain status')
            elif record.status in ('empty', 'inactive') and record.coordinates:
                raise ValueError('empty P2 domain contains progressions')
        if errors:
            return (), tuple(dict.fromkeys(errors))
        values = tuple(dict.fromkeys(c for a in records[0].coordinates for b in records[1].coordinates
                                     if (c := intersection(a, b)) is not None))
        if anchor == 'each':
            return values, ()
        if anchor == 'once':
            if axis is not None or any(s.first != 0 or s.last != 0 for s in values):
                return (), ('invalid_once_domain',)
            return values, ()
        if anchor not in ('first_active', 'last_active'):
            return (), ('unknown_boundary_anchor',)
        if not values:
            return (), ()
        point = min(s.first for s in values) if anchor == 'first_active' else max(s.last for s in values)
        return (Series(point, 0, 1),), ()

    def guarded(edge, validity, ref, distance=0):
        inventory.append(ref)
        if not validity:
            issues.append((ref, None, 'relation_validity_missing'))
        for index, v in enumerate(validity):
            left, a = selected(edge.source, v.source_guard_ref, v.source_loop, v.source_anchor)
            right, b = selected(edge.target, v.target_guard_ref, v.target_loop, v.target_anchor)
            if a or b:
                issues.extend((ref, index, reason) for reason in dict.fromkeys(a+b))
                continue
            pairs = []
            if v.source_anchor == v.target_anchor == 'each':
                if v.source_loop != v.target_loop:
                    issues.append((ref, index, 'unaligned_recurrent_axes'))
                    continue
                for l in left:
                    for r in right:
                        common = intersection(l, shifted(r, -distance))
                        if common is not None:
                            pairs.append((common, shifted(common, distance)))
            else:
                if distance or v.source_anchor == 'each' or v.target_anchor == 'each':
                    issues.append((ref, index, 'unsupported_anchor_pair'))
                    continue
                pairs = [(l, r) for l in left for r in right]
            for l, r in dict.fromkeys(pairs):
                families.append(RelationFamily(ref, index, MappedRelation(
                    edge.source, edge.source_event, edge.target, edge.target_event,
                    v.source_loop, v.target_loop, l, r, ref.split(':')[0]),
                    ((ref, index, tuple(getattr(edge, 'reasons', ()))),)))

    for i, r in enumerate(plan.relations):
        guarded(r.edge, r.validity, 'ordinary:' + str(i), r.edge.distance)
    for i, r in enumerate(plan.boundaries):
        guarded(r, r.validity, 'boundary:' + str(i))
    for i, r in enumerate(plan.protocol_relations):
        ref = 'mapped:' + str(i)
        inventory.append(ref)
        if r.source_coordinates.count != r.target_coordinates.count:
            issues.append((ref, None, 'mapped_coordinate_count_mismatch'))
        else:
            families.append(RelationFamily(ref, None, r, ((ref, None, (r.reason,)),)))
    return NormalizedRelations(tuple(families), tuple(issues), tuple(inventory),
                               plan.initial_satisfactions)
