"""Rebase published P2 relation families without materializing loop instances.

Maps are explicit projection inputs, not inferred loop or barrier semantics.
Finite activation domains survive conversion; a constant distance alone is not
an unconditional backend Dependency.
"""
from dataclasses import dataclass
from fractions import Fraction

from ..scheduling_plan.ws_dependency.series import Series


@dataclass(frozen=True)
class CoordinateMap:
    axis_ref: str
    coordinate_system_id: str
    scale: Fraction = Fraction(1)
    offset: Fraction = Fraction(0)
    unit: str = 'logical_round'

    def __post_init__(self):
        if not self.axis_ref or not self.coordinate_system_id or not self.unit:
            raise ValueError('coordinate map requires an axis, system and unit')
        if self.unit == 'one_time_event':
            raise ValueError('one-time coordinates require OneTimeCoordinateMap')
        if isinstance(self.scale, float) or isinstance(self.offset, float):
            raise TypeError('coordinate maps require exact rational coefficients')
        object.__setattr__(self, 'scale', Fraction(self.scale))
        object.__setattr__(self, 'offset', Fraction(self.offset))
        if self.scale <= 0:
            raise ValueError('coordinate map must preserve axis order')


@dataclass(frozen=True)
class PhasedCoordinateMap(CoordinateMap):
    """Map a protocol generation to ``(logical round, within-round phase)``.

    Ordinary loop coordinates must land directly on the integer logical-round
    lattice.  A recurring barrier may have several generations per logical
    round; its affine image may therefore have a fixed fractional residue.  We
    retain that residue as an explicit phase instead of rounding it or treating
    it as another loop round.
    """


@dataclass(frozen=True)
class FiniteCoordinateMap(CoordinateMap):
    """Map a finite protocol generation without declaring it periodic.

    A closed preparation/drain protocol may contain several barrier
    generations even though it has no execution-loop axis.  Its generation
    numbers remain useful for pairing contributions and waits, but must never
    be interpreted as recurring logical rounds.
    """


@dataclass(frozen=True)
class OneTimeCoordinateMap:
    axis_ref: str
    coordinate: int

    def __post_init__(self):
        if not self.axis_ref or type(self.coordinate) is not int:
            raise ValueError('one-time map requires an axis and exact coordinate')


@dataclass(frozen=True)
class CoordinateDomain:
    source_axis: str | None
    coordinate_system_id: str | None
    unit: str
    coordinates: Series
    kind: str = 'recurrent'
    phase: tuple[int, int] = (0, 1)


@dataclass(frozen=True)
class ProjectedRelation:
    relation_ref: str
    source: str
    source_event: str
    target: str
    target_event: str
    source_domain: CoordinateDomain | None
    target_domain: CoordinateDomain | None
    kind: str  # periodic | point | boundary | degenerate | empty | unresolved
    distance: int | None
    reason: str
    issues: tuple = ()
    original_domains: tuple = ()  # (axis, Series), source then target
    provenance: tuple = ()  # source reasons; not the semantics of a composed edge


def rebase_domain(axis, values, maps):
    """Transform an arithmetic progression exactly, in constant space."""
    if axis is None:
        return CoordinateDomain(None, None, 'one_time_event', values, 'one_time'), ()
    mapping = maps.get(axis)
    if mapping is None:
        return None, ('coordinate_axis_not_mapped', axis)
    if mapping.axis_ref != axis:
        raise ValueError('coordinate map key disagrees with its source axis')
    if isinstance(mapping, OneTimeCoordinateMap):
        if values.count and (values.count != 1 or values.first != mapping.coordinate):
            return None, ('one_time_coordinate_mismatch', axis)
        return CoordinateDomain(axis, None, 'one_time_event', values, 'one_time'), ()
    first = mapping.scale * values.first + mapping.offset
    step = mapping.scale * values.step
    # An empty family has no observed lattice points. For a singleton the
    # progression stride is not observable and is canonically zero.
    phase = (0, 1)
    kind = 'finite' if isinstance(mapping, FiniteCoordinateMap) else 'recurrent'
    if isinstance(mapping, PhasedCoordinateMap):
        # A phase is meaningful only when it is constant for the whole affine
        # family.  Alternating residues require the P2 family to be split first;
        # silently materializing or rounding them would change dependency
        # distance semantics.
        if values.count > 1 and step.denominator != 1:
            return None, ('coordinate_phase_varies', axis)
        if values.count:
            floor = first.numerator // first.denominator
            residue = first - floor
            phase = (residue.numerator, residue.denominator)
            first = floor
    elif values.count and (first.denominator != 1 or
                           values.count > 1 and step.denominator != 1):
        return None, ('coordinate_not_on_integer_lattice', axis)
    if not values.count:
        transformed = Series(0, 0, 0)
    else:
        transformed = Series(int(first), int(step) if values.count > 1 else 0, values.count)
    return CoordinateDomain(axis, mapping.coordinate_system_id, mapping.unit,
                            transformed, kind=kind, phase=phase), ()


def project_relation(relation, maps, *, relation_ref, provenance=()):
    """Preserve a paired P2 family and expose its relative logical-round offset.

Signed distances are preserved. The backend checks causality of the complete
periodic graph; the sign of one edge alone is not an admission criterion.
"""
    source, a = rebase_domain(relation.source_loop, relation.source_coordinates, maps)
    target, b = rebase_domain(relation.target_loop, relation.target_coordinates, maps)
    issues = tuple(x for x in (a, b) if x)
    kind, distance = 'unresolved', None
    if relation.source_coordinates.count != relation.target_coordinates.count:
        issues += (('relation_coordinate_count_mismatch',),)
    if not issues:
        if not source.coordinates.count:
            kind = 'empty'
        elif source.kind in ('one_time', 'finite') or target.kind in ('one_time', 'finite'):
            kind = 'boundary'
        elif (source.coordinate_system_id, source.unit) != (target.coordinate_system_id, target.unit):
            issues += (('coordinate_system_mismatch',),)
        elif source.coordinates.count > 1 and (not source.coordinates.step or not target.coordinates.step):
            kind = 'degenerate'
        elif source.coordinates.step != target.coordinates.step:
            issues += (('relative_distance_varies',),)
        else:
            kind = 'periodic' if source.coordinates.count > 1 else 'point'
            distance = target.coordinates.first - source.coordinates.first
    return ProjectedRelation(relation_ref, relation.source, relation.source_event,
        relation.target, relation.target_event, source, target, kind, distance,
        relation.reason, issues,
        ((relation.source_loop, relation.source_coordinates),
         (relation.target_loop, relation.target_coordinates)), tuple(provenance))
