"""Reconstructible C products. Backend projection is a separate operation."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Region:
    region_id: str
    kind: str
    children: tuple = ()  # (role, Region); group arm order is not execution order
    reference: str | None = None
    contexts: tuple = ()
    ordering: str = 'atomic'


@dataclass(frozen=True)
class Segment:
    segment_id: str
    chain_id: str
    item_ids: tuple
    instance_ids: tuple
    dependencies: tuple = ()


@dataclass(frozen=True)
class Placement:
    endpoint: str
    region_id: str
    chain_id: str
    item_id: str
    item_index: int
    kind: str  # operation | loop_boundary


@dataclass(frozen=True)
class RelationDisposition:
    edge: object
    disposition: str  # segment | sequence_covered | cross_region
    source_region: str
    target_region: str
    witness: tuple = ()  # chain, source item, target item, hard boundaries


@dataclass(frozen=True)
class ParticipantRecord:
    instance_id: str
    domain: object = field(repr=False, compare=False)
    source: str = 'p3_b'


@dataclass(frozen=True)
class CompositionPlan:
    layout: object = field(repr=False, compare=False)
    analysis: object = field(repr=False, compare=False)
    root: Region
    segments: object
    placements: object
    relations: tuple
    participants: tuple[ParticipantRecord, ...] = ()
    inactive_items: tuple = ()  # (chain, item, position, instances); no execution fence
    diagnostics: tuple = ()
    target_requirements: tuple = ()

    @property
    def input_identity(self):
        return self.layout.input_identity
