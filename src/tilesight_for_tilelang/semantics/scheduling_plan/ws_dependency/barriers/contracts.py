"""Immutable protocol products; source work is referenced, never duplicated."""
from dataclasses import dataclass
from math import prod


@dataclass(frozen=True)
class Effect:
    occurrence: object
    kind: str
    key: tuple
    threshold: int
    phase: int | None = None
    rank: object = None
    contribution_weight: int | None = None
    requirements: tuple = ()

    @property
    def cell(self):
        p = self.occurrence.event.participants
        return p.frame, p.box.bounds

    @property
    def weight(self):
        return (self.contribution_weight if self.contribution_weight is not None
                else prod(hi-lo for lo,hi in self.cell[1]))


@dataclass(frozen=True)
class Requirement:
    source: str
    reason: str
    storage: str | None = None
    slot: tuple | None = None

    def affects(self, key):
        return self.storage == key[0] and (self.slot is None or self.slot == key[1])


@dataclass(frozen=True)
class Inventory:
    effects: tuple
    requirements: tuple


@dataclass(frozen=True)
class Stream:
    stream_id: str
    key: tuple
    cell: tuple
    channel: str
    effects: tuple
    requirements: tuple = ()


@dataclass(frozen=True)
class GenerationPlan:
    plan_id: str
    key: tuple
    threshold: int | None
    streams: tuple
    rule: str
    batch: int = 1
    arrivals: tuple = ()
    waits: tuple = ()
    transactions: tuple = ()
    requirements: tuple = ()
    closed_generations: object = None
    pending_effects: tuple = ()

    @property
    def actions(self):
        return self.arrivals+self.waits+self.transactions


@dataclass(frozen=True)
class BarrierResult:
    inventory: Inventory
    streams: tuple
    generations: tuple
    relations: tuple
    flips: tuple
    initial: tuple
    actions: tuple
    findings: tuple
