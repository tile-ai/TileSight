"""Neutral numeric and operand records shared across staged products."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Launch:
    name: str
    grid: tuple
    threads: int
    shared_bytes: int | None = None

@dataclass(frozen=True)
class Quantity:
    metric: str
    unit: str
    value: float | None
    basis: str
    storage: str | None = None
    buffer: str | None = None


@dataclass(frozen=True)
class Access:
    buffer: str
    storage: str
    mode: str
    dtype: str
    shape: tuple
    offsets: tuple
    extents: tuple
    strides: tuple = ()
    projection: tuple | None = None
    element_bytes: float | None = None
    issues: tuple = ()
    element_offset: str = '0'
    view_ref: str | None = None
    cache_identity: str | None = None
    assumptions: tuple = ()


@dataclass(frozen=True)
class Operation:
    instance_id: str
    source_id: str
    actor: str
    family: str
    name: str
    dtype: str
    quantities: tuple[Quantity, ...] = ()
    accesses: tuple[Access, ...] = ()
    multiplicity: tuple = (1, 1)  # provenance ONLY; already in quantities
    attributes: tuple = ()
    disposition: str = 'costed'
    issues: tuple = ()


@dataclass(frozen=True)
class Dependency:
    source: str
    source_event: str
    target: str
    target_event: str
    distance: int


@dataclass(frozen=True)
class Pipeline:
    pipeline_id: str
    operations: tuple[str, ...]
    dependencies: tuple[Dependency, ...]
    stages: int | None = None
    serial: bool = False


