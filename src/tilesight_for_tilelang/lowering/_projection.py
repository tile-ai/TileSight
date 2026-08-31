"""Package-private structural projection consumed only by lowering internals.

This is not a public IR, is intentionally absent from the lowering codec, and
must never contain TileSight runtime objects or Timing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .contracts import LoweringEvidence, MultiplicityLedger


def _unique(label: str, values: tuple[str, ...], *, nonempty: bool = False) -> None:
    if nonempty and not values:
        raise ValueError(f"{label} cannot be empty")
    if len(values) != len(set(values)):
        raise ValueError(f"{label} cannot contain duplicates")


def _identifier(label: str, value: str) -> None:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{label} must be a normalized non-empty string")


@dataclass(frozen=True)
class PhaseProjection:
    phase_id: str
    operation_ids: tuple[str, ...]
    region_id: str
    read_access_ids: tuple[str, ...]
    write_access_ids: tuple[str, ...]
    actor_hint_ids: tuple[str, ...]
    grouping_evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _identifier("phase_id", self.phase_id)
        _identifier("phase region_id", self.region_id)
        _unique("phase operation_ids", self.operation_ids, nonempty=True)
        _unique("phase read_access_ids", self.read_access_ids)
        _unique("phase write_access_ids", self.write_access_ids)
        _unique("phase actor_hint_ids", self.actor_hint_ids)
        _unique(
            "phase grouping_evidence_ids", self.grouping_evidence_ids, nonempty=True
        )


@dataclass(frozen=True)
class RegionProjection:
    region_id: str
    kind: Literal["phase", "sequence", "loop", "periodic_loop", "branch", "native_root"]
    child_ids: tuple[str, ...]
    trip_count: int | None
    source_region_ids: tuple[str, ...]
    periodic_descriptor_id: str | None = None

    def __post_init__(self) -> None:
        _identifier("region_id", self.region_id)
        if self.kind not in {
            "phase",
            "sequence",
            "loop",
            "periodic_loop",
            "branch",
            "native_root",
        }:
            raise ValueError(f"unknown region kind: {self.kind!r}")
        _unique("region child_ids", self.child_ids)
        _unique("region source_region_ids", self.source_region_ids, nonempty=True)
        if self.trip_count is not None and self.trip_count <= 0:
            raise ValueError("region trip_count must be positive")
        if self.periodic_descriptor_id is not None:
            _identifier("periodic descriptor ID", self.periodic_descriptor_id)


@dataclass(frozen=True)
class DependencyProjection:
    dependency_id: str
    source_phase_id: str
    source_event: Literal["start", "done"]
    target_phase_id: str
    target_event: Literal["start", "done"]
    kind: Literal["raw", "war", "waw", "control", "issue_order"]
    iteration_distance: int
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        for label, value in (
            ("dependency_id", self.dependency_id),
            ("dependency source", self.source_phase_id),
            ("dependency target", self.target_phase_id),
        ):
            _identifier(label, value)
        if self.kind not in {"raw", "war", "waw", "control", "issue_order"}:
            raise ValueError(f"unknown dependency kind: {self.kind!r}")
        if type(self.iteration_distance) is not int:
            raise TypeError("dependency iteration_distance must be an integer")
        if self.iteration_distance < 0:
            raise ValueError("dependency iteration_distance cannot be negative")
        _unique("dependency evidence_ids", self.evidence_ids, nonempty=True)


@dataclass(frozen=True)
class CarryProjection:
    carry_id: str
    state_id: str
    source_phase_id: str
    target_phase_id: str
    iteration_distance: int
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        for label, value in (
            ("carry_id", self.carry_id),
            ("carry state_id", self.state_id),
            ("carry source", self.source_phase_id),
            ("carry target", self.target_phase_id),
        ):
            _identifier(label, value)
        if type(self.iteration_distance) is not int or self.iteration_distance <= 0:
            raise ValueError("state carry iteration_distance must be positive")
        _unique("carry evidence_ids", self.evidence_ids, nonempty=True)


@dataclass(frozen=True)
class PipelineBufferProjection:
    pipeline_id: str
    buffer_fact_id: str
    capacity: int
    acquire_phase_id: str
    release_phase_id: str
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        for label, value in (
            ("pipeline_id", self.pipeline_id),
            ("pipeline buffer_fact_id", self.buffer_fact_id),
            ("pipeline acquire", self.acquire_phase_id),
            ("pipeline release", self.release_phase_id),
        ):
            _identifier(label, value)
        if type(self.capacity) is not int or self.capacity <= 0:
            raise ValueError("pipeline capacity must be positive")
        _unique("pipeline evidence_ids", self.evidence_ids, nonempty=True)


@dataclass(frozen=True)
class ResourceOrderHint:
    resource: str
    phase_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _identifier("resource hint resource", self.resource)
        _unique("resource hint phase_ids", self.phase_ids, nonempty=True)
        _unique("resource hint evidence_ids", self.evidence_ids, nonempty=True)


@dataclass(frozen=True)
class StructuralProjection:
    phases: tuple[PhaseProjection, ...]
    regions: tuple[RegionProjection, ...]
    dependencies: tuple[DependencyProjection, ...]
    carries: tuple[CarryProjection, ...]
    pipeline_buffers: tuple[PipelineBufferProjection, ...]
    resource_order_hints: tuple[ResourceOrderHint, ...]
    multiplicity: MultiplicityLedger
    evidence: LoweringEvidence
    status: Literal["complete", "partial", "unsupported", "failed"]

    @property
    def phase_ids(self) -> tuple[str, ...]:
        return tuple(item.phase_id for item in self.phases)

    @property
    def region_ids(self) -> tuple[str, ...]:
        return tuple(item.region_id for item in self.regions)

    def __post_init__(self) -> None:
        phase_ids = self.phase_ids
        region_ids = self.region_ids
        _unique("projection phase IDs", phase_ids, nonempty=True)
        _unique("projection region IDs", region_ids, nonempty=True)
        known_phases = set(phase_ids)
        known_regions = set(region_ids)
        if self.status not in {"complete", "partial", "unsupported", "failed"}:
            raise ValueError(f"unknown projection status: {self.status!r}")
        foreign_phase_regions = sorted(
            {phase.region_id for phase in self.phases} - known_regions
        )
        if foreign_phase_regions:
            raise ValueError(
                f"phases reference unknown projected regions: {foreign_phase_regions}"
            )
        known_children = known_phases | known_regions
        for region in self.regions:
            foreign_children = sorted(set(region.child_ids) - known_children)
            if foreign_children:
                raise ValueError(
                    f"region {region.region_id!r} has unknown children: {foreign_children}"
                )
        for label, values in (
            ("dependency IDs", tuple(item.dependency_id for item in self.dependencies)),
            ("carry IDs", tuple(item.carry_id for item in self.carries)),
            ("pipeline IDs", tuple(item.pipeline_id for item in self.pipeline_buffers)),
            (
                "resource-order hint resources",
                tuple(item.resource for item in self.resource_order_hints),
            ),
        ):
            _unique(label, values)
        for dependency in self.dependencies:
            if {dependency.source_phase_id, dependency.target_phase_id} - known_phases:
                raise ValueError("dependency references an unknown projected phase")
        for carry in self.carries:
            if {carry.source_phase_id, carry.target_phase_id} - known_phases:
                raise ValueError("carry references an unknown projected phase")
        for pipeline in self.pipeline_buffers:
            if {pipeline.acquire_phase_id, pipeline.release_phase_id} - known_phases:
                raise ValueError(
                    "pipeline buffer references an unknown projected phase"
                )


__all__: list[str] = []
