"""Package-private structural projection consumed only by lowering internals.

This is not a public IR, is intentionally absent from the lowering codec, and
must never contain TileSight runtime objects or Timing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from tilesight_for_tilelang.contracts.core import Diagnostic
from tilesight_for_tilelang.contracts.work import (
    LoweringEvidence,
    MultiplicityLedger,
    PipelineReleaseRequirement,
)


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
    semantic_kind: str = "unknown"
    phase_role: str = "operation"
    operation_semantics: Literal["single", "guarded_equivalent"] = "single"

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
        _identifier("phase semantic_kind", self.semantic_kind)
        _identifier("phase role", self.phase_role)
        if self.operation_semantics not in {"single", "guarded_equivalent"}:
            raise ValueError("unknown phase operation semantics")
        if self.operation_semantics == "single" and len(self.operation_ids) != 1:
            raise ValueError("single-operation phase must own exactly one operation")
        if (
            self.operation_semantics == "guarded_equivalent"
            and len(self.operation_ids) < 2
        ):
            raise ValueError("guarded-equivalent phase requires alternatives")


@dataclass(frozen=True)
class BranchResolutionProjection:
    control_fact_id: str
    policy: Literal[
        "guarded_equivalent",
        "iteration_boundary",
        "actor_partition",
        "launch_predicate",
        "persistent_scheduler",
        "data_predicate",
        "non_executable",
        "unresolved",
    ]
    phase_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _identifier("branch control fact ID", self.control_fact_id)
        _unique("branch phase IDs", self.phase_ids)
        _unique("branch evidence IDs", self.evidence_ids, nonempty=True)


@dataclass(frozen=True)
class SlotFamilyProjection:
    family_id: str
    slot_buffer_fact_ids: tuple[str, ...]
    selector_control_fact_ids: tuple[str, ...]
    capacity: int
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _identifier("slot family ID", self.family_id)
        _unique("slot buffer fact IDs", self.slot_buffer_fact_ids, nonempty=True)
        _unique(
            "slot selector control fact IDs",
            self.selector_control_fact_ids,
            nonempty=True,
        )
        _unique("slot family evidence IDs", self.evidence_ids, nonempty=True)
        if type(self.capacity) is not int or self.capacity <= 1:
            raise ValueError("slot family capacity must exceed one")
        if len(self.slot_buffer_fact_ids) != self.capacity:
            raise ValueError("slot family members must exactly cover its capacity")


@dataclass(frozen=True)
class PersistentPartitionProjection:
    partition_id: str
    persistent_loop_ids: tuple[str, ...]
    sub_loop_ids: tuple[str, ...]
    iteration_loop_ids: tuple[str, ...]
    assignment_count: int
    sub_work_items_per_assignment: int
    work_class_values: tuple[int, ...]
    class_multiplicities: tuple[int, ...]
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _identifier("persistent partition ID", self.partition_id)
        for label, values in (
            ("persistent loops", self.persistent_loop_ids),
            ("persistent sub loops", self.sub_loop_ids),
            ("persistent iteration loops", self.iteration_loop_ids),
        ):
            _unique(label, values, nonempty=True)
        if type(self.assignment_count) is not int or self.assignment_count <= 0:
            raise ValueError("persistent assignment count must be positive")
        if (
            type(self.sub_work_items_per_assignment) is not int
            or self.sub_work_items_per_assignment <= 0
        ):
            raise ValueError("persistent sub-work multiplicity must be positive")
        if not self.work_class_values or len(self.work_class_values) != len(
            self.class_multiplicities
        ):
            raise ValueError("persistent work classes and multiplicities must align")
        if len(self.work_class_values) != len(set(self.work_class_values)):
            raise ValueError("persistent work class values must be unique")
        if any(
            type(item) is not int or item <= 0 for item in self.class_multiplicities
        ):
            raise ValueError("persistent class multiplicities must be positive")
        if sum(self.class_multiplicities) != (
            self.assignment_count * self.sub_work_items_per_assignment
        ):
            raise ValueError("persistent class multiplicities do not exhaust work")
        _unique("persistent partition evidence IDs", self.evidence_ids, nonempty=True)


@dataclass(frozen=True)
class RegionProjection:
    region_id: str
    kind: Literal["phase", "sequence", "loop", "periodic_loop", "branch", "native_root"]
    child_ids: tuple[str, ...]
    trip_count: int | None
    source_region_ids: tuple[str, ...]
    periodic_descriptor_id: str | None = None
    role: str = "structural"
    predicate: str | None = None
    evidence_ids: tuple[str, ...] = ()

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
        _identifier("region role", self.role)
        if self.predicate is not None:
            _identifier("region predicate", self.predicate)
        _unique("region evidence_ids", self.evidence_ids)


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
    release_phase_id: str | None
    evidence_ids: tuple[str, ...]
    slot_buffer_fact_ids: tuple[str, ...] = ()
    release_candidate_phase_ids: tuple[str, ...] = ()
    release_policy: Literal[
        "proved_last_consumer", "deferred_common_resource_order"
    ] = "proved_last_consumer"
    release_requirement: PipelineReleaseRequirement | None = None

    def __post_init__(self) -> None:
        for label, value in (
            ("pipeline_id", self.pipeline_id),
            ("pipeline buffer_fact_id", self.buffer_fact_id),
            ("pipeline acquire", self.acquire_phase_id),
        ):
            _identifier(label, value)
        if self.release_phase_id is not None:
            _identifier("pipeline release", self.release_phase_id)
        _unique(
            "pipeline release candidates",
            self.release_candidate_phase_ids,
            nonempty=True,
        )
        if self.release_phase_id is not None and self.release_candidate_phase_ids != (
            self.release_phase_id,
        ):
            raise ValueError(
                "proved pipeline release must be its sole release candidate"
            )
        if self.release_policy == "proved_last_consumer":
            if self.release_phase_id is None:
                raise ValueError("proved last-consumer policy requires one release")
            if self.release_requirement is not None:
                raise ValueError("proved release cannot carry a deferred requirement")
        elif self.release_policy == "deferred_common_resource_order":
            if (
                self.release_phase_id is not None
                or len(self.release_candidate_phase_ids) < 2
            ):
                raise ValueError(
                    "deferred release requires multiple unresolved-order candidates"
                )
            if self.release_requirement is None:
                raise ValueError("deferred release requires a resolution contract")
            if self.release_requirement.pipeline_id != self.pipeline_id:
                raise ValueError("release requirement targets another pipeline")
            if (
                self.release_requirement.candidate_phase_ids
                != self.release_candidate_phase_ids
            ):
                raise ValueError("release requirement candidate frontier disagrees")
        else:
            raise ValueError("unknown pipeline release policy")
        if type(self.capacity) is not int or self.capacity <= 0:
            raise ValueError("pipeline capacity must be positive")
        _unique("pipeline evidence_ids", self.evidence_ids, nonempty=True)
        _unique("pipeline slot_buffer_fact_ids", self.slot_buffer_fact_ids)
        if self.slot_buffer_fact_ids:
            if self.buffer_fact_id not in self.slot_buffer_fact_ids:
                raise ValueError(
                    "pipeline representative buffer must be one of its semantic slots"
                )
            if len(self.slot_buffer_fact_ids) > self.capacity:
                raise ValueError(
                    "semantic pipeline slots cannot exceed the logical capacity"
                )


@dataclass(frozen=True)
class PeriodicRegionDescriptor:
    descriptor_id: str
    region_id: str
    source_loop_ids: tuple[str, ...]
    class_predicate: str
    source_iteration_predicate: str
    phase_ids: tuple[str, ...]
    actor_roles: tuple[str, ...]
    fusion_evidence_ids: tuple[str, ...]
    boundary_evidence_ids: tuple[str, ...]
    iteration_semantics: int | str
    occurrence_multiplicity: int
    partition_evidence_ids: tuple[str, ...]
    tilesight_loop_name: str

    def __post_init__(self) -> None:
        for label, value in (
            ("periodic descriptor_id", self.descriptor_id),
            ("periodic region_id", self.region_id),
            ("periodic class_predicate", self.class_predicate),
            (
                "periodic source_iteration_predicate",
                self.source_iteration_predicate,
            ),
            ("periodic tilesight_loop_name", self.tilesight_loop_name),
        ):
            _identifier(label, value)
        _unique("periodic source_loop_ids", self.source_loop_ids, nonempty=True)
        _unique("periodic phase_ids", self.phase_ids, nonempty=True)
        _unique("periodic actor_roles", self.actor_roles, nonempty=True)
        _unique(
            "periodic fusion_evidence_ids",
            self.fusion_evidence_ids,
            nonempty=True,
        )
        _unique(
            "periodic boundary_evidence_ids",
            self.boundary_evidence_ids,
            nonempty=True,
        )
        _unique(
            "periodic partition_evidence_ids",
            self.partition_evidence_ids,
            nonempty=True,
        )
        if type(self.iteration_semantics) is int:
            if self.iteration_semantics <= 0:
                raise ValueError("periodic concrete iteration count must be positive")
        elif type(self.iteration_semantics) is str:
            _identifier("periodic iteration_semantics", self.iteration_semantics)
        else:
            raise TypeError("periodic iteration_semantics must be int or string")
        if (
            type(self.occurrence_multiplicity) is not int
            or self.occurrence_multiplicity <= 0
        ):
            raise ValueError("periodic occurrence multiplicity must be positive")


@dataclass(frozen=True)
class PersistentWorkUnitClassDescriptor:
    class_id: str
    class_index: int
    loop_range: int
    source_actor_loop_ids: tuple[str, ...]
    outer_assignment_multiplicity: int
    first_iteration_count: int
    steady_middle_count: int
    last_iteration_count: int
    drain_finalize_count: int
    first_region_id: str
    middle_region_id: str | None
    last_region_id: str | None
    finalize_region_id: str
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _identifier("persistent class_id", self.class_id)
        if type(self.class_index) is not int or self.class_index < 0:
            raise ValueError("persistent class_index must be non-negative")
        if type(self.loop_range) is not int or self.loop_range <= 0:
            raise ValueError("persistent loop_range must be positive")
        _unique(
            "persistent source_actor_loop_ids",
            self.source_actor_loop_ids,
            nonempty=True,
        )
        for label, value in (
            ("outer_assignment_multiplicity", self.outer_assignment_multiplicity),
            ("first_iteration_count", self.first_iteration_count),
            ("steady_middle_count", self.steady_middle_count),
            ("last_iteration_count", self.last_iteration_count),
            ("drain_finalize_count", self.drain_finalize_count),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"persistent {label} must be non-negative")
        if self.outer_assignment_multiplicity == 0:
            raise ValueError("persistent class must own at least one work item")
        if self.first_iteration_count != 1 or self.drain_finalize_count != 1:
            raise ValueError("persistent class requires one first and one finalize")
        expected_middle = max(self.loop_range - 2, 0)
        expected_last = 0 if self.loop_range == 1 else 1
        if self.steady_middle_count != expected_middle:
            raise ValueError("persistent middle count disagrees with loop_range")
        if self.last_iteration_count != expected_last:
            raise ValueError("persistent last count disagrees with loop_range")
        for label, value in (
            ("first_region_id", self.first_region_id),
            ("finalize_region_id", self.finalize_region_id),
        ):
            _identifier(label, value)
        if (self.middle_region_id is None) != (expected_middle == 0):
            raise ValueError("persistent middle region presence disagrees with count")
        if self.middle_region_id is not None:
            _identifier("middle_region_id", self.middle_region_id)
        if (self.last_region_id is None) != (expected_last == 0):
            raise ValueError("persistent last region presence disagrees with count")
        if self.last_region_id is not None:
            _identifier("last_region_id", self.last_region_id)
        _unique("persistent evidence_ids", self.evidence_ids, nonempty=True)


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
    periodic_descriptors: tuple[PeriodicRegionDescriptor, ...] = ()
    persistent_work_unit_classes: tuple[PersistentWorkUnitClassDescriptor, ...] = ()
    native_root_region_ids: tuple[str, ...] = ()
    branch_resolutions: tuple[BranchResolutionProjection, ...] = ()
    slot_families: tuple[SlotFamilyProjection, ...] = ()
    persistent_partitions: tuple[PersistentPartitionProjection, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()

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
            (
                "periodic descriptor IDs",
                tuple(item.descriptor_id for item in self.periodic_descriptors),
            ),
            (
                "persistent work-unit class IDs",
                tuple(item.class_id for item in self.persistent_work_unit_classes),
            ),
            ("native root region IDs", self.native_root_region_ids),
            (
                "branch resolution control IDs",
                tuple(item.control_fact_id for item in self.branch_resolutions),
            ),
            (
                "slot family IDs",
                tuple(item.family_id for item in self.slot_families),
            ),
            (
                "persistent partition IDs",
                tuple(item.partition_id for item in self.persistent_partitions),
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
            endpoints = {
                pipeline.acquire_phase_id,
                *pipeline.release_candidate_phase_ids,
                *((pipeline.release_phase_id,) if pipeline.release_phase_id else ()),
            }
            if endpoints - known_phases:
                raise ValueError(
                    "pipeline buffer references an unknown projected phase"
                )
        for descriptor in self.periodic_descriptors:
            if descriptor.region_id not in known_regions:
                raise ValueError("periodic descriptor references an unknown region")
            if set(descriptor.phase_ids) - known_phases:
                raise ValueError("periodic descriptor references an unknown phase")
        for item in self.persistent_work_unit_classes:
            referenced = {
                item.first_region_id,
                item.finalize_region_id,
                *((item.middle_region_id,) if item.middle_region_id else ()),
                *((item.last_region_id,) if item.last_region_id else ()),
            }
            if referenced - known_regions:
                raise ValueError(
                    "persistent work-unit class references an unknown region"
                )
        if set(self.native_root_region_ids) - known_regions:
            raise ValueError("native roots reference unknown projected regions")
        for item in self.branch_resolutions:
            if set(item.phase_ids) - known_phases:
                raise ValueError("branch resolution references an unknown phase")
        known_slot_families = {
            tuple(item.slot_buffer_fact_ids) for item in self.slot_families
        }
        for pipeline in self.pipeline_buffers:
            if (
                len(pipeline.slot_buffer_fact_ids) > 1
                and tuple(pipeline.slot_buffer_fact_ids) not in known_slot_families
            ):
                raise ValueError("multi-slot pipeline lacks a proved slot family")


__all__: list[str] = []
