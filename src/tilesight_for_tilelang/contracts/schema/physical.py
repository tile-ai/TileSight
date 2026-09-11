"""Canonical contracts schema physical definitions."""
from __future__ import annotations

from dataclasses import dataclass
from dataclasses import fields
from itertools import pairwise
from math import isfinite
from tilesight_for_tilelang.contracts.core import Diagnostic
from tilesight_for_tilelang.contracts.core import FactSource
from tilesight_for_tilelang.contracts.schema.common import CoverageState
from tilesight_for_tilelang.contracts.schema.common import PhysicalTransportKind
from tilesight_for_tilelang.contracts.schema.common import _deep_immutable
from tilesight_for_tilelang.contracts.schema.common import _duplicate_ids
from tilesight_for_tilelang.contracts.schema.common import _require_choice
from tilesight_for_tilelang.contracts.schema.common import _require_instance_tuple
from typing import Literal


BindingKind = Literal["exact", "split", "fused", "candidate", "unknown"]


BindingScope = Literal["action", "access", "control", "actor", "region"]


PhysicalInstructionKind = Literal[
    "tensor_core",
    "cuda_core",
    "sfu",
    "load_store",
    "tma",
    "shared_memory",
    "tensor_memory",
]


PhysicalControlKind = Literal[
    "barrier", "commit", "wait", "fence", "branch", "loop", "sync", "token"
]


PhysicalThreadKind = Literal[
    "cta",
    "warpgroup",
    "warp",
    "thread",
    "cluster",
    "producer_warpgroup",
    "consumer_warpgroup",
]


PhysicalTransportDirection = Literal[
    "global_to_shared",
    "shared_to_register",
    "register_to_shared",
    "shared_to_global",
    "global_to_register",
    "register_to_global",
    "shared_to_shared",
    "unknown",
]


PhysicalReductionTopology = Literal[
    "warp_shuffle", "cta_allreduce", "shared_tree", "multi_stage", "unknown"
]


PhysicalMemoryScope = Literal[
    "global",
    "shared",
    "cluster_shared",
    "local",
    "register",
    "tensor_memory",
    "constant",
]


PhysicalRegisterPolicy = Literal[
    "fixed", "setmaxnreg", "compiler_allocated", "dynamic", "launch_bound"
]


PhysicalLimitingResource = Literal[
    "registers",
    "shared_memory",
    "blocks",
    "warps",
    "threads",
    "cluster",
    "launch_bounds",
    "unknown",
]


@dataclass(frozen=True)
class PhysicalCheckpoint:
    id: str
    source: FactSource
    covered_semantic_region_ids: tuple[str, ...] = ()
    uncovered_semantic_region_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class PhysicalOccurrenceCoverage:
    """Auditable partition of executable occurrences seen at one checkpoint."""

    id: str
    checkpoint_id: str
    census_digest: str
    observed_executable_occurrences: int
    observed_signature_counts: tuple[tuple[str, int], ...]
    evidence_occurrence_counts: tuple[tuple[str, int], ...]
    source: FactSource

    def __post_init__(self) -> None:
        if not self.census_digest or self.census_digest.strip() != self.census_digest:
            raise ValueError("physical occurrence census digest must be normalized")
        if (
            type(self.observed_executable_occurrences) is not int
            or self.observed_executable_occurrences < 0
        ):
            raise ValueError(
                "physical occurrence count must be an exact non-negative integer"
            )
        evidence_ids = tuple(item[0] for item in self.evidence_occurrence_counts)
        if _duplicate_ids(evidence_ids):
            raise ValueError("physical occurrence evidence ids must be unique")
        if any(
            type(evidence_id) is not str
            or not evidence_id
            or evidence_id.strip() != evidence_id
            or type(count) is not int
            or count <= 0
            for evidence_id, count in self.evidence_occurrence_counts
        ):
            raise ValueError(
                "physical occurrence ledger entries require normalized ids and "
                "positive exact counts"
            )
        signatures = tuple(item[0] for item in self.observed_signature_counts)
        if _duplicate_ids(signatures) or any(
            type(signature) is not str
            or not signature
            or signature.strip() != signature
            or type(count) is not int
            or count <= 0
            for signature, count in self.observed_signature_counts
        ):
            raise ValueError(
                "physical occurrence signatures require unique normalized names "
                "and positive exact counts"
            )


@dataclass(frozen=True)
class PhysicalCompiledKernelEvidence:
    id: str
    kernel_name: str
    binary_identity: str | None
    source: FactSource
    source_identity: str | None = None
    compiled_artifact_identity: str | None = None

    def __post_init__(self) -> None:
        for label, value in (
            ("source_identity", self.source_identity),
            ("binary_identity", self.binary_identity),
            ("compiled_artifact_identity", self.compiled_artifact_identity),
        ):
            if value is not None and (
                type(value) is not str or not value or value.strip() != value
            ):
                raise ValueError(
                    f"compiled kernel {label} must be an exact normalized string"
                )


@dataclass(frozen=True)
class PhysicalLaunchEvidence:
    id: str
    compiled_kernel_id: str
    grid: tuple[int | str, int | str, int | str]
    block: tuple[int | str, int | str, int | str]
    cluster: tuple[int | str, int | str, int | str] | None
    dynamic_smem_bytes: int | str | None
    source: FactSource


@dataclass(frozen=True)
class PhysicalInstructionGroup:
    id: str
    compiled_kernel_id: str
    kind: PhysicalInstructionKind
    instruction_fingerprints: tuple[str, ...]
    source: FactSource

    def __post_init__(self) -> None:
        _require_choice(
            "physical instruction kind",
            self.kind,
            {
                "tensor_core",
                "cuda_core",
                "sfu",
                "load_store",
                "tma",
                "shared_memory",
                "tensor_memory",
            },
        )
        if not self.instruction_fingerprints:
            raise ValueError("physical instruction group requires fingerprints")


@dataclass(frozen=True)
class PhysicalControlGroup:
    id: str
    compiled_kernel_id: str
    kind: PhysicalControlKind
    paired_group_ids: tuple[str, ...]
    source: FactSource

    def __post_init__(self) -> None:
        _require_choice(
            "physical control kind",
            self.kind,
            {"barrier", "commit", "wait", "fence", "branch", "loop", "sync", "token"},
        )


@dataclass(frozen=True)
class PhysicalThreadGroup:
    id: str
    compiled_kernel_id: str
    kind: PhysicalThreadKind
    thread_ranges: tuple[tuple[int, int], ...]
    source: FactSource

    def __post_init__(self) -> None:
        _require_choice(
            "physical thread kind",
            self.kind,
            {
                "cta",
                "warpgroup",
                "warp",
                "thread",
                "cluster",
                "producer_warpgroup",
                "consumer_warpgroup",
            },
        )
        if not self.thread_ranges:
            raise ValueError("physical thread group requires at least one thread range")
        if any(start < 0 or end < start for start, end in self.thread_ranges):
            raise ValueError(
                "physical thread ranges must be non-negative inclusive ranges"
            )


@dataclass(frozen=True)
class PhysicalUnknownGroup:
    id: str
    compiled_kernel_id: str
    kind_hint: str | None
    reason: str
    source: FactSource


@dataclass(frozen=True)
class PhysicalLaneMappingEvidence:
    id: str
    layout_mapping_id: str
    thread_group_id: str
    lanes_per_axis: tuple[tuple[str, int], ...]
    vector_width: int
    source: FactSource

    def __post_init__(self) -> None:
        if not self.lanes_per_axis:
            raise ValueError("physical lane mapping requires at least one axis mapping")
        axis_ids = tuple(item[0] for item in self.lanes_per_axis)
        if _duplicate_ids(axis_ids):
            raise ValueError("physical lane mapping axis ids must be unique")
        if any(not axis_id or axis_id != axis_id.strip() for axis_id in axis_ids):
            raise ValueError(
                "physical lane mapping axis ids must be non-empty and normalized"
            )
        if any(lane_count <= 0 for _, lane_count in self.lanes_per_axis):
            raise ValueError("physical lane counts must be positive")
        if self.vector_width <= 0:
            raise ValueError("physical lane vector width must be positive")


@dataclass(frozen=True)
class PhysicalTransportEvidence:
    id: str
    semantic_fact_ids: tuple[str, ...]
    physical_group_ids: tuple[str, ...]
    transport: PhysicalTransportKind
    direction: PhysicalTransportDirection
    instruction_fingerprint: str | None
    source: FactSource

    def __post_init__(self) -> None:
        if not self.semantic_fact_ids or not self.physical_group_ids:
            raise ValueError(
                "physical transport requires semantic and physical endpoints"
            )
        if _duplicate_ids(self.semantic_fact_ids) or _duplicate_ids(
            self.physical_group_ids
        ):
            raise ValueError("physical transport endpoints must be unique")
        if len(self.physical_group_ids) != 1:
            raise ValueError(
                "physical transport requires exactly one instruction group; "
                "multi-group transport needs a typed mapping contract"
            )
        _require_choice(
            "physical transport",
            self.transport,
            {"tma", "cp_async", "vector_ldst", "scalar_ldst", "unknown"},
        )
        _require_choice(
            "physical transport direction",
            self.direction,
            {
                "global_to_shared",
                "shared_to_register",
                "register_to_shared",
                "shared_to_global",
                "global_to_register",
                "register_to_global",
                "shared_to_shared",
                "unknown",
            },
        )


@dataclass(frozen=True)
class PhysicalReductionEvidence:
    id: str
    operation_id: str
    physical_group_ids: tuple[str, ...]
    topology: PhysicalReductionTopology
    participant_thread_group_ids: tuple[str, ...]
    source: FactSource

    def __post_init__(self) -> None:
        if not self.physical_group_ids or not self.participant_thread_group_ids:
            raise ValueError("physical reduction requires groups and participants")
        if _duplicate_ids(self.physical_group_ids) or _duplicate_ids(
            self.participant_thread_group_ids
        ):
            raise ValueError("physical reduction endpoints must be unique")
        _require_choice(
            "physical reduction topology",
            self.topology,
            {"warp_shuffle", "cta_allreduce", "shared_tree", "multi_stage", "unknown"},
        )


@dataclass(frozen=True)
class PhysicalMemoryAllocationEvidence:
    id: str
    buffer_id: str | None
    scope: PhysicalMemoryScope
    size_bytes: int | str
    reused_with_allocation_ids: tuple[str, ...]
    source: FactSource

    def __post_init__(self) -> None:
        _require_choice(
            "physical memory scope",
            self.scope,
            {
                "global",
                "shared",
                "cluster_shared",
                "local",
                "register",
                "tensor_memory",
                "constant",
            },
        )


@dataclass(frozen=True)
class PhysicalRegisterPolicyEvidence:
    id: str
    thread_group_id: str
    registers_per_thread: int | str
    policy: PhysicalRegisterPolicy
    source: FactSource

    def __post_init__(self) -> None:
        _require_choice(
            "physical register policy",
            self.policy,
            {"fixed", "setmaxnreg", "compiler_allocated", "dynamic", "launch_bound"},
        )


@dataclass(frozen=True)
class PhysicalOccupancyEvidence:
    id: str
    compiled_kernel_id: str
    resident_ctas_per_sm: int | None
    limiting_resources: tuple[PhysicalLimitingResource, ...]
    source: FactSource

    def __post_init__(self) -> None:
        if self.resident_ctas_per_sm is not None and (
            type(self.resident_ctas_per_sm) is not int or self.resident_ctas_per_sm <= 0
        ):
            raise ValueError(
                "physical occupancy must be a positive exact integer or unknown"
            )
        for resource in self.limiting_resources:
            _require_choice(
                "physical occupancy limiting resource",
                resource,
                {
                    "registers",
                    "shared_memory",
                    "blocks",
                    "warps",
                    "threads",
                    "cluster",
                    "launch_bounds",
                    "unknown",
                },
            )


@dataclass(frozen=True)
class SemanticPhysicalBinding:
    id: str
    scope: BindingScope
    kind: BindingKind
    semantic_fact_ids: tuple[str, ...]
    physical_group_ids: tuple[str, ...]
    source: FactSource
    confidence: float
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_choice(
            "semantic/physical binding scope",
            self.scope,
            {"action", "access", "control", "actor", "region"},
        )
        _require_choice(
            "semantic/physical binding kind",
            self.kind,
            {"exact", "split", "fused", "candidate", "unknown"},
        )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("semantic/physical binding confidence must be in [0, 1]")
        if not self.semantic_fact_ids or not self.physical_group_ids:
            raise ValueError(
                "semantic/physical binding requires non-empty semantic and physical sides"
            )
        if _duplicate_ids(self.semantic_fact_ids) or _duplicate_ids(
            self.physical_group_ids
        ):
            raise ValueError("binding endpoints must be unique")
        if _duplicate_ids(self.evidence_ids):
            raise ValueError("binding evidence IDs must be unique")
        if self.kind == "exact" and not (
            len(self.semantic_fact_ids) == len(self.physical_group_ids) == 1
        ):
            raise ValueError(
                "exact binding requires one semantic and one physical fact"
            )
        if self.kind == "split" and not (
            len(self.semantic_fact_ids) == 1 and len(self.physical_group_ids) > 1
        ):
            raise ValueError(
                "split binding requires one semantic and multiple physical facts"
            )
        if self.kind == "fused" and not (
            len(self.semantic_fact_ids) > 1 and len(self.physical_group_ids) == 1
        ):
            raise ValueError(
                "fused binding requires multiple semantic and one physical fact"
            )


@dataclass(frozen=True)
class PhysicalExecutionOverlay:
    schema_version: str
    checkpoints: tuple[PhysicalCheckpoint, ...] = ()
    occurrence_coverages: tuple[PhysicalOccurrenceCoverage, ...] = ()
    compiled_kernels: tuple[PhysicalCompiledKernelEvidence, ...] = ()
    launches: tuple[PhysicalLaunchEvidence, ...] = ()
    instruction_groups: tuple[PhysicalInstructionGroup, ...] = ()
    control_groups: tuple[PhysicalControlGroup, ...] = ()
    thread_groups: tuple[PhysicalThreadGroup, ...] = ()
    lane_mappings: tuple[PhysicalLaneMappingEvidence, ...] = ()
    transports: tuple[PhysicalTransportEvidence, ...] = ()
    reductions: tuple[PhysicalReductionEvidence, ...] = ()
    memory_allocations: tuple[PhysicalMemoryAllocationEvidence, ...] = ()
    register_policies: tuple[PhysicalRegisterPolicyEvidence, ...] = ()
    occupancy: tuple[PhysicalOccupancyEvidence, ...] = ()
    binding_candidates: tuple[SemanticPhysicalBinding, ...] = ()
    unknown_groups: tuple[PhysicalUnknownGroup, ...] = ()
    coverage_state: CoverageState = "partial"
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        _require_choice(
            "physical overlay coverage state",
            self.coverage_state,
            {"complete", "partial", "failed"},
        )
        for item in fields(self):
            if item.name not in {"schema_version", "coverage_state"}:
                object.__setattr__(
                    self, item.name, _deep_immutable(getattr(self, item.name))
                )
        type_contracts = (
            ("checkpoints", self.checkpoints, PhysicalCheckpoint),
            (
                "occurrence_coverages",
                self.occurrence_coverages,
                PhysicalOccurrenceCoverage,
            ),
            ("compiled_kernels", self.compiled_kernels, PhysicalCompiledKernelEvidence),
            ("launches", self.launches, PhysicalLaunchEvidence),
            ("instruction_groups", self.instruction_groups, PhysicalInstructionGroup),
            ("control_groups", self.control_groups, PhysicalControlGroup),
            ("thread_groups", self.thread_groups, PhysicalThreadGroup),
            ("lane_mappings", self.lane_mappings, PhysicalLaneMappingEvidence),
            ("transports", self.transports, PhysicalTransportEvidence),
            ("reductions", self.reductions, PhysicalReductionEvidence),
            (
                "memory_allocations",
                self.memory_allocations,
                PhysicalMemoryAllocationEvidence,
            ),
            (
                "register_policies",
                self.register_policies,
                PhysicalRegisterPolicyEvidence,
            ),
            ("occupancy", self.occupancy, PhysicalOccupancyEvidence),
            ("binding_candidates", self.binding_candidates, SemanticPhysicalBinding),
            ("unknown_groups", self.unknown_groups, PhysicalUnknownGroup),
            ("diagnostics", self.diagnostics, Diagnostic),
        )
        for label, value, expected in type_contracts:
            _require_instance_tuple(
                f"PhysicalExecutionOverlay.{label}", value, expected
            )

    def all_evidence_ids(self) -> frozenset[str]:
        return frozenset(
            (
                *(item.id for item in self.checkpoints),
                *(item.id for item in self.occurrence_coverages),
                *(item.id for item in self.compiled_kernels),
                *(item.id for item in self.launches),
                *(item.id for item in self.instruction_groups),
                *(item.id for item in self.control_groups),
                *(item.id for item in self.thread_groups),
                *(item.id for item in self.unknown_groups),
                *(item.id for item in self.lane_mappings),
                *(item.id for item in self.transports),
                *(item.id for item in self.reductions),
                *(item.id for item in self.memory_allocations),
                *(item.id for item in self.register_policies),
                *(item.id for item in self.occupancy),
                *(item.id for item in self.binding_candidates),
            )
        )

    def schedulable_group_ids(self) -> frozenset[str]:
        return frozenset(
            (
                *(item.id for item in self.instruction_groups),
                *(item.id for item in self.control_groups),
                *(item.id for item in self.unknown_groups),
            )
        )

    def all_group_ids(self) -> frozenset[str]:
        return frozenset(
            (
                *self.schedulable_group_ids(),
                *(item.id for item in self.thread_groups),
            )
        )

    @property
    def unknown_group_ids(self) -> tuple[str, ...]:
        return tuple(item.id for item in self.unknown_groups)


@dataclass(frozen=True)
class CompiledScheduleConstraints:
    id: str
    order_policy: Literal["fixed", "best_effort"]
    ordered_input_ids: tuple[str, ...] = ()
    best_effort_input_ids: tuple[str, ...] = ()
    semantic_dependency_ids: tuple[str, ...] = ()
    control_fact_ids: tuple[str, ...] = ()
    action_thread_group_assignments: tuple[tuple[str, str], ...] = ()
    sources: tuple[FactSource, ...] = ()

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("compiled constraints require a stable id")
        if self.order_policy not in {"fixed", "best_effort"}:
            raise ValueError("compiled order policy must be fixed or best_effort")
        if self.order_policy == "fixed" and not self.ordered_input_ids:
            raise ValueError("fixed compiled order requires an order specification")
        if self.order_policy == "fixed" and self.best_effort_input_ids:
            raise ValueError("fixed compiled order cannot carry best-effort inputs")
        if self.order_policy == "best_effort" and (
            self.ordered_input_ids or not self.best_effort_input_ids
        ):
            raise ValueError(
                "best_effort compiled order requires unordered inputs and no fixed order"
            )
        if _duplicate_ids(self.ordered_input_ids):
            raise ValueError("compiled order input ids must be unique")
        if _duplicate_ids(self.best_effort_input_ids):
            raise ValueError("compiled best-effort input ids must be unique")
        if _duplicate_ids(self.semantic_dependency_ids):
            raise ValueError("compiled semantic dependency ids must be unique")
        if _duplicate_ids(self.control_fact_ids):
            raise ValueError("compiled control fact ids must be unique")
        if len(set(self.action_thread_group_assignments)) != len(
            self.action_thread_group_assignments
        ):
            raise ValueError("compiled action/thread assignments must be unique")
        if not self.sources:
            raise ValueError("compiled constraints require compiler/lowering evidence")
        allowed = {"lowering_checkpoint", "generated_cuda", "binary_metadata"}
        invalid = tuple(
            source.kind for source in self.sources if source.kind not in allowed
        )
        if invalid:
            raise ValueError(
                "compiled constraints require lowering/codegen/binary provenance; "
                f"got {invalid}"
            )
        if any(
            not source.source_ref or not source.extractor_version
            for source in self.sources
        ):
            raise ValueError(
                "compiled constraints require source_ref and extractor_version"
            )
        object.__setattr__(self, "sources", _deep_immutable(self.sources))


@dataclass(frozen=True)
class RealizedExecutionTrace:
    order_policy: Literal["realized"]
    observed_interleaving: tuple[tuple[str, float], ...]
    source: FactSource
    coverage_state: Literal["complete", "partial"] = "partial"

    def __post_init__(self) -> None:
        if self.order_policy != "realized":
            raise ValueError("realized execution trace order_policy must be realized")
        _require_choice(
            "realized trace coverage", self.coverage_state, {"complete", "partial"}
        )
        if not self.observed_interleaving:
            raise ValueError("realized execution trace requires observations")
        if self.source.kind != "runtime_trace":
            raise ValueError("realized execution order requires runtime trace evidence")
        if not self.source.source_ref or not self.source.extractor_version:
            raise ValueError(
                "realized execution trace requires source_ref and extractor_version"
            )
        timestamps = tuple(item[1] for item in self.observed_interleaving)
        if any(not isfinite(item) or item < 0.0 for item in timestamps):
            raise ValueError(
                "realized execution timestamps must be finite and non-negative"
            )
        if any(left > right for left, right in pairwise(timestamps)):
            raise ValueError("realized execution timestamps must be monotonic")
        object.__setattr__(self, "source", _deep_immutable(self.source))
