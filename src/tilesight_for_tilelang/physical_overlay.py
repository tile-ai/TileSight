"""Build the vNext physical overlay from replayable compiler evidence."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any, Protocol

from .models import CompilationArtifact, Diagnostic, FactSource
from .vnext_schema import (
    VNEXT_SCHEMA_VERSION,
    AnalysisPlanBundle,
    CompiledScheduleConstraints,
    PhysicalCheckpoint,
    PhysicalCompiledKernelEvidence,
    PhysicalControlGroup,
    PhysicalExecutionOverlay,
    PhysicalInstructionGroup,
    PhysicalLaneMappingEvidence,
    PhysicalLaunchEvidence,
    PhysicalMemoryAllocationEvidence,
    PhysicalOccupancyEvidence,
    PhysicalOccurrenceCoverage,
    PhysicalReductionEvidence,
    PhysicalRegisterPolicyEvidence,
    PhysicalThreadGroup,
    PhysicalTransportEvidence,
    PhysicalUnknownGroup,
    SemanticPhysicalBinding,
    physical_overlay_completeness_gaps,
    require_valid_vnext_bundle,
)


@dataclass(frozen=True)
class RuntimeOccupancyInput:
    """One compiled-function occupancy query, not a resource estimate."""

    resident_ctas_per_sm: int
    limiting_resources: tuple[str, ...]
    source_ref: str
    device_identity: str
    compiled_kernel_name: str
    compiled_artifact_digest: str
    extractor_version: str = "1"

    def __post_init__(self) -> None:
        if (
            type(self.resident_ctas_per_sm) is not int
            or self.resident_ctas_per_sm <= 0
        ):
            raise ValueError("runtime occupancy must be a positive exact integer")
        if (
            not self.source_ref
            or not self.device_identity
            or not self.compiled_kernel_name
            or not self.compiled_artifact_digest
            or not self.extractor_version
        ):
            raise ValueError("runtime occupancy requires replayable provenance")


@dataclass(frozen=True)
class CompiledResourceOccupancyInput:
    """Architecture limits for a compiled-resource occupancy estimate.

    This is used only when an exact compiled-function occupancy query is not
    available. Resource usage still comes from the compiled artifact and
    generated launch evidence; none of it is inferred from kernel family.
    """

    gpu_profile: str
    max_threads_per_sm: int
    max_ctas_per_sm: int
    registers_per_sm: int
    shared_memory_bytes_per_sm: int
    register_allocation_unit_per_warp: int = 256
    shared_memory_allocation_unit: int = 256
    extractor_version: str = "1"

    def __post_init__(self) -> None:
        if not self.gpu_profile or not self.extractor_version:
            raise ValueError("resource occupancy input requires profile provenance")
        for name in (
            "max_threads_per_sm",
            "max_ctas_per_sm",
            "registers_per_sm",
            "shared_memory_bytes_per_sm",
            "register_allocation_unit_per_warp",
            "shared_memory_allocation_unit",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class PhysicalArtifactInputs:
    """Adapter-owned physical checkpoints for one compiled kernel."""

    compilation_artifact: CompilationArtifact
    kernel_name: str | None = None
    physical_grid: tuple[int | str, int | str, int | str] | None = None
    physical_block: tuple[int | str, int | str, int | str] | None = None
    cluster: tuple[int | str, int | str, int | str] | None = None
    static_smem_bytes: int | str | None = None
    dynamic_smem_bytes: int | str | None = None
    lowered_tir: str | None = None
    lowered_tir_source_ref: str | None = None
    runtime_occupancy: RuntimeOccupancyInput | None = None
    compiled_resource_occupancy: CompiledResourceOccupancyInput | None = None
    physical_grid_source: FactSource | None = None
    physical_block_source: FactSource | None = None
    cluster_source: FactSource | None = None
    static_smem_source: FactSource | None = None
    dynamic_smem_source: FactSource | None = None

    def __post_init__(self) -> None:
        if (
            self.kernel_name is None
            or not self.kernel_name
            or self.kernel_name != self.kernel_name.strip()
        ):
            raise ValueError(
                "physical artifacts require an explicit normalized compiled kernel name"
            )
        artifact = self.compilation_artifact
        if artifact.generated_device_source is not None:
            from .contracts import text_digest

            if artifact.source_hash != text_digest(artifact.generated_device_source):
                raise ValueError("VNEXT_GENERATED_SOURCE_HASH_MISMATCH")
        if self.lowered_tir is not None and not self.lowered_tir_source_ref:
            raise ValueError("lowered TIR requires a source reference")
        for label, value, source in (
            ("physical_grid", self.physical_grid, self.physical_grid_source),
            ("physical_block", self.physical_block, self.physical_block_source),
            ("cluster", self.cluster, self.cluster_source),
            ("static_smem_bytes", self.static_smem_bytes, self.static_smem_source),
            ("dynamic_smem_bytes", self.dynamic_smem_bytes, self.dynamic_smem_source),
        ):
            if (value is None) != (source is None):
                raise ValueError(
                    f"explicit {label} and its FactSource must be provided together"
                )
            if source is not None and (
                not source.source_ref or not source.extractor_version
            ):
                raise ValueError(
                    f"explicit {label} FactSource requires a source reference and version"
                )
        if artifact.function_attributes is not None and artifact.binary_hash is None:
            raise ValueError(
                "compiler function metadata requires a compiled binary identity"
            )
        if self.runtime_occupancy is not None:
            query = self.runtime_occupancy
            if query.compiled_kernel_name != self.kernel_name:
                raise ValueError(
                    "runtime occupancy kernel identity does not match physical inputs"
                )
            artifact_digest = artifact.binary_hash
            if (
                artifact_digest is not None
                and query.compiled_artifact_digest != artifact_digest
            ):
                raise ValueError(
                    "runtime occupancy artifact identity does not match physical inputs"
                )
        if self.compiled_resource_occupancy is not None and type(
            self.compiled_resource_occupancy
        ) is not CompiledResourceOccupancyInput:
            raise TypeError(
                "compiled resource occupancy must use CompiledResourceOccupancyInput"
            )
        for label, shape in (
            ("grid", self.physical_grid),
            ("block", self.physical_block),
            ("cluster", self.cluster),
        ):
            if shape is not None and len(shape) != 3:
                raise ValueError(f"physical {label} must have rank three")

    def available_checkpoints(self) -> tuple[str, ...]:
        checkpoints: list[str] = []
        artifact = self.compilation_artifact
        if artifact.target_kind == "cuda" and artifact.generated_device_source:
            checkpoints.append("generated_cuda")
        if artifact.binary_hash is not None or artifact.function_attributes is not None:
            checkpoints.append("binary_metadata")
        if self.lowered_tir is not None:
            checkpoints.append("lowered_tir")
        if self.runtime_occupancy is not None:
            checkpoints.append("runtime_query")
        if any(
            value is not None
            for value in (
                self.physical_grid,
                self.physical_block,
                self.cluster,
                self.static_smem_bytes,
                self.dynamic_smem_bytes,
            )
        ):
            checkpoints.append("explicit_physical")
        return tuple(checkpoints)


def compiled_kernel_name_from_cuda(source: str | None) -> str:
    """Return the unique compiled kernel definition in generated CUDA.

    The name is artifact identity needed by all physical extractors.  Keeping
    this parser beside :class:`PhysicalArtifactInputs` avoids each user entry
    or gate carrying a private regex with subtly different semantics.
    """

    if source is None:
        raise ValueError("generated CUDA is required to identify the compiled kernel")
    matches = tuple(
        re.finditer(
            r'extern\s+"C"\s+__global__\s+void\s+'
            r"(?:__launch_bounds__\s*\([^)]*\)\s*)?"
            r"(?P<name>[A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{",
            source,
        )
    )
    if len(matches) != 1:
        raise ValueError(
            "generated CUDA must expose exactly one compiled kernel definition; "
            f"found {[item.group('name') for item in matches]}"
        )
    return matches[0].group("name")


@dataclass(frozen=True)
class PhysicalExtractionFragment:
    """One checkpoint extractor's immutable contribution."""

    checkpoint_kind: str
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
    compiled_constraints: CompiledScheduleConstraints | None = None
    coverage_state: str = "partial"
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        if not self.checkpoint_kind:
            raise ValueError("physical fragment requires a checkpoint kind")
        if self.coverage_state not in {"complete", "partial", "failed"}:
            raise ValueError("invalid physical fragment coverage")


class PhysicalCheckpointExtractor(Protocol):
    checkpoint_kind: str
    extractor_id: str
    extractor_version: str
    priority: int

    def supports(
        self,
        inputs: PhysicalArtifactInputs,
        bundle: AnalysisPlanBundle,
    ) -> bool: ...

    def extract(
        self,
        inputs: PhysicalArtifactInputs,
        bundle: AnalysisPlanBundle,
    ) -> PhysicalExtractionFragment: ...


class PhysicalExtractorAmbiguityError(ValueError):
    """More than one equally specific extractor owns one request."""


class PhysicalArtifactIdentityError(ValueError):
    """A checkpoint contradicts the selected compiled-kernel identity."""


@dataclass(frozen=True)
class PhysicalExtractorRegistration:
    """Read-only identity of one live physical extractor registration."""

    checkpoint_kind: str
    extractor_id: str
    extractor_version: str
    priority: int
    implementation_symbol: str

    def __post_init__(self) -> None:
        for name in (
            "checkpoint_kind",
            "extractor_id",
            "extractor_version",
            "implementation_symbol",
        ):
            value = getattr(self, name)
            if type(value) is not str or not value or value.strip() != value:
                raise ValueError(
                    f"PhysicalExtractorRegistration.{name} must be normalized text"
                )
        if type(self.priority) is not int:
            raise TypeError("PhysicalExtractorRegistration.priority must be an integer")


class PhysicalExtractorRegistry:
    """Select one versioned extractor per available checkpoint and request."""

    def __init__(self) -> None:
        self._extractors: dict[str, list[PhysicalCheckpointExtractor]] = {}

    def register(self, extractor: PhysicalCheckpointExtractor) -> None:
        kind = extractor.checkpoint_kind
        if (
            not kind
            or not extractor.extractor_id
            or not extractor.extractor_version
            or type(extractor.priority) is not int
        ):
            raise ValueError("physical extractor identity must be normalized")
        owners = self._extractors.setdefault(kind, [])
        identity = (extractor.extractor_id, extractor.extractor_version)
        if any(
            (item.extractor_id, item.extractor_version) == identity
            for item in owners
        ):
            raise ValueError(
                f"physical extractor {identity!r} is already registered for {kind!r}"
            )
        owners.append(extractor)

    def extractor_for(
        self,
        checkpoint_kind: str,
        inputs: PhysicalArtifactInputs,
        bundle: AnalysisPlanBundle,
    ) -> PhysicalCheckpointExtractor | None:
        matches = tuple(
            item
            for item in self._extractors.get(checkpoint_kind, ())
            if item.supports(inputs, bundle)
        )
        if not matches:
            return None
        priority = max(item.priority for item in matches)
        winners = tuple(item for item in matches if item.priority == priority)
        if len(winners) != 1:
            identities = tuple(
                sorted((item.extractor_id, item.extractor_version) for item in winners)
            )
            raise PhysicalExtractorAmbiguityError(
                "ambiguous physical extractors for checkpoint "
                f"{checkpoint_kind!r} at priority {priority}: {identities!r}"
            )
        return winners[0]

    @property
    def checkpoint_kinds(self) -> tuple[str, ...]:
        return tuple(sorted(self._extractors))

    def registrations(self) -> tuple[PhysicalExtractorRegistration, ...]:
        """Return a frozen snapshot generated from the live extractor table."""

        return tuple(
            PhysicalExtractorRegistration(
                checkpoint_kind,
                extractor.extractor_id,
                extractor.extractor_version,
                extractor.priority,
                f"{type(extractor).__module__}.{type(extractor).__qualname__}",
            )
            for checkpoint_kind in sorted(self._extractors)
            for extractor in sorted(
                self._extractors[checkpoint_kind],
                key=lambda item: (
                    -item.priority,
                    item.extractor_id,
                    item.extractor_version,
                    type(item).__module__,
                    type(item).__qualname__,
                ),
            )
        )


def compiled_kernel_id(inputs: PhysicalArtifactInputs) -> str:
    """Stable identity shared by independent physical checkpoints."""

    from .contracts import content_digest

    artifact = inputs.compilation_artifact
    if artifact.binary_hash is not None:
        identity = artifact.binary_hash
    elif inputs.runtime_occupancy is not None:
        identity = inputs.runtime_occupancy.compiled_artifact_digest
    elif artifact.target_kind == "cuda" and artifact.generated_device_source is not None:
        identity = artifact.source_hash
    else:
        identity = None
    if identity is None:
        raise ValueError("compiled kernel requires a replayable artifact identity")
    return f"physical.kernel:{content_digest((inputs.kernel_name, identity))[:16]}"


def _compiled_kernel_evidence(
    inputs: PhysicalArtifactInputs,
    checkpoints: tuple[PhysicalCheckpoint, ...],
) -> PhysicalCompiledKernelEvidence:
    from .contracts import content_digest

    artifact = inputs.compilation_artifact
    query = inputs.runtime_occupancy
    owners_by_kind: dict[str, PhysicalCheckpoint] = {}
    for kind in ("generated_cuda", "binary_metadata", "runtime_query"):
        owners = tuple(item for item in checkpoints if item.source.kind == kind)
        if len(owners) > 1:
            raise ValueError(
                f"compiled identity requires one checkpoint owner for {kind!r}"
            )
        if owners:
            owners_by_kind[kind] = owners[0]
    identity_sources: dict[str, tuple[FactSource, str]] = {}
    if "generated_cuda" in owners_by_kind:
        owner = owners_by_kind["generated_cuda"]
        identity_sources["source_identity"] = (owner.source, owner.id)
    if "binary_metadata" in owners_by_kind:
        owner = owners_by_kind["binary_metadata"]
        identity_sources["binary_identity"] = (owner.source, owner.id)
        identity_sources["compiled_artifact_identity"] = (owner.source, owner.id)
    elif "runtime_query" in owners_by_kind and query is not None:
        owner = owners_by_kind["runtime_query"]
        identity_sources["compiled_artifact_identity"] = (owner.source, owner.id)
    if not identity_sources and (
        artifact.cache_key_digest is not None or artifact.source_hash is not None
    ):
        raise ValueError(
            "cache/source digests without their artifacts cannot prove a compiled kernel"
        )
    if not identity_sources:
        raise ValueError("compiled kernel requires replayable identity provenance")
    source_identity = (
        artifact.source_hash
        if "generated_cuda" in owners_by_kind
        else None
    )
    binary_identity = (
        artifact.binary_hash
        if "binary_metadata" in owners_by_kind
        else None
    )
    compiled_artifact_identity = binary_identity or (
        query.compiled_artifact_digest
        if "runtime_query" in owners_by_kind and query is not None
        else None
    )
    identity_values = {
        field: value
        for field, value in (
            ("source_identity", source_identity),
            ("binary_identity", binary_identity),
            ("compiled_artifact_identity", compiled_artifact_identity),
        )
        if value is not None
    }
    unique_sources: list[tuple[FactSource, str]] = []
    for candidate in identity_sources.values():
        if candidate not in unique_sources:
            unique_sources.append(candidate)
    if len(unique_sources) == 1:
        source = unique_sources[0][0]
    else:
        details = {
            field: {
                "checkpoint_id": checkpoint_id,
                "kind": item.kind,
                "source_ref": item.source_ref,
                "extractor_id": item.extractor_id,
                "extractor_version": item.extractor_version,
                "identity": identity_values[field],
            }
            for field, (item, checkpoint_id) in sorted(identity_sources.items())
        }
        source = FactSource(
            kind="composed_physical",
            extractor_id="adapter.compiled_kernel_identity.composer",
            checkpoint="composed_physical",
            confidence="high",
            details={"field_sources": details, "target_arch": artifact.target_arch},
            source_ref=f"composed_physical:{content_digest(details)}",
            extractor_version="1",
        )
    return PhysicalCompiledKernelEvidence(
        id=compiled_kernel_id(inputs),
        kernel_name=inputs.kernel_name,
        binary_identity=binary_identity,
        source=source,
        source_identity=source_identity,
        compiled_artifact_identity=compiled_artifact_identity,
    )


def _flatten(
    fragments: Iterable[PhysicalExtractionFragment], name: str
) -> tuple[object, ...]:
    return tuple(
        item
        for fragment in fragments
        for item in getattr(fragment, name)
    )


def _round_up(value: int, unit: int) -> int:
    return ((value + unit - 1) // unit) * unit


def _compiled_resource_occupancy(
    inputs: PhysicalArtifactInputs,
    *,
    checkpoints: tuple[PhysicalCheckpoint, ...],
    compiled_kernel: tuple[PhysicalCompiledKernelEvidence, ...],
    launches: tuple[PhysicalLaunchEvidence, ...],
    thread_groups: tuple[PhysicalThreadGroup, ...],
    register_policies: tuple[PhysicalRegisterPolicyEvidence, ...],
    memory_allocations: tuple[PhysicalMemoryAllocationEvidence, ...],
) -> PhysicalOccupancyEvidence | None:
    from .contracts import content_digest

    limits = inputs.compiled_resource_occupancy
    if limits is None or len(compiled_kernel) != 1 or len(launches) != 1:
        return None
    launch = launches[0]
    if launch.compiled_kernel_id != compiled_kernel[0].id or any(
        type(item) is not int or item <= 0 for item in launch.block
    ):
        return None
    if launch.cluster is not None and any(item != 1 for item in launch.cluster):
        # Cluster residency needs cluster-wide scheduling limits, which are not
        # part of this CTA resource estimate.
        return None
    threads = launch.block[0] * launch.block[1] * launch.block[2]
    if threads % 32:
        return None

    attributes = dict(inputs.compilation_artifact.function_attributes or {})
    if (
        attributes.get("resource_metadata_source")
        != "cuobjdump_dump_resource_usage"
        or attributes.get("resource_function_name") != compiled_kernel[0].kernel_name
    ):
        return None
    registers_per_cta: int | None = None
    policy_by_group = {item.thread_group_id: item for item in register_policies}
    groups_by_id = {item.id: item for item in thread_groups}
    policy_threads = 0
    policy_registers = 0
    if policy_by_group and all(
        group_id in groups_by_id and type(policy.registers_per_thread) is int
        for group_id, policy in policy_by_group.items()
    ):
        for group_id, policy in policy_by_group.items():
            group = groups_by_id[group_id]
            group_threads = sum(end - start + 1 for start, end in group.thread_ranges)
            if group_threads % 32:
                return None
            policy_threads += group_threads
            registers_per_warp = _round_up(
                int(policy.registers_per_thread) * 32,
                limits.register_allocation_unit_per_warp,
            )
            policy_registers += registers_per_warp * (group_threads // 32)
        if policy_threads == threads:
            registers_per_cta = policy_registers
    if registers_per_cta is None:
        registers_per_thread = attributes.get("n_regs")
        if type(registers_per_thread) is not int or registers_per_thread <= 0:
            return None
        registers_per_cta = _round_up(
            registers_per_thread * 32,
            limits.register_allocation_unit_per_warp,
        ) * (threads // 32)

    static_allocations = tuple(
        item
        for item in memory_allocations
        if item.scope == "shared"
        and item.source.details.get("allocation_kind") == "static"
    )
    if not static_allocations or any(
        type(item.size_bytes) is not int or item.reused_with_allocation_ids
        for item in static_allocations
    ):
        return None
    static_smem = sum(int(item.size_bytes) for item in static_allocations)
    dynamic_smem = launch.dynamic_smem_bytes
    if dynamic_smem is None:
        generated_source = inputs.compilation_artifact.generated_device_source
        if not isinstance(generated_source, str) or re.search(
            r"\bextern\s+__shared__\b", generated_source
        ):
            return None
        # CUDA cannot consume launch-time dynamic shared memory when the
        # compiled function has no extern-shared declaration.  This negative
        # artifact fact closes the common zero-SMEM pointwise case without
        # treating a failed host-wrapper parse as zero.
        dynamic_smem = 0
    if type(dynamic_smem) is not int or dynamic_smem < 0:
        return None
    smem_per_cta = _round_up(
        static_smem + dynamic_smem,
        limits.shared_memory_allocation_unit,
    )
    resource_limits = {
        "blocks": limits.max_ctas_per_sm,
        "threads": limits.max_threads_per_sm // threads,
        "warps": (limits.max_threads_per_sm // 32) // (threads // 32),
        "registers": limits.registers_per_sm // registers_per_cta,
    }
    if smem_per_cta:
        resource_limits["shared_memory"] = (
            limits.shared_memory_bytes_per_sm // smem_per_cta
        )
    resident = min(resource_limits.values())
    if resident <= 0:
        return None
    limiting = tuple(
        resource for resource, count in resource_limits.items() if count == resident
    )
    source_payload = {
        "gpu_profile": limits.gpu_profile,
        "compiled_kernel_id": compiled_kernel[0].id,
        "block_threads": threads,
        "registers_per_cta": registers_per_cta,
        "static_smem_bytes": static_smem,
        "dynamic_smem_bytes": dynamic_smem,
        "rounded_smem_bytes_per_cta": smem_per_cta,
        "resource_limits": resource_limits,
        "register_allocation_unit_per_warp": (
            limits.register_allocation_unit_per_warp
        ),
        "shared_memory_allocation_unit": limits.shared_memory_allocation_unit,
    }
    source_candidates = [
        launch.source,
        *(item.source for item in static_allocations),
    ]
    if policy_by_group and policy_threads == threads:
        source_candidates.extend(item.source for item in register_policies)
    else:
        source_candidates.extend(
            item.source
            for item in checkpoints
            if item.source.kind == "binary_metadata"
        )
    field_sources: dict[str, Any] = {}
    descriptors: set[tuple[Any, ...]] = set()
    for source_candidate in source_candidates:
        children = (
            tuple(source_candidate.details["field_sources"].values())
            if source_candidate.kind == "composed_physical"
            else (
                {
                    "kind": source_candidate.kind,
                    "source_ref": source_candidate.source_ref,
                    "extractor_id": source_candidate.extractor_id,
                    "extractor_version": source_candidate.extractor_version,
                },
            )
        )
        for child in children:
            descriptor = (
                child.get("kind"),
                child.get("source_ref"),
                child.get("extractor_id"),
                child.get("extractor_version"),
            )
            if descriptor in descriptors or not all(
                type(item) is str and item for item in descriptor
            ):
                continue
            descriptors.add(descriptor)
            field_sources[f"resource_source_{len(field_sources)}"] = dict(child)
    if not field_sources:
        return None
    source_details = {
        "field_sources": field_sources,
        "estimate": source_payload,
        "compiled_artifact_digest": compiled_kernel[0].compiled_artifact_identity,
        "compiled_kernel_name": compiled_kernel[0].kernel_name,
    }
    source = FactSource(
        kind="composed_physical",
        extractor_id="adapter.compiled_resource_occupancy",
        checkpoint="composed_physical",
        confidence="medium",
        details=source_details,
        source_ref=f"composed_physical:{content_digest(field_sources)}",
        extractor_version=limits.extractor_version,
    )
    return PhysicalOccupancyEvidence(
        id=f"physical.occupancy:{content_digest(source_payload)[:16]}",
        compiled_kernel_id=compiled_kernel[0].id,
        resident_ctas_per_sm=resident,
        limiting_resources=limiting,
        source=source,
    )


def _merge_constraints(
    fragments: tuple[PhysicalExtractionFragment, ...],
) -> CompiledScheduleConstraints | None:
    constraints = tuple(
        item.compiled_constraints
        for item in fragments
        if item.compiled_constraints is not None
    )
    if not constraints:
        return None
    if len(constraints) != 1:
        raise ValueError("multiple physical extractors produced compiled constraints")
    return constraints[0]


def _evidence_source_owns_field(
    source: FactSource, field: str, expected: FactSource
) -> bool:
    if source == expected:
        return True
    field_sources = source.details.get("field_sources")
    if not isinstance(field_sources, dict):
        from collections.abc import Mapping

        if not isinstance(field_sources, Mapping):
            return False
    child = field_sources.get(field)
    if child is None:
        return False
    return (
        child.get("kind") == expected.kind
        and child.get("source_ref") == expected.source_ref
        and child.get("extractor_id") == expected.extractor_id
        and child.get("extractor_version") == expected.extractor_version
    )


def _unconsumed_explicit_fields(
    inputs: PhysicalArtifactInputs,
    launches: tuple[PhysicalLaunchEvidence, ...],
    allocations: tuple[PhysicalMemoryAllocationEvidence, ...],
) -> tuple[str, ...]:
    from .physical_extractors.tilelang_cuda import _explicit_field_source

    unresolved: list[str] = []
    for field, value, expected_source in (
        ("grid", inputs.physical_grid, inputs.physical_grid_source),
        ("block", inputs.physical_block, inputs.physical_block_source),
        ("cluster", inputs.cluster, inputs.cluster_source),
    ):
        if value is None or expected_source is None:
            continue
        owned_source = _explicit_field_source(
            {field: expected_source},
            extractor_id="adapter.explicit_physical",
        )
        if not any(
            getattr(launch, field) == value
            and _evidence_source_owns_field(launch.source, field, owned_source)
            for launch in launches
        ):
            unresolved.append(field)
    for field, value, expected_source in (
        (
            "static_smem_bytes",
            inputs.static_smem_bytes,
            inputs.static_smem_source,
        ),
        (
            "dynamic_smem_bytes",
            inputs.dynamic_smem_bytes,
            inputs.dynamic_smem_source,
        ),
    ):
        if value is None or expected_source is None:
            continue
        owned_source = _explicit_field_source(
            {field: expected_source},
            extractor_id="adapter.explicit_physical",
        )
        launch_owned = field == "dynamic_smem_bytes" and any(
            launch.dynamic_smem_bytes == value
            and _evidence_source_owns_field(launch.source, field, owned_source)
            for launch in launches
        )
        allocation_owned = any(
            allocation.size_bytes == value and allocation.source == owned_source
            for allocation in allocations
        )
        if not launch_owned and not allocation_owned:
            unresolved.append(field)
    return tuple(unresolved)


def build_physical_overlay(
    bundle: AnalysisPlanBundle,
    inputs: PhysicalArtifactInputs,
    *,
    registry: PhysicalExtractorRegistry | None = None,
) -> AnalysisPlanBundle:
    """Attach physical facts without resolving phases or calling TileSight."""

    if bundle.physical_overlay is not None or bundle.compiled_constraints is not None:
        raise ValueError("physical overlay construction is single-assignment")
    if bundle.resolved_schedule is not None or bundle.realized_trace is not None:
        raise ValueError("physical extraction must precede resolution and tracing")
    if registry is None:
        registry = default_physical_extractor_registry()
    fragments: list[PhysicalExtractionFragment] = []
    diagnostics: list[Diagnostic] = []
    for checkpoint_kind in inputs.available_checkpoints():
        try:
            extractor = registry.extractor_for(checkpoint_kind, inputs, bundle)
        except KeyboardInterrupt:
            raise
        except PhysicalExtractorAmbiguityError:
            # Ownership ambiguity is a registry/configuration error, not a
            # recoverable checkpoint extraction miss.
            raise
        except PhysicalArtifactIdentityError:
            raise
        except Exception as error:  # noqa: BLE001 - extension boundary
            diagnostics.append(
                Diagnostic(
                    "VNEXT_PHYSICAL_EXTRACTOR_SELECTION_FAILED",
                    "warning",
                    "physical extractor support selection failed",
                    details={
                        "checkpoint_kind": checkpoint_kind,
                        "exception_type": type(error).__name__,
                        "exception_message": str(error),
                    },
                    category="internal",
                    stage="physical_overlay",
                    boundary="adapter.physical_overlay.registry",
                )
            )
            continue
        if extractor is None:
            diagnostics.append(
                Diagnostic(
                    "VNEXT_PHYSICAL_CHECKPOINT_UNSUPPORTED",
                    "warning",
                    "no registered extractor owns an available physical checkpoint",
                    details={"checkpoint_kind": checkpoint_kind},
                    category="unsupported",
                    stage="physical_overlay",
                    boundary="adapter.physical_overlay.registry",
                )
            )
            continue
        try:
            fragment = extractor.extract(inputs, bundle)
        except KeyboardInterrupt:
            raise
        except PhysicalArtifactIdentityError:
            raise
        except Exception as error:  # noqa: BLE001 - adapter failure boundary
            diagnostics.append(
                Diagnostic(
                    "VNEXT_PHYSICAL_EXTRACTOR_FAILED",
                    "warning",
                    "a physical checkpoint extractor failed",
                    details={
                        "checkpoint_kind": checkpoint_kind,
                        "extractor_id": extractor.extractor_id,
                        "exception_type": type(error).__name__,
                        "exception_message": str(error),
                    },
                    category="internal",
                    stage="physical_overlay",
                    boundary="adapter.physical_overlay.extractor",
                )
            )
            continue
        if fragment.checkpoint_kind != checkpoint_kind:
            raise ValueError("physical extractor returned the wrong checkpoint kind")
        if fragment.compiled_kernels:
            raise ValueError(
                "physical checkpoint fragments cannot own compiled-kernel evidence"
            )
        if fragment.coverage_state == "failed":
            raise ValueError(
                "physical checkpoint extractor returned unrecoverable failed coverage"
            )
        expected_source_kinds = {
            "generated_cuda": {"generated_cuda"},
            "binary_metadata": {"binary_metadata"},
            "lowered_tir": {"lowering_checkpoint"},
            "runtime_query": {"runtime_query"},
            "explicit_physical": {"composed_physical", "user_assertion"},
        }.get(checkpoint_kind, set())
        if not fragment.checkpoints:
            diagnostics.append(
                Diagnostic(
                    "VNEXT_PHYSICAL_CHECKPOINT_EMPTY",
                    "warning",
                    "a checkpoint extractor returned no checkpoint ownership evidence",
                    details={
                        "checkpoint_kind": checkpoint_kind,
                        "extractor_id": extractor.extractor_id,
                    },
                    category="internal",
                    stage="physical_overlay",
                    boundary="adapter.physical_overlay.extractor",
                )
            )
            continue
        if expected_source_kinds and any(
            checkpoint.source.kind not in expected_source_kinds
            for checkpoint in fragment.checkpoints
        ):
            raise ValueError(
                "physical checkpoint source kind does not match extractor ownership"
            )
        if any(
            checkpoint.source.extractor_id != extractor.extractor_id
            or checkpoint.source.extractor_version != extractor.extractor_version
            for checkpoint in fragment.checkpoints
        ):
            raise ValueError(
                "physical checkpoint provenance does not match the selected extractor"
            )
        direct_checkpoint_descriptors = {
            (
                checkpoint.source.kind,
                checkpoint.source.source_ref,
                checkpoint.source.extractor_id,
                checkpoint.source.extractor_version,
            )
            for checkpoint in fragment.checkpoints
        }
        fragment_evidence = (
            *fragment.occurrence_coverages,
            *fragment.launches,
            *fragment.instruction_groups,
            *fragment.control_groups,
            *fragment.thread_groups,
            *fragment.lane_mappings,
            *fragment.transports,
            *fragment.reductions,
            *fragment.memory_allocations,
            *fragment.register_policies,
            *fragment.occupancy,
            *fragment.binding_candidates,
            *fragment.unknown_groups,
        )
        fragment_sources = [item.source for item in fragment_evidence]
        if fragment.compiled_constraints is not None:
            fragment_sources.extend(fragment.compiled_constraints.sources)
        if any(
            source.kind != "composed_physical"
            and (
                source.kind,
                source.source_ref,
                source.extractor_id,
                source.extractor_version,
            )
            not in direct_checkpoint_descriptors
            for source in fragment_sources
        ):
            raise ValueError(
                "non-composed physical fragment evidence must be owned by "
                "the selected extractor checkpoint"
            )
        if checkpoint_kind == "generated_cuda":
            from .physical_extractors.tilelang_cuda import (
                generated_cuda_occurrence_expectation,
            )

            expected_census = generated_cuda_occurrence_expectation(inputs)
            supplied = fragment.occurrence_coverages
            census_matches = (
                len(supplied) == 1
                and (
                    supplied[0].census_digest,
                    supplied[0].observed_executable_occurrences,
                    supplied[0].observed_signature_counts,
                )
                == expected_census
                and supplied[0].checkpoint_id == fragment.checkpoints[0].id
            )
            if not census_matches:
                diagnostics.append(
                    Diagnostic(
                        "VNEXT_PHYSICAL_OCCURRENCE_CENSUS_MISMATCH",
                        "warning",
                        "generated-code evidence does not match the independent raw-source occurrence census",
                        details={
                            "checkpoint_kind": checkpoint_kind,
                            "extractor_id": extractor.extractor_id,
                            "expected_census_digest": expected_census[0],
                            "expected_occurrences": expected_census[1],
                        },
                        category="unsupported",
                        stage="physical_overlay",
                        boundary="adapter.physical_overlay.occurrence_census",
                    )
                )
                fragment = replace(fragment, occurrence_coverages=())
        fragments.append(fragment)
    frozen_fragments = tuple(fragments)
    all_diagnostics = [
        *diagnostics,
        *(item for fragment in frozen_fragments for item in fragment.diagnostics),
    ]
    checkpoints = _flatten(frozen_fragments, "checkpoints")
    successful_checkpoint_kinds = {
        fragment.checkpoint_kind for fragment in frozen_fragments
    }
    identity_owner_kinds = successful_checkpoint_kinds & {
        "generated_cuda",
        "binary_metadata",
        "runtime_query",
    }
    compiled_kernel = (
        ()
        if not identity_owner_kinds
        else (
            _compiled_kernel_evidence(inputs, checkpoints),
        )
    )
    launches = _flatten(frozen_fragments, "launches")
    instruction_groups = _flatten(frozen_fragments, "instruction_groups")
    control_groups = _flatten(frozen_fragments, "control_groups")
    thread_groups = _flatten(frozen_fragments, "thread_groups")
    unknown_groups = _flatten(frozen_fragments, "unknown_groups")
    memory_allocations = _flatten(frozen_fragments, "memory_allocations")
    unresolved_explicit = _unconsumed_explicit_fields(
        inputs, launches, memory_allocations
    )
    if unresolved_explicit:
        all_diagnostics.append(
            Diagnostic(
                "VNEXT_EXPLICIT_PHYSICAL_FIELD_UNRESOLVED",
                "warning",
                "some explicit physical fields could not be attached to evidence",
                details={"field_names": unresolved_explicit},
                category="unsupported",
                stage="physical_overlay",
                boundary="adapter.physical_overlay.explicit",
            )
        )
    register_policies = _flatten(frozen_fragments, "register_policies")
    occupancy = _flatten(frozen_fragments, "occupancy")
    if not occupancy:
        estimated = _compiled_resource_occupancy(
            inputs,
            checkpoints=checkpoints,
            compiled_kernel=compiled_kernel,
            launches=launches,
            thread_groups=thread_groups,
            register_policies=register_policies,
            memory_allocations=memory_allocations,
        )
        if estimated is not None:
            occupancy = (estimated,)
    overlay = PhysicalExecutionOverlay(
        schema_version=VNEXT_SCHEMA_VERSION,
        checkpoints=checkpoints,
        occurrence_coverages=_flatten(frozen_fragments, "occurrence_coverages"),
        compiled_kernels=(*compiled_kernel, *_flatten(frozen_fragments, "compiled_kernels")),
        launches=launches,
        instruction_groups=instruction_groups,
        control_groups=control_groups,
        thread_groups=thread_groups,
        lane_mappings=_flatten(frozen_fragments, "lane_mappings"),
        transports=_flatten(frozen_fragments, "transports"),
        reductions=_flatten(frozen_fragments, "reductions"),
        memory_allocations=memory_allocations,
        register_policies=register_policies,
        occupancy=occupancy,
        binding_candidates=_flatten(frozen_fragments, "binding_candidates"),
        unknown_groups=unknown_groups,
        coverage_state="partial",
        diagnostics=tuple(all_diagnostics),
    )
    result = replace(
        bundle,
        physical_overlay=overlay,
        compiled_constraints=_merge_constraints(frozen_fragments),
    )
    if not physical_overlay_completeness_gaps(result):
        result = replace(
            result,
            physical_overlay=replace(overlay, coverage_state="complete"),
        )
    require_valid_vnext_bundle(result)
    return result


def default_physical_extractor_registry() -> PhysicalExtractorRegistry:
    from .physical_extractors.tilelang_cuda import (
        BinaryMetadataExtractor,
        ExplicitPhysicalExtractor,
        GeneratedCudaExtractor,
        LoweredTirCheckpointExtractor,
        RuntimeOccupancyExtractor,
    )

    registry = PhysicalExtractorRegistry()
    for extractor in (
        GeneratedCudaExtractor(),
        BinaryMetadataExtractor(),
        LoweredTirCheckpointExtractor(),
        RuntimeOccupancyExtractor(),
        ExplicitPhysicalExtractor(),
    ):
        registry.register(extractor)
    return registry


__all__ = [
    "CompiledResourceOccupancyInput",
    "PhysicalArtifactIdentityError",
    "PhysicalArtifactInputs",
    "PhysicalCheckpointExtractor",
    "PhysicalExtractionFragment",
    "PhysicalExtractorAmbiguityError",
    "PhysicalExtractorRegistration",
    "PhysicalExtractorRegistry",
    "RuntimeOccupancyInput",
    "build_physical_overlay",
    "compiled_kernel_id",
    "compiled_kernel_name_from_cuda",
    "default_physical_extractor_registry",
]
