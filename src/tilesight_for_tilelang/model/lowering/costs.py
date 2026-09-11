"""Work-native calibration matching and TileSight cost-oracle binding.

This module deliberately consumes the immutable Stage-4
``CalibrationRequirement`` contract.  It does not inspect TileLang TIR,
physical compiler artifacts, or the private structural projection, and it
cannot change phases, actors, dependencies, resources, or resource order.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import ceil, isfinite, prod
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from tilesight_for_tilelang.contracts import content_digest, normalize_target_arch
from tilesight_for_tilelang.contracts.core import Diagnostic
from tilesight_for_tilelang.contracts.work import CalibrationRequirement, JsonFields
from tilesight_for_tilelang.model.lowering.transfer_contracts import (
    BlockingPhaseCostProjection,
    EvidenceOwner,
    LocalCompletionContribution,
    ResourceCostProvenance,
)

CostResolutionStatus = Literal["complete", "partial", "failed"]
ModelKind = Literal[
    "tensor_workload",
    "transfer_bandwidth",
    "pointwise_operation_mix",
    "reduction_workload",
]


class CalibrationCoverageMiss(ValueError):
    """The Work is valid but lies outside the installed calibration domain."""


def _freeze(value: Any) -> Any:
    if type(value) is dict:
        return tuple((key, _freeze(item)) for key, item in sorted(value.items()))
    if type(value) in {tuple, list}:
        return tuple(_freeze(item) for item in value)
    if value is None or type(value) in {str, int, bool}:
        return value
    if type(value) is float and isfinite(value):
        return value
    raise TypeError(f"cost profile value is not finite JSON data: {value!r}")


def _fields(value: Mapping[str, Any] | Sequence[tuple[str, Any]]) -> JsonFields:
    raw = dict(value)
    if any(type(key) is not str or not key for key in raw):
        raise TypeError("cost profile field names must be non-empty strings")
    return tuple((key, _freeze(item)) for key, item in sorted(raw.items()))


def _mapping(value: JsonFields) -> dict[str, Any]:
    return dict(value)


def _require_positive(name: str, value: Any, *, allow_zero: bool = False) -> float:
    if type(value) not in {int, float} or not isfinite(value):
        raise ValueError(f"{name} must be finite")
    result = float(value)
    invalid = result < 0 if allow_zero else result <= 0
    if invalid:
        relation = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {relation}")
    return result


@dataclass(frozen=True)
class CalibrationSource:
    source_id: str
    path: str
    payload_digest: str
    timing_source: str
    provenance: JsonFields = ()

    def __post_init__(self) -> None:
        if not self.source_id or not self.path or not self.timing_source:
            raise ValueError("calibration source identity cannot be empty")
        if len(self.payload_digest) != 64:
            raise ValueError("calibration source requires a SHA-256 payload digest")
        object.__setattr__(self, "provenance", _fields(self.provenance))


@dataclass(frozen=True)
class CostContextContract:
    contract_id: str
    variable_fields: tuple[str, ...]
    invariant_fields: tuple[str, ...]
    invariant_claim: str

    def __post_init__(self) -> None:
        if not self.contract_id:
            raise ValueError("context contract identity cannot be empty")
        if len(self.variable_fields) != len(set(self.variable_fields)) or len(
            self.invariant_fields
        ) != len(set(self.invariant_fields)):
            raise ValueError("context contract fields cannot contain duplicates")
        if set(self.variable_fields) & set(self.invariant_fields):
            raise ValueError("context variable and invariant fields must be disjoint")
        if self.invariant_fields and not self.invariant_claim:
            raise ValueError("context invariants require an auditable claim")

    @property
    def consumed_fields(self) -> frozenset[str]:
        return frozenset((*self.variable_fields, *self.invariant_fields))


@dataclass(frozen=True)
class WorkCostEnvironment:
    target_arch: str
    gpu_name: str
    sm_clock_mhz: int
    clock_lock_state: str
    physical_sm_count: int
    tilelang_version: str

    def __post_init__(self) -> None:
        if not self.target_arch or not self.gpu_name or not self.tilelang_version:
            raise ValueError("Work cost environment identity cannot be empty")
        if (
            type(self.sm_clock_mhz) is not int
            or type(self.physical_sm_count) is not int
            or self.sm_clock_mhz <= 0
            or self.physical_sm_count <= 0
        ):
            raise ValueError("Work cost environment hardware values must be positive")
        if self.clock_lock_state != "locked":
            raise ValueError("Work cost environment must report a locked SM clock")


@dataclass(frozen=True)
class WorkCalibrationModel:
    calibration_id: str
    component_id: str
    model_kind: ModelKind
    logical_resources: tuple[str, ...]
    selector_fields: JsonFields
    variable_fields: tuple[str, ...]
    invariant_fields: tuple[str, ...]
    invariant_claim: str
    parameters: JsonFields
    parameter_projection: JsonFields
    source_id: str
    context_contract_id: str
    validity: JsonFields = ()
    validity_projection: JsonFields = ()

    def __post_init__(self) -> None:
        if (
            not self.calibration_id
            or not self.component_id
            or not self.source_id
            or not self.context_contract_id
        ):
            raise ValueError("calibration model identity cannot be empty")
        if self.model_kind not in {
            "tensor_workload",
            "transfer_bandwidth",
            "pointwise_operation_mix",
            "reduction_workload",
        }:
            raise ValueError(f"unknown Work calibration model {self.model_kind!r}")
        if not self.logical_resources or len(self.logical_resources) != len(
            set(self.logical_resources)
        ):
            raise ValueError("calibration logical resources must be non-empty/unique")
        object.__setattr__(self, "selector_fields", _fields(self.selector_fields))
        object.__setattr__(self, "parameters", _fields(self.parameters))
        object.__setattr__(
            self, "parameter_projection", _fields(self.parameter_projection)
        )
        object.__setattr__(self, "validity", _fields(self.validity))
        object.__setattr__(
            self, "validity_projection", _fields(self.validity_projection)
        )
        for label, values in (
            ("variable_fields", self.variable_fields),
            ("invariant_fields", self.invariant_fields),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"{label} cannot contain duplicates")
        selector_names = set(_mapping(self.selector_fields))
        variable_names = set(self.variable_fields)
        invariant_names = set(self.invariant_fields)
        if (
            (selector_names & variable_names)
            or (selector_names & invariant_names)
            or (variable_names & invariant_names)
        ):
            raise ValueError("selector, variable and invariant fields must be disjoint")
        if invariant_names and not self.invariant_claim:
            raise ValueError("invariant key fields require an auditable claim")
        if set(_mapping(self.parameters)) != set(_mapping(self.parameter_projection)):
            raise ValueError(
                "every model parameter requires exactly one source projection"
            )
        if set(_mapping(self.validity)) != set(_mapping(self.validity_projection)):
            raise ValueError(
                "every model validity field requires exactly one source projection"
            )

    @property
    def consumed_key_fields(self) -> frozenset[str]:
        return frozenset(
            (
                *_mapping(self.selector_fields),
                *self.variable_fields,
                *self.invariant_fields,
            )
        )


@dataclass(frozen=True)
class WorkCostProfile:
    schema_version: str
    profile_id: str
    target_arch: str
    gpu_name: str
    sm_clock_mhz: int
    clock_lock_state: str
    physical_sm_count: int
    tilelang_versions: tuple[str, ...]
    sources: tuple[CalibrationSource, ...]
    context_contracts: tuple[CostContextContract, ...]
    models: tuple[WorkCalibrationModel, ...]
    profile_digest: str
    source_path: str

    def __post_init__(self) -> None:
        if self.schema_version != "tl.work-cost-profile/v1":
            raise ValueError("unsupported Work cost profile schema")
        if not self.profile_id or not self.target_arch or not self.gpu_name:
            raise ValueError("Work cost profile identity cannot be empty")
        if self.sm_clock_mhz <= 0 or self.physical_sm_count <= 0:
            raise ValueError("Work cost profile hardware values must be positive")
        if self.clock_lock_state != "locked":
            raise ValueError("the v1 H200 profile requires a locked SM clock")
        source_ids = tuple(item.source_id for item in self.sources)
        context_ids = tuple(item.contract_id for item in self.context_contracts)
        model_ids = tuple(item.calibration_id for item in self.models)
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("calibration source IDs must be unique")
        if len(model_ids) != len(set(model_ids)):
            raise ValueError("calibration model IDs must be unique")
        if not context_ids or len(context_ids) != len(set(context_ids)):
            raise ValueError("context contract IDs must be non-empty/unique")
        unknown = sorted({item.source_id for item in self.models} - set(source_ids))
        if unknown:
            raise ValueError(f"calibration models reference unknown sources: {unknown}")
        unknown_contexts = sorted(
            {item.context_contract_id for item in self.models} - set(context_ids)
        )
        if unknown_contexts:
            raise ValueError(
                f"calibration models reference unknown context contracts: {unknown_contexts}"
            )
        if len(self.profile_digest) != 64:
            raise ValueError("Work cost profile requires a SHA-256 digest")

    def source(self, source_id: str) -> CalibrationSource:
        for item in self.sources:
            if item.source_id == source_id:
                return item
        raise KeyError(source_id)

    def context_contract(self, contract_id: str) -> CostContextContract:
        for item in self.context_contracts:
            if item.contract_id == contract_id:
                return item
        raise KeyError(contract_id)

    def validate_environment(self, environment: WorkCostEnvironment) -> None:
        mismatches: list[str] = []
        if normalize_target_arch(environment.target_arch) != normalize_target_arch(
            self.target_arch
        ):
            mismatches.append("target architecture")
        if environment.gpu_name != self.gpu_name:
            mismatches.append("GPU name")
        if environment.sm_clock_mhz != self.sm_clock_mhz:
            mismatches.append("SM clock")
        if environment.clock_lock_state != self.clock_lock_state:
            mismatches.append("clock lock state")
        if environment.physical_sm_count != self.physical_sm_count:
            mismatches.append("physical SM count")
        version = environment.tilelang_version.split("+", 1)[0]
        if self.tilelang_versions and version not in self.tilelang_versions:
            mismatches.append("TileLang version")
        if mismatches:
            raise ValueError(
                "Work cost profile is incompatible with the environment: "
                + ", ".join(mismatches)
            )


def _source_payload(profile_dir: Path, spec: Mapping[str, Any]) -> tuple[str, Any]:
    source_path = (profile_dir / str(spec["path"])).resolve()
    if not source_path.is_file():
        raise ValueError(f"calibration source does not exist: {source_path}")
    payload = json.loads(source_path.read_text(encoding="utf-8"))
    digest = content_digest(payload)
    if digest != spec["payload_digest"]:
        raise ValueError(
            f"calibration source digest mismatch for {spec['source_id']}: "
            f"expected {spec['payload_digest']}, got {digest}"
        )
    return digest, payload


def _json_pointer(value: Any, pointer: str) -> Any:
    if pointer == "":
        return value
    if not pointer.startswith("/"):
        raise ValueError(f"JSON pointer must start with '/': {pointer!r}")
    current = value
    for raw in pointer[1:].split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if type(current) is dict:
            if token not in current:
                raise ValueError(f"JSON pointer {pointer!r} does not exist")
            current = current[token]
        elif type(current) is list and token.isdigit():
            index = int(token)
            if index >= len(current):
                raise ValueError(f"JSON pointer {pointer!r} is out of range")
            current = current[index]
        else:
            raise ValueError(f"JSON pointer {pointer!r} crosses a scalar")
    return current


def load_work_cost_profile(path: str | Path) -> WorkCostProfile:
    """Load a profile and verify both its envelope and referenced payloads."""

    profile_path = Path(path).expanduser().resolve()
    raw = json.loads(profile_path.read_text(encoding="utf-8"))
    declared = raw.get("profile_digest")
    digest = content_digest(
        {key: value for key, value in raw.items() if key != "profile_digest"}
    )
    if declared != digest:
        raise ValueError(
            f"Work cost profile digest mismatch: expected {declared}, got {digest}"
        )
    source_specs = tuple(raw.get("sources", ()))
    sources_list: list[CalibrationSource] = []
    source_payloads: dict[str, Any] = {}
    source_digests: dict[str, str] = {}
    for item in source_specs:
        payload_digest, payload = _source_payload(profile_path.parent, item)
        sources_list.append(
            CalibrationSource(
                source_id=item["source_id"],
                path=item["path"],
                payload_digest=payload_digest,
                timing_source=item["timing_source"],
                provenance=_fields(item.get("provenance", {})),
            )
        )
        source_payloads[item["source_id"]] = payload
        source_digests[item["source_id"]] = payload_digest
    sources = tuple(sources_list)
    held_out_source_ids = {
        source.source_id
        for source in sources
        if dict(source.provenance).get("kind") == "held_out_validation"
    }
    for source_id, payload in source_payloads.items():
        if type(payload) is not dict or "input_sources" not in payload:
            continue
        inputs = payload["input_sources"]
        if type(inputs) is not dict or any(
            type(name) is not str or type(digest) is not str
            for name, digest in inputs.items()
        ):
            raise TypeError(f"calibration source {source_id!r} has malformed inputs")
        if source_id in inputs:
            raise ValueError(f"calibration source {source_id!r} depends on itself")
        leaked_validation = sorted(set(inputs) & held_out_source_ids)
        if leaked_validation:
            raise ValueError(
                f"calibration source {source_id!r} consumes held-out validation "
                f"sources: {leaked_validation}"
            )
        for input_id, expected_digest in inputs.items():
            if input_id not in source_digests:
                raise ValueError(
                    f"calibration source {source_id!r} references unknown input "
                    f"{input_id!r}"
                )
            if source_digests[input_id] != expected_digest:
                raise ValueError(
                    f"calibration source {source_id!r} input digest mismatch for "
                    f"{input_id!r}"
                )
    context_contracts = tuple(
        CostContextContract(
            contract_id=item["contract_id"],
            variable_fields=tuple(item.get("variable_fields", ())),
            invariant_fields=tuple(item.get("invariant_fields", ())),
            invariant_claim=item.get("invariant_claim", ""),
        )
        for item in raw.get("context_contracts", ())
    )
    models_list: list[WorkCalibrationModel] = []
    for item in raw.get("models", ()):
        projection = item.get("parameter_projection", {})
        if type(projection) is not dict:
            raise TypeError("model parameter_projection must be an object")
        source_id = item["source_id"]
        if source_id not in source_payloads:
            raise ValueError(f"model references unknown source {source_id!r}")
        if source_id in held_out_source_ids:
            raise ValueError(
                f"model {item['calibration_id']!r} consumes held-out validation"
            )
        projected_parameters = {
            name: _json_pointer(source_payloads[source_id], pointer)
            for name, pointer in projection.items()
        }
        if _freeze(projected_parameters) != _freeze(item["parameters"]):
            raise ValueError(
                f"model parameters differ from source projection: "
                f"{item['calibration_id']}"
            )
        validity_projection = item.get("validity_projection", {})
        if type(validity_projection) is not dict:
            raise TypeError("model validity_projection must be an object")
        projected_validity = {
            name: _json_pointer(source_payloads[source_id], pointer)
            for name, pointer in validity_projection.items()
        }
        if _freeze(projected_validity) != _freeze(item.get("validity", {})):
            raise ValueError(
                f"model validity differs from source projection: "
                f"{item['calibration_id']}"
            )
        models_list.append(
            WorkCalibrationModel(
                calibration_id=item["calibration_id"],
                component_id=item["component_id"],
                model_kind=item["model_kind"],
                logical_resources=tuple(item["logical_resources"]),
                selector_fields=_fields(item.get("selector_fields", {})),
                variable_fields=tuple(item.get("variable_fields", ())),
                invariant_fields=tuple(item.get("invariant_fields", ())),
                invariant_claim=item.get("invariant_claim", ""),
                parameters=_fields(item["parameters"]),
                parameter_projection=_fields(projection),
                source_id=source_id,
                context_contract_id=item["context_contract_id"],
                validity=_fields(item.get("validity", {})),
                validity_projection=_fields(validity_projection),
            )
        )
    models = tuple(models_list)
    target = raw["target"]
    return WorkCostProfile(
        schema_version=raw["schema_version"],
        profile_id=raw["profile_id"],
        target_arch=target["target_arch"],
        gpu_name=target["gpu_name"],
        sm_clock_mhz=int(target["sm_clock_mhz"]),
        clock_lock_state=target["clock_lock_state"],
        physical_sm_count=int(target["physical_sm_count"]),
        tilelang_versions=tuple(
            raw.get("compatibility", {}).get("tilelang_versions", ())
        ),
        sources=sources,
        context_contracts=context_contracts,
        models=models,
        profile_digest=digest,
        source_path=str(profile_path),
    )


def default_work_cost_profile_path(
    profile_id: str = "h200-sm90a-1500mhz-work-v1",
) -> Path:
    """Locate a packaged Work-cost profile in a checkout or installed wheel."""

    candidates = (
        Path(__file__).resolve().parents[4] / "calibration_packs" / profile_id,
        Path(__file__).resolve().parents[3]
        / "share"
        / "tilesight-for-tilelang"
        / "calibration_packs"
        / profile_id,
        Path(sys.prefix)
        / "share"
        / "tilesight-for-tilelang"
        / "calibration_packs"
        / profile_id,
    )
    for directory in candidates:
        manifest = directory / "manifest.json"
        if manifest.is_file():
            return manifest
    raise FileNotFoundError(
        f"Work cost profile {profile_id!r} is not present in checkout or installation"
    )


@dataclass(frozen=True)
class WorkCostContext:
    wave_kind: str
    physical_sm_count: int
    logical_slot_count: int
    active_physical_sms: int
    active_logical_slots: int
    resident_work_units_per_slot: int
    work_units: int
    topology: JsonFields
    estimate_scope: Literal["official_wave", "calibration_reference"]

    def __post_init__(self) -> None:
        for name in (
            "physical_sm_count",
            "logical_slot_count",
            "active_physical_sms",
            "active_logical_slots",
            "resident_work_units_per_slot",
            "work_units",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.active_physical_sms > self.physical_sm_count:
            raise ValueError("active physical SMs exceed the device SM count")
        if self.active_logical_slots > self.logical_slot_count:
            raise ValueError("active logical slots exceed total logical slots")
        object.__setattr__(self, "topology", _fields(self.topology))

    @classmethod
    def reference(cls, profile: WorkCostProfile) -> WorkCostContext:
        return cls(
            wave_kind="full",
            physical_sm_count=profile.physical_sm_count,
            logical_slot_count=profile.physical_sm_count,
            active_physical_sms=profile.physical_sm_count,
            active_logical_slots=profile.physical_sm_count,
            resident_work_units_per_slot=1,
            work_units=profile.physical_sm_count,
            topology=(("kind", "calibration_reference"),),
            estimate_scope="calibration_reference",
        )

    @classmethod
    def from_official(cls, context: Any) -> WorkCostContext:
        topology = context.topology
        topology_fields = {
            "kind": topology.kind,
            "cluster_size": topology.cluster_size,
            "tma_multicast": topology.tma_multicast,
            "operand_plan": tuple(topology.operand_plan),
            "peer_smem_resources": tuple(topology.peer_smem_resources),
        }
        return cls(
            wave_kind=context.wave_kind,
            physical_sm_count=context.physical_sm_count,
            logical_slot_count=context.logical_slot_count,
            active_physical_sms=context.active_physical_sms,
            active_logical_slots=context.active_logical_slots,
            resident_work_units_per_slot=context.resident_work_units_per_slot,
            work_units=context.work_units,
            topology=_fields(topology_fields),
            estimate_scope="official_wave",
        )


@dataclass(frozen=True)
class ResourceCostEvidence:
    resource: str
    service_time_s: float
    offset_s: float = 0.0

    def __post_init__(self) -> None:
        _require_positive("resource service time", self.service_time_s)
        _require_positive("resource offset", self.offset_s, allow_zero=True)


@dataclass(frozen=True)
class PhaseCostEvidence:
    phase_id: str
    latency_s: float
    resources: tuple[ResourceCostEvidence, ...]
    calibration_id: str
    component_id: str
    profile_id: str
    profile_digest: str
    source_id: str
    payload_digest: str
    estimate_scope: str
    key_digest: str
    context_digest: str
    supporting_calibration_ids: tuple[str, ...] = ()
    supporting_source_evidence: tuple[tuple[str, str], ...] = ()
    memory_demand_digest: str | None = None
    memory_hierarchy_evidence_digests: tuple[str, ...] = ()
    shared_memory_evidence_digests: tuple[str, ...] = ()
    memory_capacity_digest: str | None = None
    evidence_schema_version: Literal[
        "phase-cost-evidence/v1", "phase-cost-evidence/v2"
    ] = "phase-cost-evidence/v1"
    resource_provenance: tuple[ResourceCostProvenance, ...] = ()
    local_completion: LocalCompletionContribution | None = None

    def __post_init__(self) -> None:
        _require_positive("phase latency", self.latency_s)
        if not self.resources:
            raise ValueError("phase cost evidence requires resource service")
        resource_names = tuple(item.resource for item in self.resources)
        if len(resource_names) != len(set(resource_names)):
            raise ValueError("phase cost evidence resources must be unique")
        if max(item.offset_s + item.service_time_s for item in self.resources) > (
            self.latency_s + 1e-18
        ):
            raise ValueError("resource interval exceeds completion latency")
        if len(self.supporting_calibration_ids) != len(
            set(self.supporting_calibration_ids)
        ):
            raise ValueError("supporting calibration IDs must be unique")
        source_ids = tuple(item[0] for item in self.supporting_source_evidence)
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("supporting calibration sources must be unique")
        if any(
            len(digest) != 64 for _source_id, digest in self.supporting_source_evidence
        ):
            raise ValueError("supporting calibration payload digest is invalid")
        memory_enabled = self.memory_demand_digest is not None
        if memory_enabled != bool(self.memory_hierarchy_evidence_digests) or (
            memory_enabled != (self.memory_capacity_digest is not None)
        ):
            raise ValueError(
                "memory demand, hierarchy evidence and capacity must appear together"
            )
        memory_digests = (
            *((self.memory_demand_digest,) if self.memory_demand_digest else ()),
            *self.memory_hierarchy_evidence_digests,
            *self.shared_memory_evidence_digests,
            *((self.memory_capacity_digest,) if self.memory_capacity_digest else ()),
        )
        if len(self.memory_hierarchy_evidence_digests) != len(
            set(self.memory_hierarchy_evidence_digests)
        ):
            raise ValueError("memory hierarchy evidence digests must be unique")
        if len(self.shared_memory_evidence_digests) != len(
            set(self.shared_memory_evidence_digests)
        ):
            raise ValueError("shared-memory evidence digests must be unique")
        if any(len(item) != 64 for item in memory_digests):
            raise ValueError("memory cost digest is invalid")
        if self.evidence_schema_version not in {
            "phase-cost-evidence/v1",
            "phase-cost-evidence/v2",
        }:
            raise ValueError("unknown phase cost evidence schema")
        if self.evidence_schema_version == "phase-cost-evidence/v1":
            if self.resource_provenance or self.local_completion is not None:
                raise ValueError("legacy phase cost evidence cannot claim provenance")
        else:
            if self.local_completion is None:
                raise ValueError("v2 phase cost evidence requires local completion")
            if not self.resource_provenance:
                raise ValueError("v2 phase cost evidence requires resource provenance")
            provenance_names = tuple(item.resource for item in self.resource_provenance)
            if len(provenance_names) != len(set(provenance_names)):
                raise ValueError("resource cost provenance must be unique")
            if resource_names != provenance_names:
                raise ValueError(
                    "resource cost evidence and provenance must correspond in order"
                )
            if any(
                item.completion_relation != "blocking"
                for item in self.resource_provenance
            ):
                raise ValueError("phase evidence can contain only blocking resources")
            if any(
                resource.offset_s != provenance.offset_s
                for resource, provenance in zip(
                    self.resources, self.resource_provenance, strict=True
                )
            ):
                raise ValueError("resource offset and provenance binding disagree")
            expected_latency = max(
                self.local_completion.latency_s,
                *(item.offset_s + item.service_time_s for item in self.resources),
            )
            if abs(self.latency_s - expected_latency) > 1e-18:
                raise ValueError("phase latency cannot be reproduced from v2 evidence")
            if self.calibration_id == self.local_completion.calibration_id:
                raise ValueError(
                    "composed phase result cannot be owned by local completion"
                )

    def __adapter_json__(self) -> dict[str, Any]:
        """Return the version-aware payload used by the public serializer."""

        return phase_cost_evidence_payload(self)


def phase_cost_evidence_from_blocking_projection(
    projection: BlockingPhaseCostProjection,
    *,
    phase_id: str,
    component_id: str,
    profile_id: str,
    profile_digest: str,
    estimate_scope: str,
    key_digest: str,
    context_digest: str,
    composition_policy_id: str,
    composition_source_id: str,
    composition_payload_digest: str,
    supporting_calibration_ids: tuple[str, ...] = (),
    supporting_source_evidence: tuple[tuple[str, str], ...] = (),
    memory_demand_digest: str | None = None,
    memory_hierarchy_evidence_digests: tuple[str, ...] = (),
    shared_memory_evidence_digests: tuple[str, ...] = (),
    memory_capacity_digest: str | None = None,
) -> PhaseCostEvidence:
    """Build attributed v2 evidence from a blocking transfer projection."""

    if type(projection) is not BlockingPhaseCostProjection:
        raise TypeError(
            "only a blocking projection can become TileSight PhaseCostEvidence"
        )
    return PhaseCostEvidence(
        phase_id=phase_id,
        latency_s=projection.latency_s,
        resources=tuple(
            ResourceCostEvidence(
                item.resource,
                item.service_time_s,
                item.offset_s,
            )
            for item in projection.resource_services
        ),
        calibration_id=composition_policy_id,
        component_id=component_id,
        profile_id=profile_id,
        profile_digest=profile_digest,
        source_id=composition_source_id,
        payload_digest=composition_payload_digest,
        estimate_scope=estimate_scope,
        key_digest=key_digest,
        context_digest=context_digest,
        supporting_calibration_ids=supporting_calibration_ids,
        supporting_source_evidence=supporting_source_evidence,
        memory_demand_digest=memory_demand_digest,
        memory_hierarchy_evidence_digests=memory_hierarchy_evidence_digests,
        shared_memory_evidence_digests=shared_memory_evidence_digests,
        memory_capacity_digest=memory_capacity_digest,
        evidence_schema_version="phase-cost-evidence/v2",
        resource_provenance=projection.resource_provenance,
        local_completion=projection.local_completion,
    )


def phase_cost_evidence_to_tilesight_timing(evidence: PhaseCostEvidence) -> Any:
    """Project one validated evidence record to the official TileSight API."""

    from tilesight.tilesight_new_api import ResourceTiming, Timing

    return Timing(
        latency=evidence.latency_s,
        resources=tuple(
            ResourceTiming(
                resource=item.resource,
                service_time=item.service_time_s,
                offset=item.offset_s,
            )
            for item in evidence.resources
        ),
    )


def _direct_access_phase_evidence(
    *,
    phase_id: str,
    model: WorkCalibrationModel,
    profile: WorkCostProfile,
    context: WorkCostContext,
    key_digest: str,
    base_latency_s: float,
    base_services: Mapping[str, float],
    direct: Any,
) -> PhaseCostEvidence:
    """Compose pointwise compute with one formal direct-store contribution."""

    contribution = direct.contribution
    direct_service_names = {
        item.resource
        for item in contribution.resource_services
        if item.completion_relation == "blocking"
    }
    if direct_service_names & set(base_services):
        raise ValueError("direct-store service duplicates a base phase resource")
    source = profile.source(model.source_id)
    composition_payload = {
        "schema_version": "tilelang.phase-cost-composition/v2",
        "policy": "max_local_completion_and_blocking_resources",
        "base_calibration_id": model.calibration_id,
        "direct_pack_digest": direct.pack_digest,
        "completion_policy": direct.completion_policy,
    }
    composition_digest = content_digest(composition_payload)
    local = LocalCompletionContribution(
        latency_s=max(base_latency_s, contribution.local_completion.latency_s),
        calibration_id="tilelang.local-completion.max.v1",
        source_id="tilelang.phase-cost-composer.v2",
        payload_digest=composition_digest,
        assumptions=(
            "base_compute_and_direct_store_overlap",
            f"direct_store_policy:{direct.completion_policy}",
        ),
    )
    base_owner = EvidenceOwner(
        model_id="tilelang.resource-completion.blocking.v1",
        source_id="tilelang.phase-resource-order.v1",
        payload_digest=content_digest(
            {
                "schema_version": "tilelang.resource-completion/v1",
                "relation": "blocking",
                "offset_s": 0.0,
            }
        ),
        assumptions=("phase_resource_blocks_local_completion",),
    )
    service_records = [
        (
            resource,
            float(service_time),
            ResourceCostProvenance(
                resource=resource,
                calibration_id=model.calibration_id,
                source_id=source.source_id,
                payload_digest=source.payload_digest,
                assumptions=("base_workload_resource_service",),
                completion_relation="blocking",
                offset_s=0.0,
                completion_owner=base_owner,
            ),
        )
        for resource, service_time in base_services.items()
    ]
    service_records.extend(
        (
            item.resource,
            item.service_time_s,
            ResourceCostProvenance(
                resource=item.resource,
                calibration_id=item.calibration_id,
                source_id=item.source_id,
                payload_digest=item.payload_digest,
                assumptions=item.assumptions,
                completion_relation=item.completion_relation,
                offset_s=item.offset_s,
                completion_owner=item.completion_owner,
                upstream_service_owners=item.upstream_service_owners,
                upstream_completion_owners=item.upstream_completion_owners,
            ),
        )
        for item in contribution.resource_services
        if item.completion_relation == "blocking"
    )
    service_records.sort(key=lambda item: item[0])
    resources = tuple(
        ResourceCostEvidence(resource, service_time, provenance.offset_s)
        for resource, service_time, provenance in service_records
    )
    provenance = tuple(item[2] for item in service_records)
    if not resources:
        raise ValueError("direct-store phase lacks a blocking issue resource")
    latency_s = max(
        local.latency_s,
        *(item.offset_s + item.service_time_s for item in resources),
    )
    context_digest = content_digest(context)
    supporting_calibrations = tuple(
        dict.fromkeys(
            (
                model.calibration_id,
                contribution.local_completion.calibration_id,
                *(item.calibration_id for item in contribution.resource_services),
            )
        )
    )
    supporting_sources = tuple(
        dict.fromkeys(
            (
                (source.source_id, source.payload_digest),
                (
                    contribution.local_completion.source_id,
                    contribution.local_completion.payload_digest,
                ),
                *(
                    (item.source_id, item.payload_digest)
                    for item in contribution.resource_services
                ),
            )
        )
    )
    return PhaseCostEvidence(
        phase_id=phase_id,
        latency_s=latency_s,
        resources=resources,
        calibration_id="tilelang.phase-cost.compose.max.v2",
        component_id=model.component_id,
        profile_id=profile.profile_id,
        profile_digest=profile.profile_digest,
        source_id="tilelang.phase-cost-composer.v2",
        payload_digest=composition_digest,
        estimate_scope=context.estimate_scope,
        key_digest=key_digest,
        context_digest=context_digest,
        supporting_calibration_ids=supporting_calibrations,
        supporting_source_evidence=supporting_sources,
        memory_demand_digest=direct.memory_demand_digest,
        memory_hierarchy_evidence_digests=(
            direct.memory_hierarchy_evidence_digests
        ),
        shared_memory_evidence_digests=direct.shared_memory_evidence_digests,
        memory_capacity_digest=direct.memory_capacity_digest,
        evidence_schema_version="phase-cost-evidence/v2",
        resource_provenance=provenance,
        local_completion=local,
    )


def phase_cost_evidence_payload(evidence: PhaseCostEvidence) -> dict[str, Any]:
    """Return a stable wire payload while preserving the historical v1 shape."""

    payload: dict[str, Any] = {
        "phase_id": evidence.phase_id,
        "latency_s": evidence.latency_s,
        "resources": tuple(
            {
                "resource": item.resource,
                "service_time_s": item.service_time_s,
                "offset_s": item.offset_s,
            }
            for item in evidence.resources
        ),
        "calibration_id": evidence.calibration_id,
        "component_id": evidence.component_id,
        "profile_id": evidence.profile_id,
        "profile_digest": evidence.profile_digest,
        "source_id": evidence.source_id,
        "payload_digest": evidence.payload_digest,
        "estimate_scope": evidence.estimate_scope,
        "key_digest": evidence.key_digest,
        "context_digest": evidence.context_digest,
        "supporting_calibration_ids": evidence.supporting_calibration_ids,
        "supporting_source_evidence": evidence.supporting_source_evidence,
        "memory_demand_digest": evidence.memory_demand_digest,
        "memory_hierarchy_evidence_digests": (
            evidence.memory_hierarchy_evidence_digests
        ),
        "shared_memory_evidence_digests": evidence.shared_memory_evidence_digests,
        "memory_capacity_digest": evidence.memory_capacity_digest,
    }
    if evidence.evidence_schema_version == "phase-cost-evidence/v2":
        payload["evidence_schema_version"] = evidence.evidence_schema_version
        assert evidence.local_completion is not None
        payload["local_completion"] = {
            "latency_s": evidence.local_completion.latency_s,
            "calibration_id": evidence.local_completion.calibration_id,
            "source_id": evidence.local_completion.source_id,
            "payload_digest": evidence.local_completion.payload_digest,
            "assumptions": evidence.local_completion.assumptions,
        }
        payload["resource_provenance"] = tuple(
            {
                "resource": item.resource,
                "calibration_id": item.calibration_id,
                "source_id": item.source_id,
                "payload_digest": item.payload_digest,
                "assumptions": item.assumptions,
                "completion_relation": item.completion_relation,
                "offset_s": item.offset_s,
                "completion_owner": {
                    "model_id": item.completion_owner.model_id,
                    "source_id": item.completion_owner.source_id,
                    "payload_digest": item.completion_owner.payload_digest,
                    "assumptions": item.completion_owner.assumptions,
                },
                "upstream_service_owners": tuple(
                    {
                        "model_id": owner.model_id,
                        "source_id": owner.source_id,
                        "payload_digest": owner.payload_digest,
                        "assumptions": owner.assumptions,
                    }
                    for owner in item.upstream_service_owners
                ),
                "upstream_completion_owners": tuple(
                    {
                        "model_id": owner.model_id,
                        "source_id": owner.source_id,
                        "payload_digest": owner.payload_digest,
                        "assumptions": owner.assumptions,
                    }
                    for owner in item.upstream_completion_owners
                ),
            }
            for item in evidence.resource_provenance
        )
    return payload


@dataclass(frozen=True)
class PhaseCostResolution:
    phase_id: str
    status: CostResolutionStatus
    evidence: PhaseCostEvidence | None = None
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        if (self.status == "complete") != (self.evidence is not None):
            raise ValueError("complete phase cost requires exactly one evidence record")
        if (self.status == "complete") == bool(self.diagnostics):
            raise ValueError("phase cost diagnostics disagree with resolution status")


@dataclass(frozen=True)
class WorkCostCoverageReport:
    request_id: str
    cost_status: CostResolutionStatus
    profile_id: str
    profile_digest: str
    estimate_scope: str
    resolutions: tuple[PhaseCostResolution, ...]
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        phase_ids = tuple(item.phase_id for item in self.resolutions)
        if len(phase_ids) != len(set(phase_ids)):
            raise ValueError("cost coverage phase IDs must be unique")
        expected = (
            "failed"
            if any(item.status == "failed" for item in self.resolutions)
            else "partial"
            if any(item.status == "partial" for item in self.resolutions)
            else "complete"
        )
        if not self.resolutions or self.cost_status != expected:
            raise ValueError("cost coverage status is not derived from its phases")


@dataclass(frozen=True)
class WorkCostCoverageSuite:
    case_id: str
    reports: Mapping[str, WorkCostCoverageReport]

    def __post_init__(self) -> None:
        snapshot = dict(self.reports)
        if any(key != report.request_id for key, report in snapshot.items()):
            raise ValueError("cost suite request mapping differs from report IDs")
        object.__setattr__(self, "reports", MappingProxyType(snapshot))

    def report(self, request_id: str) -> WorkCostCoverageReport:
        return self.reports[request_id]


def _diagnostic(code: str, message: str, *, failed: bool = False) -> Diagnostic:
    return Diagnostic(
        code=code,
        severity="error",
        message=message,
        category="internal" if failed else "unsupported",
        stage="work_cost_resolve",
        boundary="adapter.lowering.work_cost_oracle",
    )


def _official_work_fields(phase: Any) -> tuple[str, float, float, dict[str, Any]]:
    work = phase.work
    attrs = dict(work.attrs)
    return work.kind, float(work.flops), float(work.bytes), attrs


def _validate_phase_against_requirement(
    phase: Any, requirement: CalibrationRequirement
) -> tuple[dict[str, Any], str]:
    if phase.name != requirement.phase_id:
        raise ValueError("official phase name differs from calibration requirement")
    kind, flops, byte_count, attrs = _official_work_fields(phase)
    key = _mapping(requirement.calibration_key_fields)
    identity = {
        "tl.work.kind": kind,
        "tl.work.flops": flops,
        "tl.work.bytes": byte_count,
    }
    for name, observed in identity.items():
        if name not in key or _freeze(observed) != key[name]:
            raise ValueError(f"official Work disagrees with key field {name!r}")
    for name, expected in key.items():
        if name in identity or not name.startswith("tl.work."):
            continue
        if name not in attrs or _freeze(attrs[name]) != expected:
            raise ValueError(f"official Work disagrees with key field {name!r}")
    return key, content_digest(key)


def _validate_context_contract(
    profile: WorkCostProfile,
    model: WorkCalibrationModel,
    requirement: CalibrationRequirement,
) -> None:
    contract = profile.context_contract(model.context_contract_id)
    if contract.consumed_fields != frozenset(requirement.context_fields):
        raise ValueError(
            f"context contract {contract.contract_id!r} does not consume the "
            "complete Stage-4 context"
        )


def _model_match(
    profile: WorkCostProfile,
    requirement: CalibrationRequirement,
    key: Mapping[str, Any],
    *,
    memory_owned: bool = False,
) -> WorkCalibrationModel:
    from tilesight_for_tilelang.model.lowering.components import calibration_contract_for_component

    expected_model_kind = calibration_contract_for_component(requirement.component_id)
    if expected_model_kind is None:
        raise KeyError("component has no registered calibration contract")
    candidates: list[WorkCalibrationModel] = []
    rejection: list[str] = []
    key_names = frozenset(key)
    for model in profile.models:
        if model.component_id != requirement.component_id:
            continue
        if model.model_kind != expected_model_kind:
            rejection.append(
                f"{model.calibration_id}: model kind differs from component contract"
            )
            continue
        pointwise_resources = {"scalar_cuda", "sfu"}
        pointwise_requirement = requirement.component_id.startswith(
            "tilelang.pointwise."
        )
        required_model_resources = tuple(
            item
            for item in requirement.logical_resources
            if (
                (not memory_owned or not item.startswith("memory."))
                and (not pointwise_requirement or item in pointwise_resources)
            )
        )
        if (
            not pointwise_requirement
            and not (memory_owned and model.model_kind == "transfer_bandwidth")
            and model.logical_resources != requirement.logical_resources
        ) or (
            pointwise_requirement
            and not set(required_model_resources).issubset(model.logical_resources)
        ):
            rejection.append(f"{model.calibration_id}: logical resources differ")
            continue
        access_fields = {
            "tl.work.read_bytes",
            "tl.work.write_bytes",
            "tl.work.access_footprints",
        }
        required_model_fields = (
            key_names - access_fields if pointwise_requirement else key_names
        )
        if model.consumed_key_fields != required_model_fields:
            missing = sorted(required_model_fields - model.consumed_key_fields)
            extra = sorted(model.consumed_key_fields - required_model_fields)
            rejection.append(
                f"{model.calibration_id}: key coverage differs "
                f"(missing={missing}, extra={extra})"
            )
            continue
        selectors = _mapping(model.selector_fields)
        mismatched = tuple(
            name for name, expected in selectors.items() if key.get(name) != expected
        )
        if mismatched:
            rejection.append(
                f"{model.calibration_id}: selectors differ {sorted(mismatched)}"
            )
            continue
        candidates.append(model)
    if not candidates:
        reason = "; ".join(rejection) if rejection else "no component model registered"
        raise KeyError(reason)
    if len(candidates) > 1:
        raise ValueError(
            "ambiguous Work calibration models: "
            + ", ".join(item.calibration_id for item in candidates)
        )
    return candidates[0]


def _resource_evidence(
    resources: tuple[str, ...], services: Mapping[str, float]
) -> tuple[ResourceCostEvidence, ...]:
    if set(resources) != set(services):
        raise ValueError("calibration services differ from declared logical resources")
    return tuple(ResourceCostEvidence(name, services[name]) for name in resources)


def _tensor_timing(
    key: Mapping[str, Any], model: WorkCalibrationModel, context: WorkCostContext
) -> tuple[float, dict[str, float]]:
    parameters = _mapping(model.parameters)
    shape = key["tl.work.shape"]
    if len(shape) != 3 or any(type(item) is not int or item <= 0 for item in shape):
        raise ValueError("tensor Work shape must contain three positive integers")
    flops = float(2 * prod(shape))
    if key["tl.work.kind"] != "contraction" or float(key["tl.work.flops"]) != flops:
        raise ValueError("tensor Work identity/FLOPs disagree with its shape")
    if float(key["tl.work.bytes"]) != 0:
        raise ValueError("tensor Work must not carry transfer bytes")
    service = (
        flops
        * context.active_physical_sms
        / _require_positive(
            "device_tensor_flops_per_s", parameters["device_tensor_flops_per_s"]
        )
    )
    reference_flops = _require_positive(
        "reference_flops", parameters["reference_flops"]
    )
    reference_latency = _require_positive(
        "reference_latency_s", parameters["reference_latency_s"]
    )
    latency = max(service, reference_latency * flops / reference_flops)
    return latency, {model.logical_resources[0]: service}


def _transfer_timing(
    key: Mapping[str, Any], model: WorkCalibrationModel, context: WorkCostContext
) -> tuple[float, dict[str, float]]:
    parameters = _mapping(model.parameters)
    amount = _require_positive("request bytes", key["tl.work.request_bytes"])
    if key["tl.work.kind"] != "transfer" or float(key["tl.work.flops"]) != 0:
        raise ValueError("transfer Work identity/FLOPs are invalid")
    if float(key["tl.work.bytes"]) != amount:
        raise ValueError("transfer Work bytes disagree with request bytes")
    bandwidth = _require_positive(
        "device_bandwidth_bytes_per_s", parameters["device_bandwidth_bytes_per_s"]
    )
    startup = _require_positive(
        "transfer startup", parameters.get("startup_s", 0.0), allow_zero=True
    )
    service = startup + amount * context.active_physical_sms / bandwidth
    latency_floor = _require_positive(
        "transfer completion latency floor", parameters["clock_period_s"]
    )
    return max(service, latency_floor), {model.logical_resources[0]: service}


def _operation_category(item: Any) -> str:
    if type(item) is not tuple or len(item) != 4:
        raise ValueError("pointwise expression signature entry is malformed")
    family, op_name, _dtype, count = item
    if type(count) is not int or count <= 0:
        raise ValueError("pointwise expression count must be positive")
    if family == "sfu":
        return f"sfu:{op_name}"
    if family in {"compare", "select_predicate"}:
        return "compare_select"
    if family in {"arithmetic", "conversion", "assignment"}:
        return str(family)
    raise ValueError(f"unregistered pointwise operation family {family!r}")


def _pointwise_timing(
    key: Mapping[str, Any], model: WorkCalibrationModel, context: WorkCostContext
) -> tuple[float, dict[str, float]]:
    parameters = _mapping(model.parameters)
    elements = _require_positive("logical elements", key["tl.work.logical_elements"])
    threads = int(
        _require_positive("semantic threads", key["tl.topology.semantic_threads"])
    )
    signature = key["tl.work.expression_signature"]
    validity = _mapping(model.validity)
    supported_dtypes = set(validity.get("supported_dtypes", ()))
    if key["tl.work.dtype"] not in supported_dtypes:
        raise CalibrationCoverageMiss("pointwise Work dtype is outside model validity")
    supported_sfu = set(validity.get("supported_sfu", ()))
    rates = dict(parameters["device_rates_per_s"])
    latency_coefficients = dict(parameters["cta_latency_s_per_lane_op"])
    resource_ops: dict[str, float] = {}
    latency = _require_positive(
        "pointwise startup", parameters.get("startup_s", 0.0), allow_zero=True
    )
    expected_flops = 0.0
    lane_span = float(ceil(elements / threads))
    for item in signature:
        category = _operation_category(item)
        if item[2] not in supported_dtypes:
            raise CalibrationCoverageMiss(
                "pointwise expression dtype is outside model validity"
            )
        if category.startswith("sfu:") and item[1] not in supported_sfu:
            raise CalibrationCoverageMiss(
                f"SFU operation {item[1]!r} is outside model validity"
            )
        count = float(item[3]) * elements
        if category not in latency_coefficients:
            raise CalibrationCoverageMiss(
                f"missing pointwise latency calibration for {category!r}"
            )
        latency += (
            float(item[3])
            * lane_span
            * _require_positive(
                f"pointwise {category} latency coefficient",
                latency_coefficients[category],
            )
        )
        if item[0] != "assignment":
            expected_flops += count
        resource = "sfu" if category.startswith("sfu:") else "scalar_cuda"
        if resource not in model.logical_resources:
            raise ValueError(f"operation requires undeclared resource {resource!r}")
        resource_ops[resource] = resource_ops.get(resource, 0.0) + count
    services: dict[str, float] = {}
    for resource, operations in resource_ops.items():
        rate = _require_positive(f"{resource} device rate", rates[resource])
        services[resource] = operations * context.active_physical_sms / rate
    if key["tl.work.kind"] != "pointwise":
        raise ValueError("pointwise Work kind is invalid")
    if float(key["tl.work.flops"]) != expected_flops:
        raise ValueError("pointwise Work FLOPs disagree with expression signature")
    _require_positive("pointwise Work bytes", key["tl.work.bytes"], allow_zero=True)
    clock_period = _require_positive("SM clock period", parameters["clock_period_s"])
    if not services:
        # Empty semantic bookkeeping phases still need a finite scheduling
        # token in TileSight.  They carry no modeled throughput demand.
        services[model.logical_resources[0]] = clock_period
    latency = max(
        latency,
        max(services.values()),
        clock_period,
    )
    return latency, services


def _reduction_timing(
    key: Mapping[str, Any], model: WorkCalibrationModel, context: WorkCostContext
) -> tuple[float, dict[str, float]]:
    parameters = _mapping(model.parameters)
    combine = _require_positive(
        "reduction combine count", key["tl.work.combine_count"], allow_zero=True
    )
    finalize = _require_positive(
        "reduction finalize count", key["tl.work.finalize_count"]
    )
    if key["tl.work.kind"] != "reduction":
        raise ValueError("reduction Work kind is invalid")
    if float(key["tl.work.flops"]) != combine or float(key["tl.work.bytes"]) != 0:
        raise ValueError("reduction Work FLOPs/bytes disagree with combine work")
    semantic_threads = int(
        _require_positive("semantic threads", key["tl.topology.semantic_threads"])
    )
    shape = key["tl.work.domain_shape"]
    if (
        type(shape) is not tuple
        or len(shape) < 1
        or any(type(item) is not int or item <= 0 for item in shape)
    ):
        raise ValueError("reduction domain shape must contain positive integers")
    axis = key["tl.work.reduction_axis"]
    if type(axis) is not int or not 0 <= axis < len(shape):
        raise ValueError("reduction axis is outside the domain shape")
    expected_finalize = prod(item for index, item in enumerate(shape) if index != axis)
    expected_combine = expected_finalize * (shape[axis] - 1)
    if combine != expected_combine or finalize != expected_finalize:
        raise ValueError("reduction Work counts disagree with its domain shape")
    axis_models = parameters["axis_models"]
    if type(axis_models) is not tuple:
        raise ValueError("reduction axis calibration table is malformed")
    axis_table = dict(axis_models)
    axis_model = axis_table.get(f"{semantic_threads}:{shape[axis]}")
    if axis_model is None and semantic_threads == int(parameters["reference_threads"]):
        # Backward compatibility for the v1 payload, whose keys implied the
        # single reference thread count.
        axis_model = axis_table.get(str(shape[axis]))
    if axis_model is None:
        raise CalibrationCoverageMiss(
            "reduction (semantic threads, axis extent) pair "
            f"({semantic_threads}, {shape[axis]}) is outside model validity"
        )
    axis_parameters = dict(axis_model)
    startup = _require_positive("reduction startup", axis_parameters["startup_s"])
    latency = startup + (combine + finalize) * _require_positive(
        "reduction workload coefficient",
        axis_parameters["cta_s_per_work_item"],
    )
    rate = _require_positive(
        "reduction device rate", axis_parameters["device_combines_per_s"]
    )
    service = (combine + finalize) * context.active_physical_sms / rate
    if key["tl.work.clear"] is True:
        clear_cta = _require_positive(
            "reduction clear coefficient", parameters["clear_cta_s_per_output"]
        )
        clear_rate = _require_positive(
            "reduction clear device rate", parameters["clear_device_ops_per_s"]
        )
        latency += ceil(finalize / semantic_threads) * clear_cta
        service += finalize * context.active_physical_sms / clear_rate
    service = max(service, 1e-15)
    latency = max(latency, service)
    return latency, {model.logical_resources[0]: service}


def _resolve_model(
    key: Mapping[str, Any], model: WorkCalibrationModel, context: WorkCostContext
) -> tuple[float, dict[str, float]]:
    from tilesight_for_tilelang.model.lowering.components import calibration_contract_for_component

    expected_model_kind = calibration_contract_for_component(model.component_id)
    if expected_model_kind is None or model.model_kind != expected_model_kind:
        raise ValueError("calibration model violates its component contract")
    if model.model_kind == "tensor_workload":
        return _tensor_timing(key, model, context)
    if model.model_kind == "transfer_bandwidth":
        return _transfer_timing(key, model, context)
    if model.model_kind == "pointwise_operation_mix":
        return _pointwise_timing(key, model, context)
    if model.model_kind == "reduction_workload":
        return _reduction_timing(key, model, context)
    raise ValueError(f"unregistered model kind {model.model_kind!r}")


def _pointwise_access_timing(
    key: Mapping[str, Any],
    profile: WorkCostProfile,
    context: WorkCostContext,
) -> tuple[dict[str, float], tuple[WorkCalibrationModel, ...]]:
    """Compose ideal direct LD/ST services from installed transfer slopes."""

    footprints = key.get("tl.work.access_footprints", ())
    if not footprints:
        return {}, ()
    path_by_resource = {
        "hbm_read": ("global", "fragment"),
        "hbm_write": ("fragment", "global"),
        # H200 SMEM capacity is treated as direction-symmetric under the
        # ideal-bank-conflict-free achievable-bound policy.
        "smem_read": ("fragment", "dynamic_shared"),
        "smem_write": ("fragment", "dynamic_shared"),
    }
    bytes_by_resource: dict[str, int] = {}
    for direction, scope, _dtype, amount in footprints:
        prefix = (
            "hbm"
            if scope == "global"
            else "smem"
            if scope in {"shared", "dynamic_shared"}
            else None
        )
        if prefix is None:
            continue
        if type(amount) is not int or amount < 0:
            raise ValueError("pointwise access footprint is not concrete")
        if direction in {"read", "read_write"}:
            resource = f"{prefix}_read"
            bytes_by_resource[resource] = bytes_by_resource.get(resource, 0) + amount
        if direction in {"write", "read_write"}:
            resource = f"{prefix}_write"
            bytes_by_resource[resource] = bytes_by_resource.get(resource, 0) + amount
    services: dict[str, float] = {}
    models: list[WorkCalibrationModel] = []
    for resource, amount in sorted(bytes_by_resource.items()):
        source_scope, target_scope = path_by_resource[resource]
        candidates = tuple(
            item
            for item in profile.models
            if item.model_kind == "transfer_bandwidth"
            and dict(item.selector_fields).get("tl.work.source_scope") == source_scope
            and dict(item.selector_fields).get("tl.work.target_scope") == target_scope
            and dict(item.selector_fields).get("tl.work.engine") == "copy"
        )
        if len(candidates) != 1:
            raise CalibrationCoverageMiss(
                f"direct access service {resource!r} has no unique bandwidth model"
            )
        model = candidates[0]
        parameters = _mapping(model.parameters)
        services[resource] = _require_positive(
            "direct access startup",
            parameters.get("startup_s", 0.0),
            allow_zero=True,
        ) + amount * context.active_physical_sms / _require_positive(
            "direct access device bandwidth",
            parameters["device_bandwidth_bytes_per_s"],
        )
        models.append(model)
    return services, tuple(dict.fromkeys(models))


@dataclass
class _AuditSink:
    resolutions: dict[tuple[str, str], PhaseCostResolution] = field(
        default_factory=dict
    )
    contexts: dict[str, WorkCostContext] = field(default_factory=dict)


class TileLangWorkloadCostOracle:
    """Official TileSight oracle backed only by Stage-4 Work contracts."""

    def __init__(
        self,
        requirements: tuple[CalibrationRequirement, ...],
        profile: WorkCostProfile,
        environment: WorkCostEnvironment,
        *,
        context: WorkCostContext | None = None,
        audit_sink: _AuditSink | None = None,
        memory_cost_provider: Any | None = None,
        direct_access_cost_provider: Any | None = None,
    ) -> None:
        phase_ids = tuple(item.phase_id for item in requirements)
        if len(phase_ids) != len(set(phase_ids)):
            raise ValueError("cost oracle requirements must have unique phase IDs")
        self.requirements = requirements
        self.profile = profile
        self.environment = environment
        profile.validate_environment(environment)
        self.context = context
        self._by_phase = {item.phase_id: item for item in requirements}
        self._audit = audit_sink or _AuditSink()
        self.memory_cost_provider = memory_cost_provider
        self.direct_access_cost_provider = direct_access_cost_provider

    @property
    def effective_context(self) -> WorkCostContext:
        return self.context or WorkCostContext.reference(self.profile)

    def bind_context(self, context: Any) -> TileLangWorkloadCostOracle:
        bound = WorkCostContext.from_official(context)
        if bound.physical_sm_count != self.profile.physical_sm_count:
            raise ValueError(
                "official wave SM count differs from the calibration profile"
            )
        return TileLangWorkloadCostOracle(
            self.requirements,
            self.profile,
            self.environment,
            context=bound,
            audit_sink=self._audit,
            memory_cost_provider=self.memory_cost_provider,
            direct_access_cost_provider=self.direct_access_cost_provider,
        )

    def begin_audit_session(self) -> None:
        """Discard preflight evidence before one official numeric call.

        Stage 5 calls :meth:`coverage` to prove that a request is cost-ready.
        Stage 6 must not present those speculative resolutions as evidence
        consumed by ``lower_periodic`` or ``model_native``.  A fresh sink keeps
        the two statements causally separate while remaining shared by all
        wave-bound views created during the ensuing official call.
        """

        self._audit = _AuditSink()

    def _try_evidence(self, phase: Any) -> PhaseCostResolution:
        phase_id = getattr(phase, "name", "<unknown>")
        requirement = self._by_phase.get(phase_id)
        if requirement is None:
            return PhaseCostResolution(
                phase_id,
                "failed",
                diagnostics=(
                    _diagnostic(
                        "DAG_COST_PHASE_UNKNOWN",
                        f"official phase {phase_id!r} has no calibration requirement",
                        failed=True,
                    ),
                ),
            )
        try:
            key, key_digest = _validate_phase_against_requirement(phase, requirement)
        except (KeyError, TypeError, ValueError) as error:
            return PhaseCostResolution(
                phase_id,
                "failed",
                diagnostics=(
                    _diagnostic(
                        "DAG_COST_WORK_MISMATCH",
                        f"official Work validation failed for {phase_id!r}: {error}",
                        failed=True,
                    ),
                ),
            )
        try:
            model = _model_match(
                self.profile,
                requirement,
                key,
                memory_owned=(
                    self.memory_cost_provider is not None
                    and self.memory_cost_provider.demand(phase_id) is not None
                ),
            )
        except KeyError as error:
            return PhaseCostResolution(
                phase_id,
                "partial",
                diagnostics=(
                    _diagnostic(
                        "DAG_COST_CALIBRATION_MISSING",
                        f"no Work calibration matches {phase_id!r}: {error.args[0]}",
                    ),
                ),
            )
        except ValueError as error:
            return PhaseCostResolution(
                phase_id,
                "failed",
                diagnostics=(
                    _diagnostic(
                        "DAG_COST_COMPOSITION_FAILED",
                        f"Work cost model selection failed for {phase_id!r}: {error}",
                        failed=True,
                    ),
                ),
            )
        try:
            _validate_context_contract(self.profile, model, requirement)
            context = self.effective_context
            latency, services = _resolve_model(key, model, context)
            supporting_models: tuple[WorkCalibrationModel, ...] = ()
            direct_resolution = (
                None
                if self.direct_access_cost_provider is None
                else self.direct_access_cost_provider.resolve(phase_id, context)
            )
            if direct_resolution is not None:
                if model.model_kind != "pointwise_operation_mix":
                    raise ValueError(
                        "direct global store composition requires pointwise Work"
                    )
                return PhaseCostResolution(
                    phase_id,
                    "complete",
                    _direct_access_phase_evidence(
                        phase_id=phase_id,
                        model=model,
                        profile=self.profile,
                        context=context,
                        key_digest=key_digest,
                        base_latency_s=latency,
                        base_services=services,
                        direct=direct_resolution,
                    ),
                )
            memory_resolution = (
                None
                if self.memory_cost_provider is None
                else self.memory_cost_provider.services(
                    phase_id,
                    active_physical_sms=context.active_physical_sms,
                )
            )
            if model.model_kind == "pointwise_operation_mix" and memory_resolution is None:
                access_services, supporting_models = _pointwise_access_timing(
                    key, self.profile, context
                )
                services.update(access_services)
                if access_services:
                    latency = max(latency, *access_services.values())
            memory_demand_digest = None
            memory_hierarchy_evidence_digests: tuple[str, ...] = ()
            shared_memory_evidence_digests: tuple[str, ...] = ()
            memory_capacity_digest = None
            if memory_resolution is not None:
                (
                    hierarchy_services,
                    memory_demand_digest,
                    memory_hierarchy_evidence_digests,
                    shared_memory_evidence_digests,
                ) = memory_resolution
                if model.model_kind == "transfer_bandwidth":
                    parameters = _mapping(model.parameters)
                    startup = _require_positive(
                        "transfer startup",
                        parameters.get("startup_s", 0.0),
                        allow_zero=True,
                    )
                    clock_floor = _require_positive(
                        "transfer completion latency floor",
                        parameters["clock_period_s"],
                    )
                    services = dict(hierarchy_services)
                    latency = max(startup + max(services.values()), clock_floor)
                else:
                    services.update(hierarchy_services)
                    latency = max(latency, max(hierarchy_services.values()))
                memory_capacity_digest = content_digest(
                    self.memory_cost_provider.capacity
                )
            resources = _resource_evidence(tuple(services), services)
            source = self.profile.source(model.source_id)
            context_digest = content_digest(
                {
                    "wave_kind": context.wave_kind,
                    "physical_sm_count": context.physical_sm_count,
                    "logical_slot_count": context.logical_slot_count,
                    "active_physical_sms": context.active_physical_sms,
                    "active_logical_slots": context.active_logical_slots,
                    "resident_work_units_per_slot": context.resident_work_units_per_slot,
                    "work_units": context.work_units,
                    "topology": context.topology,
                    "estimate_scope": context.estimate_scope,
                }
            )
            return PhaseCostResolution(
                phase_id,
                "complete",
                PhaseCostEvidence(
                    phase_id=phase_id,
                    latency_s=latency,
                    resources=resources,
                    calibration_id=model.calibration_id,
                    component_id=model.component_id,
                    profile_id=self.profile.profile_id,
                    profile_digest=self.profile.profile_digest,
                    source_id=source.source_id,
                    payload_digest=source.payload_digest,
                    estimate_scope=context.estimate_scope,
                    key_digest=key_digest,
                    context_digest=context_digest,
                    supporting_calibration_ids=tuple(
                        item.calibration_id for item in supporting_models
                    ),
                    supporting_source_evidence=tuple(
                        (
                            source_id,
                            self.profile.source(source_id).payload_digest,
                        )
                        for source_id in dict.fromkeys(
                            item.source_id for item in supporting_models
                        )
                    ),
                    memory_demand_digest=memory_demand_digest,
                    memory_hierarchy_evidence_digests=(
                        memory_hierarchy_evidence_digests
                    ),
                    shared_memory_evidence_digests=(
                        shared_memory_evidence_digests
                    ),
                    memory_capacity_digest=memory_capacity_digest,
                ),
            )
        except CalibrationCoverageMiss as error:
            return PhaseCostResolution(
                phase_id,
                "partial",
                diagnostics=(
                    _diagnostic(
                        "DAG_COST_CALIBRATION_MISSING",
                        f"Work lies outside installed calibration for "
                        f"{phase_id!r}: {error}",
                    ),
                ),
            )
        except (KeyError, TypeError, ValueError) as error:
            return PhaseCostResolution(
                phase_id,
                "failed",
                diagnostics=(
                    _diagnostic(
                        "DAG_COST_COMPOSITION_FAILED",
                        f"Work cost composition failed for {phase_id!r}: {error}",
                        failed=True,
                    ),
                ),
            )

    def try_resolve_evidence(self, phase: Any) -> PhaseCostResolution:
        context = self.effective_context
        context_digest = content_digest(context)
        identity = (context_digest, phase.name)
        resolution = self._try_evidence(phase)
        if resolution.evidence is not None:
            if resolution.evidence.context_digest != context_digest:
                raise ValueError("cost evidence context digest is inconsistent")
            self._audit.contexts[context_digest] = context
        self._audit.resolutions[identity] = resolution
        return resolution

    def resolve(self, phase: Any) -> Any:
        resolution = self.try_resolve_evidence(phase)
        if resolution.evidence is None:
            diagnostic = resolution.diagnostics[0]
            raise KeyError(f"{diagnostic.code}: {diagnostic.message}")
        evidence = resolution.evidence
        return phase_cost_evidence_to_tilesight_timing(evidence)

    def coverage(
        self, phases: Sequence[Any], *, request_id: str
    ) -> WorkCostCoverageReport:
        resolutions = tuple(self.try_resolve_evidence(phase) for phase in phases)
        status: CostResolutionStatus = (
            "failed"
            if any(item.status == "failed" for item in resolutions)
            else "partial"
            if any(item.status == "partial" for item in resolutions)
            else "complete"
        )
        diagnostics = tuple(
            diagnostic for item in resolutions for diagnostic in item.diagnostics
        )
        return WorkCostCoverageReport(
            request_id=request_id,
            cost_status=status,
            profile_id=self.profile.profile_id,
            profile_digest=self.profile.profile_digest,
            estimate_scope=self.effective_context.estimate_scope,
            resolutions=resolutions,
            diagnostics=diagnostics,
        )

    def audit_resolutions(
        self, *, estimate_scope: str | None = None
    ) -> tuple[PhaseCostResolution, ...]:
        """Return immutable evidence emitted by all bound oracle views.

        ``model_native`` creates wave-bound oracle views through
        :meth:`bind_context`.  They intentionally share the call-scoped audit
        sink created by :meth:`begin_audit_session`, so this accessor is the
        authoritative record of timings consumed by that official call.
        """

        values = tuple(self._audit.resolutions.values())
        if estimate_scope is not None:
            values = tuple(
                item
                for item in values
                if item.evidence is not None
                and item.evidence.estimate_scope == estimate_scope
            )
        return tuple(
            sorted(
                values,
                key=lambda item: (
                    item.phase_id,
                    "" if item.evidence is None else item.evidence.context_digest,
                ),
            )
        )

    def audit_contexts(
        self, *, estimate_scope: str | None = None
    ) -> tuple[WorkCostContext, ...]:
        """Return the concrete contexts corresponding to audit resolution digests."""

        values = tuple(self._audit.contexts.items())
        if estimate_scope is not None:
            values = tuple(
                (digest, context)
                for digest, context in values
                if context.estimate_scope == estimate_scope
            )
        return tuple(context for _digest, context in sorted(values))


__all__ = [
    "CalibrationSource",
    "CostContextContract",
    "PhaseCostEvidence",
    "PhaseCostResolution",
    "ResourceCostEvidence",
    "ResourceCostProvenance",
    "TileLangWorkloadCostOracle",
    "WorkCalibrationModel",
    "WorkCostContext",
    "WorkCostCoverageReport",
    "WorkCostCoverageSuite",
    "WorkCostEnvironment",
    "WorkCostProfile",
    "default_work_cost_profile_path",
    "load_work_cost_profile",
    "phase_cost_evidence_from_blocking_projection",
    "phase_cost_evidence_payload",
    "phase_cost_evidence_to_tilesight_timing",
]
