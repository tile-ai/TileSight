"""Typed Stage-F delta for the frozen adapter-local failure set.

Stage F is deliberately narrower than semantic closure.  It proves that each
Stage-0 adapter-local failure can again produce a concrete PrimFunc and a
structurally complete semantic fact inventory.  It does not claim that opaque
calls are understood, that Work/service/topology is complete, or that a
numeric TileSight artifact exists.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

from ._tileops.entry_provider import (
    PROVIDER_ID,
    PROVIDER_VERSION,
    validate_encoded_entry_candidate,
)
from .contracts import content_digest
from .coverage_contracts import (
    CANONICAL_NATIVE_ROOT_POLICY_DIGEST,
    CANONICAL_NATIVE_ROOT_SELECTOR_KEY,
    KERNEL_LATENCY_CONTRACT,
    AdapterHardFailureOccurrence,
    CompiledKernelKey,
    EntryAttemptKey,
    EntryDisposition,
    EntryDispositionRecord,
    LaunchCardinalityRecord,
    LaunchDisposition,
    LaunchProjectionOwnerKind,
    LaunchProjectionRecord,
    LoweringRequestKey,
    RequestRole,
    RequestScope,
    RequestSubjectResolution,
    SemanticOccurrenceOwnerRecord,
    Stage0Baseline,
    SubjectResolutionStatus,
    SubjectSelectorKind,
    actual_subject_digest,
)
from .coverage_stage0 import (
    LAUNCH_PROJECTOR_ID,
    compiled_semantic_occurrence_key,
    entry_provider_catalog_index,
    project_repeated_block_binding_domains,
)
from .semantic_callees import call_surfaces

STAGEF_DELTA_SCHEMA_VERSION = "tileops-latency-stagef-delta/v2"
STAGEF_CAPTURE_SCHEMA_VERSION = "tileops-latency-stagef-capture/v3"
STAGEF_CAPTURE_PROJECTION_SCHEMA_VERSION = (
    "tileops-latency-stagef-contract-projection/v3"
)
STAGEF_OCCURRENCE_PROJECTOR_ID = "tilesight_for_tilelang.stagef.semantic_occurrence"
STAGEF_OCCURRENCE_PROJECTOR_VERSION = "1"
STAGEF_CALL_REGISTRY_PROJECTOR_ID = "tilesight_for_tilelang.semantic_callees"
STAGEF_CALL_REGISTRY_PROJECTOR_VERSION = "1"
STAGEF_LAUNCH_PROJECTOR_VERSION = "1"
STAGEF_PIPELINE_STAGE_ORDER = (
    "request",
    "semantic",
    "compilation",
    "device",
    "calibration",
    "readiness",
    "model",
)
STAGEF_REQUIRED_PRODUCER_PATHS = frozenset(
    {
        "src/tilesight_for_tilelang/_tileops/entry_provider.py",
        "src/tilesight_for_tilelang/contracts/__init__.py",
        "src/tilesight_for_tilelang/contracts/codec/json.py",
        "src/tilesight_for_tilelang/contracts/codec/vnext.py",
        "src/tilesight_for_tilelang/contracts/core.py",
        "src/tilesight_for_tilelang/contracts/errors.py",
        "src/tilesight_for_tilelang/contracts/relations.py",
        "src/tilesight_for_tilelang/contracts/identity/common.py",
        "src/tilesight_for_tilelang/contracts/identity/kernel.py",
        "src/tilesight_for_tilelang/contracts/source/entry.py",
        "src/tilesight_for_tilelang/contracts/source/normalization.py",
        "src/tilesight_for_tilelang/contracts/schema/common.py",
        "src/tilesight_for_tilelang/contracts/schema/semantic.py",
        "src/tilesight_for_tilelang/contracts/schema/physical.py",
        "src/tilesight_for_tilelang/contracts/schema/graph.py",
        "src/tilesight_for_tilelang/contracts/schema/bundle.py",
        "src/tilesight_for_tilelang/contracts/schema/validation.py",
        "src/tilesight_for_tilelang/contracts/semantics/common.py",
        "src/tilesight_for_tilelang/contracts/semantics/effects.py",
        "src/tilesight_for_tilelang/contracts/semantics/surface.py",
        "src/tilesight_for_tilelang/contracts/semantics/descriptor.py",
        "src/tilesight_for_tilelang/contracts/semantics/occurrence.py",
        "src/tilesight_for_tilelang/contracts/semantics/registration.py",
        "src/tilesight_for_tilelang/model/frontend/entry.py",
        "src/tilesight_for_tilelang/model/frontend/tileops.py",
        "src/tilesight_for_tilelang/model/frontend/ir.py",
        "src/tilesight_for_tilelang/model/frontend/compat.py",
        "src/tilesight_for_tilelang/model/frontend/normalization.py",
        "src/tilesight_for_tilelang/model/semantics/extract.py",
        "src/tilesight_for_tilelang/model/semantics/literals.py",
        "src/tilesight_for_tilelang/model/semantics/registry.py",
        "src/tilesight_for_tilelang/model/semantics/resolution.py",
        "src/tilesight_for_tilelang/model/semantics/catalog/surfaces.py",
        "src/tilesight_for_tilelang/model/semantics/catalog/contexts.py",
        "src/tilesight_for_tilelang/model/semantics/catalog/control.py",
        "src/tilesight_for_tilelang/coverage_contracts.py",
        "src/tilesight_for_tilelang/coverage_stage0.py",
        "src/tilesight_for_tilelang/coverage_stagef.py",
        "src/tilesight_for_tilelang/semantic_callees.py",
        "src/tilesight_for_tilelang/semantic_extractor.py",
        "src/tilesight_for_tilelang/semantic_literals.py",
        "src/tilesight_for_tilelang/vnext_schema.py",
        "tools/build_tileops_latency_stagef_delta.py",
        "tools/run_tileops_latency_stagef_capture.py",
        "tools/tileops_scan_pytest_plugin.py",
        "tools/tileops_stagef_pytest_plugin.py",
    }
)


class StageFRepairKind(str, Enum):
    SIGNATURE_PROJECTION = "signature_projection"
    FLOAT8_LITERAL_CODEC = "float8_literal_codec"
    CALL_SEMANTIC_DESCRIPTOR = "call_semantic_descriptor"
    MMA_POLICY_SELECTION = "mma_policy_selection"


def _require_digest(label: str, value: str) -> None:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")


def _require_text(label: str, value: str) -> None:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{label} must be a non-empty normalized string")


def _wire(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _wire(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_wire(item) for item in value]
    return value


def without_process_local_stable_ids(value: Any) -> Any:
    """Project raw semantic evidence onto its cross-process identity."""

    if isinstance(value, Mapping):
        return {
            str(key): without_process_local_stable_ids(item)
            for key, item in value.items()
            if key != "stable_id"
        }
    if isinstance(value, (tuple, list)):
        return [without_process_local_stable_ids(item) for item in value]
    return value


def stagef_capture_contract_projection(value: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only raw-capture fields that Stage F formally interprets.

    Full readiness payloads and diagnostic messages remain in the external raw
    capture provenance.  Stage F consumes only stage names/statuses; retaining
    unmodeled text inside the identity projection would falsely claim replay
    semantics for it.
    """

    normalized = without_process_local_stable_ids(value)
    if normalized.get("schema_version") != STAGEF_CAPTURE_SCHEMA_VERSION:
        raise ValueError("Stage-F raw capture uses a foreign schema")
    raw_records = normalized.get("records")
    if not isinstance(raw_records, list):
        raise TypeError("Stage-F raw capture records are not a list")
    records = []
    for raw_row in raw_records:
        if not isinstance(raw_row, Mapping):
            raise TypeError("Stage-F raw capture row is not a mapping")
        row = {str(key): item for key, item in raw_row.items()}
        raw_profiles = row.get("candidate_profiles")
        if not isinstance(raw_profiles, list):
            raise TypeError("Stage-F raw candidate profiles are not a list")
        projected_profiles = []
        for raw_profile in raw_profiles:
            if not isinstance(raw_profile, Mapping):
                raise TypeError("Stage-F raw candidate profile is not a mapping")
            raw_stages = raw_profile.get("stages")
            if not isinstance(raw_stages, list):
                raise TypeError("Stage-F raw profile stages are not a list")
            stage_by_name = {
                stage.get("stage"): stage
                for stage in raw_stages
                if isinstance(stage, Mapping)
            }
            if len(stage_by_name) != len(raw_stages) or set(stage_by_name) != set(
                STAGEF_PIPELINE_STAGE_ORDER
            ):
                raise ValueError("Stage-F raw profile stage inventory drifted")
            projected_profiles.append(
                {
                    str(key): item
                    for key, item in raw_profile.items()
                    if key not in {"readiness", "stages"}
                }
                | {
                    "stages": [
                        {
                            "stage": name,
                            "status": stage_by_name[name].get("status"),
                        }
                        for name in STAGEF_PIPELINE_STAGE_ORDER
                    ]
                }
            )
        row["candidate_profiles"] = projected_profiles
        records.append(row)
    records.sort(key=lambda item: str(item.get("kernel_class")))
    return {
        "schema_version": STAGEF_CAPTURE_PROJECTION_SCHEMA_VERSION,
        "source_capture_schema_version": STAGEF_CAPTURE_SCHEMA_VERSION,
        "pytest_exitstatus": normalized.get("pytest_exitstatus"),
        "python_hash_seed": normalized.get("python_hash_seed"),
        "record_count": normalized.get("record_count"),
        "records": records,
    }


def _validate_capture_contract_projection(capture: Mapping[str, Any]) -> None:
    records = capture.get("records")
    if (
        set(capture)
        != {
            "schema_version",
            "source_capture_schema_version",
            "pytest_exitstatus",
            "python_hash_seed",
            "record_count",
            "records",
        }
        or capture.get("schema_version") != STAGEF_CAPTURE_PROJECTION_SCHEMA_VERSION
        or capture.get("source_capture_schema_version") != STAGEF_CAPTURE_SCHEMA_VERSION
        or capture.get("python_hash_seed") != "0"
        or capture.get("pytest_exitstatus") != 0
        or capture.get("record_count") != 13
        or not isinstance(records, list)
        or len(records) != 13
    ):
        raise ValueError("Stage-F capture contract envelope is invalid")
    kernel_classes = [
        item.get("kernel_class") if isinstance(item, Mapping) else None
        for item in records
    ]
    if any(type(item) is not str or not item for item in kernel_classes) or (
        kernel_classes != sorted(kernel_classes)
    ):
        raise ValueError("Stage-F capture records are not canonically ordered")


def _canonical_json(value: Mapping[str, Any]) -> str:
    return json.dumps(
        without_process_local_stable_ids(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def stagef_call_registry_snapshot_digest() -> str:
    return content_digest(
        {
            "projector_id": STAGEF_CALL_REGISTRY_PROJECTOR_ID,
            "projector_version": STAGEF_CALL_REGISTRY_PROJECTOR_VERSION,
            "surfaces": [asdict(item) for item in call_surfaces()],
        }
    )


def _candidate_relation_projection(candidate: Mapping[str, Any]) -> dict[str, Any]:
    """Remove only launch-occurrence identity from a provider candidate."""

    return {
        str(key): without_process_local_stable_ids(value)
        for key, value in candidate.items()
        if key not in {"entry_id", "launch_group_id"}
    }


def _validate_candidate_identity(
    candidate: Mapping[str, Any],
    *,
    discovering_op: str | None,
    launch_group_id: str | None,
    label: str,
) -> None:
    errors = validate_encoded_entry_candidate(
        candidate,
        discovering_op=discovering_op,
        launch_group_id=launch_group_id,
    )
    if errors:
        raise ValueError(f"Stage-F {label} identity is invalid: {errors!r}")


def _signature_projection_evidence(
    candidate: Mapping[str, Any],
) -> Mapping[str, Any]:
    evidence = [
        item
        for item in candidate.get("evidence", ())
        if isinstance(item, Mapping)
        and item.get("kind") == "signature_config_projection"
    ]
    if len(evidence) != 1:
        raise ValueError("Stage-F candidate lacks unique signature projection evidence")
    return evidence[0]


def _validate_signature_projection(
    *, candidate: Mapping[str, Any], frozen_specialization: Mapping[str, Any]
) -> None:
    evidence = _signature_projection_evidence(candidate)
    details = evidence.get("details")
    builder_kwargs = candidate.get("builder_kwargs")
    if not isinstance(details, Mapping) or not isinstance(builder_kwargs, Mapping):
        raise TypeError("Stage-F signature projection evidence is malformed")
    parameter_sources = details.get("parameter_sources")
    ignored = details.get("ignored_config_keys")
    if not isinstance(parameter_sources, Mapping) or not isinstance(ignored, list):
        raise TypeError("Stage-F signature projection relation is incomplete")
    expected_kwargs = {}
    for parameter, source in parameter_sources.items():
        if type(parameter) is not str or type(source) is not str:
            raise TypeError("Stage-F signature projection names must be strings")
        if source not in frozen_specialization:
            raise ValueError(
                "Stage-F binder source is absent from frozen specialization"
            )
        expected_kwargs[parameter] = frozen_specialization[source]
    expected_ignored = sorted(
        set(frozen_specialization) - set(parameter_sources.values())
    )
    if dict(builder_kwargs) != expected_kwargs or sorted(ignored) != expected_ignored:
        raise ValueError(
            "Stage-F binder projection does not preserve frozen specialization"
        )
    source_surface_id = candidate.get("source_surface_id")
    if evidence.get("source_surface_id") != source_surface_id:
        raise ValueError("Stage-F binder evidence names another source surface")


@dataclass(frozen=True)
class StageFSemanticFact:
    """One content-addressed call/access/effect fact and its compiled owner."""

    owner: SemanticOccurrenceOwnerRecord
    canonical_payload: str
    payload_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.owner, SemanticOccurrenceOwnerRecord):
            raise TypeError("Stage-F semantic fact requires a typed owner")
        _require_digest("semantic fact payload digest", self.payload_digest)
        try:
            payload = json.loads(self.canonical_payload)
        except json.JSONDecodeError as error:
            raise ValueError("semantic fact payload is not canonical JSON") from error
        if (
            not isinstance(payload, dict)
            or _canonical_json(payload) != self.canonical_payload
        ):
            raise ValueError("semantic fact payload is not canonically encoded")
        if content_digest(payload) != self.payload_digest:
            raise ValueError("semantic fact payload digest is stale")
        local_field = (
            "operation_id"
            if self.owner.kind is LaunchProjectionOwnerKind.EFFECT_OCCURRENCE
            else "id"
        )
        if payload.get(local_field) != self.owner.local_occurrence_id:
            raise ValueError("semantic fact payload and owner use different local IDs")
        if (
            self.owner.kind is not LaunchProjectionOwnerKind.EFFECT_OCCURRENCE
            and tuple(payload.get("occurrence_ids", ()))
            != self.owner.source_occurrence_ids
        ):
            raise ValueError("semantic fact payload and owner provenance disagree")

    @classmethod
    def build(
        cls,
        *,
        owner: SemanticOccurrenceOwnerRecord,
        payload: Mapping[str, Any],
    ) -> StageFSemanticFact:
        canonical_payload = _canonical_json(payload)
        return cls(
            owner=owner,
            canonical_payload=canonical_payload,
            payload_digest=content_digest(json.loads(canonical_payload)),
        )

    @property
    def digest(self) -> str:
        return content_digest(
            {
                "schema_version": "tileops-stagef-semantic-fact/v1",
                "owner_digest": self.owner.occurrence_digest,
                "payload_digest": self.payload_digest,
            }
        )


@dataclass(frozen=True)
class StageFRequestSemanticMembership:
    """Full-native membership awaiting request-scoped semantic closure in Stage B."""

    request_digest: str
    call_occurrence_digests: tuple[str, ...]
    access_occurrence_digests: tuple[str, ...]
    effect_occurrence_digests: tuple[str, ...]
    support_status: str
    evidence_digest: str

    def __post_init__(self) -> None:
        _require_digest("Stage-F membership request digest", self.request_digest)
        for label, values in (
            ("call", self.call_occurrence_digests),
            ("access", self.access_occurrence_digests),
            ("effect", self.effect_occurrence_digests),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"Stage-F request {label} membership is duplicated")
            for value in values:
                _require_digest(f"Stage-F request {label} occurrence", value)
        if self.support_status != "awaiting_stage_b":
            raise ValueError("Stage F cannot resolve or reject semantic support")
        expected = content_digest(
            {
                "schema_version": "tileops-stagef-request-semantic-membership/v1",
                "request_digest": self.request_digest,
                "call_occurrence_digests": list(self.call_occurrence_digests),
                "access_occurrence_digests": list(self.access_occurrence_digests),
                "effect_occurrence_digests": list(self.effect_occurrence_digests),
                "support_status": self.support_status,
            }
        )
        if self.evidence_digest != expected:
            raise ValueError("Stage-F request semantic membership evidence is stale")

    @classmethod
    def build(
        cls,
        request: LoweringRequestKey,
        facts: Sequence[StageFSemanticFact],
    ) -> StageFRequestSemanticMembership:
        by_kind = {
            kind: tuple(
                sorted(
                    item.owner.occurrence_digest
                    for item in facts
                    if item.owner.kind is kind
                )
            )
            for kind in (
                LaunchProjectionOwnerKind.CALL_OCCURRENCE,
                LaunchProjectionOwnerKind.ACCESS_OCCURRENCE,
                LaunchProjectionOwnerKind.EFFECT_OCCURRENCE,
            )
        }
        payload = {
            "schema_version": "tileops-stagef-request-semantic-membership/v1",
            "request_digest": request.digest,
            "call_occurrence_digests": list(
                by_kind[LaunchProjectionOwnerKind.CALL_OCCURRENCE]
            ),
            "access_occurrence_digests": list(
                by_kind[LaunchProjectionOwnerKind.ACCESS_OCCURRENCE]
            ),
            "effect_occurrence_digests": list(
                by_kind[LaunchProjectionOwnerKind.EFFECT_OCCURRENCE]
            ),
            "support_status": "awaiting_stage_b",
        }
        return cls(
            request_digest=request.digest,
            call_occurrence_digests=tuple(payload["call_occurrence_digests"]),
            access_occurrence_digests=tuple(payload["access_occurrence_digests"]),
            effect_occurrence_digests=tuple(payload["effect_occurrence_digests"]),
            support_status="awaiting_stage_b",
            evidence_digest=content_digest(payload),
        )


@dataclass(frozen=True)
class StageFRepairRecord:
    """The exact transition for one frozen Stage-0 hard-failure occurrence."""

    failure_digest: str
    capture_record_digest: str
    repair_kind: StageFRepairKind
    prior_compiled: CompiledKernelKey | None
    compiled: CompiledKernelKey
    replacement_entry: EntryDispositionRecord | None
    entry_id: str
    concrete_specialization_id: str
    frozen_specialization_payload: str
    frozen_specialization_digest: str
    catalog_candidate_payload: str
    catalog_candidate_digest: str
    entry_resolution_payload: str
    entry_resolution_digest: str
    product_request: LoweringRequestKey
    semantic_universe_payload: str
    semantic_universe_digest: str
    semantic_access_audit_payload: str
    semantic_access_audit_digest: str
    overall_status: str
    semantic_facts: tuple[StageFSemanticFact, ...]
    request_membership: StageFRequestSemanticMembership

    def __post_init__(self) -> None:
        _require_digest("Stage-F failure digest", self.failure_digest)
        _require_digest("Stage-F capture record digest", self.capture_record_digest)
        if not isinstance(self.repair_kind, StageFRepairKind):
            raise TypeError("repair_kind must be a StageFRepairKind")
        if not isinstance(self.compiled, CompiledKernelKey):
            raise TypeError("Stage-F repair requires a compiled kernel")
        if self.prior_compiled is None:
            if (
                self.replacement_entry is None
                or self.replacement_entry.disposition
                is not EntryDisposition.CONCRETE_PRIMFUNC
                or self.replacement_entry.compiled != self.compiled
            ):
                raise ValueError("entry repair must publish its concrete replacement")
            if self.repair_kind is not StageFRepairKind.SIGNATURE_PROJECTION:
                raise ValueError("entry repair must use signature projection")
        elif self.prior_compiled != self.compiled or self.replacement_entry is not None:
            raise ValueError(
                "already-concrete repair must retain its compiled identity"
            )
        _require_text("Stage-F entry ID", self.entry_id)
        _require_text(
            "Stage-F concrete specialization ID", self.concrete_specialization_id
        )
        if not self.entry_id.startswith(
            "tke1:"
        ) or not self.concrete_specialization_id.startswith("tks1:"):
            raise ValueError("Stage-F entry identities use a foreign schema")
        _require_digest(
            "Stage-F frozen specialization digest", self.frozen_specialization_digest
        )
        _require_digest(
            "Stage-F catalog candidate digest", self.catalog_candidate_digest
        )
        for label, value in (
            ("entry resolution digest", self.entry_resolution_digest),
            ("semantic universe digest", self.semantic_universe_digest),
            ("semantic access audit digest", self.semantic_access_audit_digest),
        ):
            _require_digest(label, value)
        entry_resolution = json.loads(self.entry_resolution_payload)
        frozen_specialization = json.loads(self.frozen_specialization_payload)
        catalog_candidate = json.loads(self.catalog_candidate_payload)
        semantic_universe = json.loads(self.semantic_universe_payload)
        semantic_access_audit = json.loads(self.semantic_access_audit_payload)
        for label, payload, canonical_payload, digest in (
            (
                "entry resolution",
                entry_resolution,
                self.entry_resolution_payload,
                self.entry_resolution_digest,
            ),
            (
                "semantic universe",
                semantic_universe,
                self.semantic_universe_payload,
                self.semantic_universe_digest,
            ),
            (
                "semantic access audit",
                semantic_access_audit,
                self.semantic_access_audit_payload,
                self.semantic_access_audit_digest,
            ),
        ):
            if (
                not isinstance(payload, dict)
                or _canonical_json(payload) != canonical_payload
                or content_digest(payload) != digest
            ):
                raise ValueError(f"Stage-F {label} evidence is stale")
        if (
            not isinstance(frozen_specialization, dict)
            or _canonical_json(frozen_specialization)
            != self.frozen_specialization_payload
            or content_digest(frozen_specialization)
            != self.frozen_specialization_digest
        ):
            raise ValueError("Stage-F frozen specialization evidence is stale")
        if (
            not isinstance(catalog_candidate, dict)
            or _canonical_json(catalog_candidate) != self.catalog_candidate_payload
            or content_digest(catalog_candidate) != self.catalog_candidate_digest
        ):
            raise ValueError("Stage-F catalog candidate evidence is stale")
        if (
            entry_resolution.get("status") != "single"
            or len(entry_resolution.get("candidates", ())) != 1
            or entry_resolution["candidates"][0].get("entry_id") != self.entry_id
            or entry_resolution["candidates"][0].get("concrete_specialization_id")
            != self.concrete_specialization_id
        ):
            raise ValueError("Stage-F entry resolution payload contradicts its repair")
        live_candidate = entry_resolution["candidates"][0]
        if _candidate_relation_projection(
            live_candidate
        ) != _candidate_relation_projection(catalog_candidate):
            raise ValueError(
                "Stage-F live candidate is unrelated to frozen catalog entry"
            )
        _validate_signature_projection(
            candidate=live_candidate,
            frozen_specialization=frozen_specialization,
        )
        if (
            semantic_universe.get("status") != "complete"
            or semantic_access_audit.get("status") != "complete"
        ):
            raise ValueError("Stage-F structural semantic evidence is incomplete")
        if not isinstance(self.product_request, LoweringRequestKey):
            raise TypeError("Stage-F repair requires a typed product request")
        if (
            self.product_request.kernel != self.compiled
            or self.product_request.request_role is not RequestRole.KERNEL_LATENCY
        ):
            raise ValueError("Stage-F repair product request has the wrong owner/role")
        if self.overall_status != "partial":
            raise ValueError("Stage F must not claim complete or numeric readiness")
        owner_digests = [item.owner.occurrence_digest for item in self.semantic_facts]
        if not self.semantic_facts or len(owner_digests) != len(set(owner_digests)):
            raise ValueError("Stage-F semantic fact inventory is empty or duplicated")
        if any(item.owner.kernel != self.compiled for item in self.semantic_facts):
            raise ValueError("Stage-F semantic fact belongs to another compiled kernel")
        if self.semantic_facts != _semantic_facts(
            self.compiled, semantic_universe, semantic_access_audit
        ):
            raise ValueError("Stage-F semantic facts do not project their raw evidence")
        if not isinstance(
            self.request_membership, StageFRequestSemanticMembership
        ) or self.request_membership != StageFRequestSemanticMembership.build(
            self.product_request, self.semantic_facts
        ):
            raise ValueError(
                "Stage-F request membership does not cover its semantic facts"
            )


@dataclass(frozen=True)
class StageFUniverseDelta:
    """Conserved Stage-F delta consumed by the later semantic closure stage."""

    source_stage0_payload_digest: str
    entry_provider_authority_payload: str
    entry_provider_authority_digest: str
    capture_identity_projection_payload: str
    capture_identity_projection_digest: str
    launch_projector_id: str
    launch_projector_version: str
    occurrence_projector_id: str
    occurrence_projector_version: str
    call_registry_projector_id: str
    call_registry_projector_version: str
    call_registry_snapshot_digest: str
    source_file_digests: tuple[tuple[str, str], ...]
    repairs: tuple[StageFRepairRecord, ...]
    added_launches: tuple[LaunchCardinalityRecord, ...]
    added_subject_resolutions: tuple[RequestSubjectResolution, ...]
    added_launch_projections: tuple[LaunchProjectionRecord, ...]
    added_request_digests: tuple[str, ...]
    retained_request_digests: tuple[str, ...]
    latest_observed_call_occurrence_keys: tuple[str, ...]
    latest_semantic_access_occurrence_keys: tuple[str, ...]
    latest_semantic_effect_occurrence_keys: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_digest("Stage-0 payload digest", self.source_stage0_payload_digest)
        _require_digest(
            "Stage-F entry-provider authority digest",
            self.entry_provider_authority_digest,
        )
        authority = json.loads(self.entry_provider_authority_payload)
        if (
            not isinstance(authority, dict)
            or _canonical_json(authority) != self.entry_provider_authority_payload
            or content_digest(authority) != self.entry_provider_authority_digest
        ):
            raise ValueError("Stage-F entry-provider authority is stale")
        _require_digest(
            "Stage-F capture identity projection digest",
            self.capture_identity_projection_digest,
        )
        capture = json.loads(self.capture_identity_projection_payload)
        if (
            not isinstance(capture, dict)
            or _canonical_json(capture) != self.capture_identity_projection_payload
            or content_digest(capture) != self.capture_identity_projection_digest
        ):
            raise ValueError("Stage-F capture identity projection is stale")
        _validate_capture_contract_projection(capture)
        if (
            self.occurrence_projector_id != STAGEF_OCCURRENCE_PROJECTOR_ID
            or self.occurrence_projector_version != STAGEF_OCCURRENCE_PROJECTOR_VERSION
            or self.launch_projector_id != LAUNCH_PROJECTOR_ID
            or self.launch_projector_version != STAGEF_LAUNCH_PROJECTOR_VERSION
            or self.call_registry_projector_id != STAGEF_CALL_REGISTRY_PROJECTOR_ID
            or self.call_registry_projector_version
            != STAGEF_CALL_REGISTRY_PROJECTOR_VERSION
        ):
            raise ValueError("Stage-F projector identity is foreign")
        _require_digest(
            "Stage-F call registry snapshot digest",
            self.call_registry_snapshot_digest,
        )
        if self.call_registry_snapshot_digest != stagef_call_registry_snapshot_digest():
            raise ValueError("Stage-F call registry snapshot drifted")
        if not self.source_file_digests:
            raise ValueError("Stage F requires content-addressed producer sources")
        paths = []
        for path, digest in self.source_file_digests:
            _require_text("Stage-F source path", path)
            _require_digest("Stage-F source digest", digest)
            paths.append(path)
        if len(paths) != len(set(paths)):
            raise ValueError("Stage-F producer source paths are duplicated")
        if set(paths) != STAGEF_REQUIRED_PRODUCER_PATHS:
            raise ValueError("Stage-F producer source set is incomplete or foreign")
        failure_digests = [item.failure_digest for item in self.repairs]
        if len(self.repairs) != 13 or len(failure_digests) != len(set(failure_digests)):
            raise ValueError("Stage F must close the exact 13-occurrence denominator")
        launch_kernels = [item.kernel.digest for item in self.added_launches]
        if len(launch_kernels) != len(set(launch_kernels)):
            raise ValueError("Stage-F added launch inventory contains duplicates")
        resolution_requests = [
            item.request.digest for item in self.added_subject_resolutions
        ]
        if len(resolution_requests) != len(set(resolution_requests)):
            raise ValueError("Stage-F subject-resolution inventory is duplicated")
        projection_owners = [
            item.owner_digest for item in self.added_launch_projections
        ]
        if len(projection_owners) != len(set(projection_owners)):
            raise ValueError("Stage-F launch projection inventory is duplicated")
        for label, values in (
            ("added request", self.added_request_digests),
            ("retained request", self.retained_request_digests),
            ("latest call", self.latest_observed_call_occurrence_keys),
            ("latest access", self.latest_semantic_access_occurrence_keys),
            ("latest effect", self.latest_semantic_effect_occurrence_keys),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"{label} inventory contains duplicates")
            for value in values:
                _require_digest(label, value)

    @property
    def payload_digest(self) -> str:
        return content_digest(self.to_payload())

    def semantic_facts(self) -> tuple[StageFSemanticFact, ...]:
        return tuple(fact for repair in self.repairs for fact in repair.semantic_facts)

    def validate_against_stage0(self, stage0: Stage0Baseline) -> None:
        if stage0.payload_digest != self.source_stage0_payload_digest:
            raise ValueError("Stage-F delta binds another Stage-0 baseline")
        failures = {item.digest: item for item in stage0.adapter_hard_failures}
        repairs = {item.failure_digest: item for item in self.repairs}
        if set(repairs) != set(failures):
            raise ValueError("Stage-F repairs do not conserve R_F_pending")
        if any(
            item.attempt.kernel_class == "tileops.kernels.gemm.BmmFp8Kernel"
            for item in failures.values()
        ):
            raise ValueError("external BmmFp8 failure leaked into Stage F")
        stage0_entries = {item.attempt.digest: item for item in stage0.entries}
        stage0_requests = {item.digest: item for item in stage0.requests}
        old_requests_by_kernel = {
            item.kernel.digest: item
            for item in stage0.requests
            if item.request_role is RequestRole.KERNEL_LATENCY
        }
        stage0_launches = {item.kernel.digest: item for item in stage0.launches}
        authority = json.loads(self.entry_provider_authority_payload)
        authority_digest, authority_rows = entry_provider_catalog_index(
            authority,
            tileops_revision=stage0.tileops_revision,
        )
        if (
            authority_digest != self.entry_provider_authority_digest
            or authority_digest != stage0.entry_provider_snapshot_digest
        ):
            raise ValueError("Stage-F entry-provider authority contradicts Stage 0")
        capture = json.loads(self.capture_identity_projection_payload)
        capture_records = {
            item.get("kernel_class"): item for item in capture.get("records", ())
        }
        if set(capture_records) != {
            item.attempt.kernel_class for item in failures.values()
        }:
            raise ValueError("Stage-F compact capture does not conserve R_F_pending")
        added_launches = {item.kernel.digest: item for item in self.added_launches}
        added_resolutions = {
            item.request.digest: item for item in self.added_subject_resolutions
        }
        added_requests = []
        retained_requests = []
        projected_launches = []
        projected_resolutions = []
        projected_launch_projections = []
        added_fact_keys: dict[LaunchProjectionOwnerKind, set[str]] = {
            LaunchProjectionOwnerKind.CALL_OCCURRENCE: set(),
            LaunchProjectionOwnerKind.ACCESS_OCCURRENCE: set(),
            LaunchProjectionOwnerKind.EFFECT_OCCURRENCE: set(),
        }
        old_fact_keys = {
            LaunchProjectionOwnerKind.CALL_OCCURRENCE: set(
                stage0.observed_call_occurrence_keys
            ),
            LaunchProjectionOwnerKind.ACCESS_OCCURRENCE: set(
                stage0.semantic_access_occurrence_keys
            ),
            LaunchProjectionOwnerKind.EFFECT_OCCURRENCE: set(
                stage0.semantic_effect_occurrence_keys
            ),
        }
        for digest, repair in repairs.items():
            failure = failures[digest]
            if repair.repair_kind is not _repair_kind(failure):
                raise ValueError(
                    "Stage-F repair kind contradicts frozen failure evidence"
                )
            if repair.compiled.entry_attempt != failure.attempt:
                raise ValueError("Stage-F repair changed its frozen entry attempt")
            if (
                repair.frozen_specialization_digest
                != failure.attempt.specialization_digest
            ):
                raise ValueError(
                    "Stage-F specialization does not bind its frozen attempt"
                )
            catalog_candidate = json.loads(repair.catalog_candidate_payload)
            if catalog_candidate.get("entry_id") != failure.attempt.entry_surface_id:
                raise ValueError("Stage-F catalog candidate is not the frozen entry")
            capture_row = capture_records[failure.attempt.kernel_class]
            projected = _project_capture_record(
                row=capture_row,
                failure=failure,
                catalog_row=authority_rows[failure.attempt.kernel_class],
                stage0=stage0,
                old_requests=old_requests_by_kernel,
                stage0_launches=stage0_launches,
            )
            if repair != projected.repair:
                raise ValueError(
                    "Stage-F repair is not the canonical compact-capture projection"
                )
            if projected.added_launch is not None:
                projected_launches.append(projected.added_launch)
            if projected.added_subject_resolution is not None:
                projected_resolutions.append(projected.added_subject_resolution)
            projected_launch_projections.extend(projected.launch_projections)
            profiles = capture_row.get("candidate_profiles", ())
            frozen = capture_row.get("frozen_attempt", {})
            if (
                _canonical_json(capture_row.get("entry_resolution", {}))
                != repair.entry_resolution_payload
                or len(profiles) != 1
                or _canonical_json(profiles[0].get("semantic_universe", {}))
                != repair.semantic_universe_payload
                or _canonical_json(profiles[0].get("semantic_access_audit", {}))
                != repair.semantic_access_audit_payload
                or _canonical_json(frozen.get("specialization", {}))
                != repair.frozen_specialization_payload
                or frozen.get("attempt_digest") != failure.attempt.digest
            ):
                raise ValueError("Stage-F repair does not project its compact capture")
            old_entry = stage0_entries[failure.attempt.digest]
            if failure.compiled is None:
                if (
                    old_entry.disposition is not EntryDisposition.ADAPTER_ENTRY_FAILED
                    or repair.prior_compiled is not None
                    or repair.replacement_entry is None
                ):
                    raise ValueError("Stage-F entry transition contradicts Stage 0")
                added_requests.append(repair.product_request.digest)
                launch = added_launches.get(repair.compiled.digest)
                if launch is None or launch.disposition is not LaunchDisposition.SINGLE:
                    raise ValueError(
                        "Stage-F new compiled kernel lacks single launch evidence"
                    )
                resolution = added_resolutions.get(repair.product_request.digest)
                if resolution != projected.added_subject_resolution:
                    raise ValueError(
                        "Stage-F new request subject state contradicts actual roots"
                    )
            else:
                if (
                    old_entry.disposition is not EntryDisposition.CONCRETE_PRIMFUNC
                    or repair.prior_compiled != failure.compiled
                    or repair.replacement_entry is not None
                ):
                    raise ValueError(
                        "Stage-F semantic repair changed entry disposition"
                    )
                if repair.product_request.digest not in stage0_requests:
                    raise ValueError(
                        "already-concrete repair invented a product request"
                    )
                retained_requests.append(repair.product_request.digest)
                launch = stage0_launches.get(repair.compiled.digest)
                if launch is None or repair.compiled.digest in added_launches:
                    raise ValueError("Stage-F retained kernel changed launch evidence")
            for fact in repair.semantic_facts:
                if fact.owner.occurrence_digest in old_fact_keys[fact.owner.kind]:
                    raise ValueError(
                        "Stage-F occurrence collides with Stage-0 universe"
                    )
                added_fact_keys[fact.owner.kind].add(fact.owner.occurrence_digest)
        if tuple(sorted(added_requests)) != self.added_request_digests:
            raise ValueError("Stage-F added request ledger is not conserved")
        if tuple(sorted(retained_requests)) != self.retained_request_digests:
            raise ValueError("Stage-F retained request ledger is not conserved")
        if set(added_launches) != {
            item.compiled.digest
            for item in repairs.values()
            if item.prior_compiled is None
        }:
            raise ValueError("Stage-F launch delta does not cover new compiled kernels")
        if set(added_resolutions) != set(self.added_request_digests):
            raise ValueError(
                "Stage-F subject-resolution delta does not cover new requests"
            )
        if tuple(sorted(projected_launches, key=lambda item: item.kernel.digest)) != (
            self.added_launches
        ):
            raise ValueError("Stage-F launch delta is not its canonical projection")
        if (
            tuple(sorted(projected_resolutions, key=lambda item: item.request.digest))
            != self.added_subject_resolutions
        ):
            raise ValueError(
                "Stage-F subject-resolution delta is not its canonical projection"
            )
        if (
            tuple(
                sorted(projected_launch_projections, key=lambda item: item.owner_digest)
            )
            != self.added_launch_projections
        ):
            raise ValueError(
                "Stage-F launch projections are not their canonical projection"
            )
        expected_latest = {
            LaunchProjectionOwnerKind.CALL_OCCURRENCE: self.latest_observed_call_occurrence_keys,
            LaunchProjectionOwnerKind.ACCESS_OCCURRENCE: self.latest_semantic_access_occurrence_keys,
            LaunchProjectionOwnerKind.EFFECT_OCCURRENCE: self.latest_semantic_effect_occurrence_keys,
        }
        for kind, values in expected_latest.items():
            if tuple(sorted(old_fact_keys[kind] | added_fact_keys[kind])) != values:
                raise ValueError(
                    f"Stage-F latest {kind.value} universe is not conserved"
                )
        expected_projection_owners = {}
        for repair in repairs.values():
            launch = (
                added_launches[repair.compiled.digest]
                if repair.prior_compiled is None
                else stage0_launches[repair.compiled.digest]
            )
            if repair.prior_compiled is None:
                expected_projection_owners[repair.product_request.digest] = (
                    LaunchProjectionOwnerKind.REQUEST,
                    repair.compiled,
                    launch,
                )
            for fact in repair.semantic_facts:
                expected_projection_owners[fact.owner.occurrence_digest] = (
                    fact.owner.kind,
                    repair.compiled,
                    launch,
                )
        actual_projections = {
            item.owner_digest: item for item in self.added_launch_projections
        }
        if set(actual_projections) != set(expected_projection_owners):
            raise ValueError("Stage-F launch projections do not cover every new owner")
        for owner_digest, (kind, kernel, launch) in expected_projection_owners.items():
            projection = actual_projections[owner_digest]
            if (
                projection.owner_kind is not kind
                or projection.kernel != kernel
                or projection.disposition is not launch.disposition
                or projection.launch_evidence_digest != launch.evidence_digest
            ):
                raise ValueError("Stage-F launch projection contradicts owner launch")

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": STAGEF_DELTA_SCHEMA_VERSION,
            "source_stage0_payload_digest": self.source_stage0_payload_digest,
            "entry_provider_authority_payload": self.entry_provider_authority_payload,
            "entry_provider_authority_digest": self.entry_provider_authority_digest,
            "capture_identity_projection_payload": self.capture_identity_projection_payload,
            "capture_identity_projection_digest": self.capture_identity_projection_digest,
            "launch_projector_id": self.launch_projector_id,
            "launch_projector_version": self.launch_projector_version,
            "occurrence_projector_id": self.occurrence_projector_id,
            "occurrence_projector_version": self.occurrence_projector_version,
            "call_registry_projector_id": self.call_registry_projector_id,
            "call_registry_projector_version": self.call_registry_projector_version,
            "call_registry_snapshot_digest": self.call_registry_snapshot_digest,
            "source_file_digests": _wire(self.source_file_digests),
            "repairs": _wire(asdict(self)["repairs"]),
            "added_launches": _wire(asdict(self)["added_launches"]),
            "added_subject_resolutions": _wire(
                asdict(self)["added_subject_resolutions"]
            ),
            "added_launch_projections": _wire(asdict(self)["added_launch_projections"]),
            "added_request_digests": list(self.added_request_digests),
            "retained_request_digests": list(self.retained_request_digests),
            "latest_observed_call_occurrence_keys": list(
                self.latest_observed_call_occurrence_keys
            ),
            "latest_semantic_access_occurrence_keys": list(
                self.latest_semantic_access_occurrence_keys
            ),
            "latest_semantic_effect_occurrence_keys": list(
                self.latest_semantic_effect_occurrence_keys
            ),
            "counts": {
                "repairs": len(self.repairs),
                "entry_transitions": sum(
                    item.replacement_entry is not None for item in self.repairs
                ),
                "retained_compiled": sum(
                    item.prior_compiled is not None for item in self.repairs
                ),
                "added_requests": len(self.added_request_digests),
                "retained_requests": len(self.retained_request_digests),
                "added_launches": len(self.added_launches),
                "added_subject_resolutions": len(self.added_subject_resolutions),
                "added_launch_projections": len(self.added_launch_projections),
                "added_call_occurrences": sum(
                    item.owner.kind is LaunchProjectionOwnerKind.CALL_OCCURRENCE
                    for item in self.semantic_facts()
                ),
                "added_access_occurrences": sum(
                    item.owner.kind is LaunchProjectionOwnerKind.ACCESS_OCCURRENCE
                    for item in self.semantic_facts()
                ),
                "added_effect_occurrences": sum(
                    item.owner.kind is LaunchProjectionOwnerKind.EFFECT_OCCURRENCE
                    for item in self.semantic_facts()
                ),
            },
        }


def _repair_kind(failure: Any) -> StageFRepairKind:
    if failure.compiled is None:
        return StageFRepairKind.SIGNATURE_PROJECTION
    message = failure.exception_message
    if "float8_e4m3fn" in message:
        return StageFRepairKind.FLOAT8_LITERAL_CODEC
    if "MMA lowering policy" in message:
        return StageFRepairKind.MMA_POLICY_SELECTION
    if "UNKNOWN_" in message or "semantic effect" in message:
        return StageFRepairKind.CALL_SEMANTIC_DESCRIPTOR
    raise ValueError("Stage-F semantic failure has no registered systemic repair kind")


def _semantic_facts(
    compiled: CompiledKernelKey,
    semantic_universe: Mapping[str, Any],
    access_audit: Mapping[str, Any],
) -> tuple[StageFSemanticFact, ...]:
    result = []
    for kind, payload_field, owner_kind in (
        ("call", "calls", LaunchProjectionOwnerKind.CALL_OCCURRENCE),
        ("access", "accesses", LaunchProjectionOwnerKind.ACCESS_OCCURRENCE),
    ):
        for payload in semantic_universe.get(payload_field, ()):
            if not isinstance(payload, Mapping):
                raise TypeError(f"Stage-F {kind} fact is not a mapping")
            occurrence_digest = compiled_semantic_occurrence_key(
                compiled, kind, payload
            )
            owner = SemanticOccurrenceOwnerRecord(
                kernel=compiled,
                kind=owner_kind,
                occurrence_digest=occurrence_digest,
                local_occurrence_id=str(payload["id"]),
                source_occurrence_ids=tuple(payload.get("occurrence_ids", ())),
            )
            result.append(StageFSemanticFact.build(owner=owner, payload=payload))
    for payload in access_audit.get("operations", ()):
        if not isinstance(payload, Mapping):
            raise TypeError("Stage-F effect fact is not a mapping")
        operation_id = str(payload["operation_id"])
        occurrence_digest = content_digest(
            {
                "schema_version": "compiled-semantic-effect-occurrence/v1",
                "compiled_kernel_digest": compiled.digest,
                "operation_id": operation_id,
            }
        )
        owner = SemanticOccurrenceOwnerRecord(
            kernel=compiled,
            kind=LaunchProjectionOwnerKind.EFFECT_OCCURRENCE,
            occurrence_digest=occurrence_digest,
            local_occurrence_id=operation_id,
            source_occurrence_ids=(),
        )
        result.append(StageFSemanticFact.build(owner=owner, payload=payload))
    return tuple(sorted(result, key=lambda item: item.owner.occurrence_digest))


@dataclass(frozen=True)
class _StageFProjectedRecord:
    """All typed products mechanically projected from one compact capture row."""

    repair: StageFRepairRecord
    added_launch: LaunchCardinalityRecord | None
    added_subject_resolution: RequestSubjectResolution | None
    launch_projections: tuple[LaunchProjectionRecord, ...]


def _project_subject_resolution(
    *,
    request: LoweringRequestKey,
    semantic_universe: Mapping[str, Any],
) -> RequestSubjectResolution:
    raw_roots = semantic_universe.get("native_root_region_ids")
    if not isinstance(raw_roots, list) or any(
        type(item) is not str or not item for item in raw_roots
    ):
        raise TypeError("Stage-F native-root evidence must be a string list")
    roots = tuple(raw_roots)
    if len(roots) != len(set(roots)):
        raise ValueError("Stage-F native-root evidence is duplicated")
    subject_keys = tuple(f"region:{item}" for item in roots)
    occurrence_digests = tuple(
        content_digest(
            {
                "schema_version": "stagef-native-root-occurrence/v1",
                "request_digest": request.digest,
                "region_id": region_id,
                "semantic_universe_digest": content_digest(semantic_universe),
            }
        )
        for region_id in roots
    )
    status = (
        SubjectResolutionStatus.UNRESOLVED
        if not roots
        else SubjectResolutionStatus.RESOLVED
        if len(roots) == 1
        else SubjectResolutionStatus.AMBIGUOUS
    )
    evidence_payload = {
        "schema_version": "request-subject-resolution-evidence/v1",
        "request_digest": request.digest,
        "status": status.value,
        "actual_subject_keys": list(subject_keys),
        "occurrence_evidence_digests": list(occurrence_digests),
    }
    return RequestSubjectResolution(
        request=request,
        status=status,
        actual_subject_keys=subject_keys,
        occurrence_evidence_digests=occurrence_digests,
        actual_subject_digests=tuple(
            actual_subject_digest(request, item) for item in subject_keys
        ),
        evidence_digest=content_digest(evidence_payload),
    )


def _project_capture_record(
    *,
    row: Mapping[str, Any],
    failure: AdapterHardFailureOccurrence,
    catalog_row: Mapping[str, Any],
    stage0: Stage0Baseline,
    old_requests: Mapping[str, LoweringRequestKey],
    stage0_launches: Mapping[str, LaunchCardinalityRecord],
) -> _StageFProjectedRecord:
    """Replay one capture row into every Stage-F typed product.

    This function is used by both manifest construction and manifest decoding.
    A compact capture field can therefore be either validated here or bound by
    ``capture_record_digest``; it cannot float beside an unrelated typed delta.
    """

    expected_row_fields = {
        "candidate_profiles",
        "entry_resolution",
        "frozen_attempt",
        "kernel_class",
        "profile_error",
        "source_stage0_payload_digest",
        "test_id",
    }
    if set(row) != expected_row_fields:
        raise ValueError("Stage-F compact capture row fields drifted")
    kernel_class = failure.attempt.kernel_class
    if row.get("kernel_class") != kernel_class:
        raise ValueError(f"{kernel_class}: capture row belongs to another kernel")
    if row.get("source_stage0_payload_digest") != stage0.payload_digest:
        raise ValueError(f"{kernel_class}: capture binds another Stage-0 baseline")
    if row.get("profile_error") is not None:
        raise ValueError(f"{kernel_class}: Stage-F profile path still failed")
    test_id = row.get("test_id")
    if type(test_id) is not str or not test_id:
        raise ValueError(f"{kernel_class}: capture source test is invalid")
    frozen_attempt = row.get("frozen_attempt")
    if not isinstance(frozen_attempt, Mapping) or set(frozen_attempt) != {
        "attempt_digest",
        "evidence_digest",
        "source_test_id",
        "specialization",
    }:
        raise TypeError(f"{kernel_class}: capture lacks exact frozen attempt evidence")
    frozen_specialization = frozen_attempt.get("specialization")
    if (
        not isinstance(frozen_specialization, Mapping)
        or frozen_attempt.get("attempt_digest") != failure.attempt.digest
        or frozen_attempt.get("source_test_id") != test_id
        or content_digest(frozen_specialization)
        != failure.attempt.specialization_digest
    ):
        raise ValueError(f"{kernel_class}: frozen attempt evidence drifted")
    expected_frozen_evidence = content_digest(
        {
            "attempt": _wire(asdict(failure.attempt)),
            "source_test_id": test_id,
            "specialization": frozen_specialization,
        }
    )
    if frozen_attempt.get("evidence_digest") != expected_frozen_evidence:
        raise ValueError(f"{kernel_class}: frozen attempt relation is stale")

    if catalog_row.get("kernel_class") != kernel_class:
        raise ValueError(f"{kernel_class}: catalog authority row is unrelated")
    catalog_resolution = catalog_row.get("resolution")
    catalog_candidates = (
        catalog_resolution.get("candidates", ())
        if isinstance(catalog_resolution, Mapping)
        else ()
    )
    matches = [
        item
        for item in catalog_candidates
        if isinstance(item, Mapping)
        and item.get("entry_id") == failure.attempt.entry_surface_id
    ]
    if len(matches) != 1:
        raise ValueError(f"{kernel_class}: frozen entry lacks one authority candidate")
    catalog_candidate = matches[0]
    catalog_discovering_op = catalog_row.get("discovering_op")
    catalog_launch_group = catalog_row.get("launch_group_id")
    if catalog_discovering_op is not None and type(catalog_discovering_op) is not str:
        raise TypeError(f"{kernel_class}: catalog discovering-op identity is invalid")
    if catalog_launch_group is not None and type(catalog_launch_group) is not str:
        raise TypeError(f"{kernel_class}: catalog launch-group identity is invalid")
    _validate_candidate_identity(
        catalog_candidate,
        discovering_op=catalog_discovering_op,
        launch_group_id=catalog_launch_group,
        label="catalog candidate",
    )

    resolution = row.get("entry_resolution")
    profiles = row.get("candidate_profiles")
    if (
        not isinstance(resolution, Mapping)
        or set(resolution)
        != {
            "schema_version",
            "provider_id",
            "provider_version",
            "tileops_revision",
            "status",
            "candidates",
            "diagnostics",
        }
        or resolution.get("status") != "single"
        or resolution.get("schema_version") != "tileops-entry-resolution/v1"
        or resolution.get("provider_id") != PROVIDER_ID
        or resolution.get("provider_version") != PROVIDER_VERSION
        or resolution.get("tileops_revision") != stage0.tileops_revision
        or not isinstance(resolution.get("candidates"), list)
        or len(resolution["candidates"]) != 1
        or resolution.get("diagnostics") != []
        or not isinstance(profiles, list)
        or len(profiles) != 1
    ):
        raise ValueError(
            f"{kernel_class}: Stage-F entry resolution is not exact single"
        )
    candidate = resolution["candidates"][0]
    if not isinstance(candidate, Mapping):
        raise TypeError(f"{kernel_class}: live candidate is malformed")
    _validate_candidate_identity(
        candidate,
        discovering_op=None,
        launch_group_id=f"stagef:{test_id}",
        label="live candidate",
    )
    if _candidate_relation_projection(candidate) != _candidate_relation_projection(
        catalog_candidate
    ):
        raise ValueError(f"{kernel_class}: fresh candidate changed catalog identity")
    _validate_signature_projection(
        candidate=candidate,
        frozen_specialization=frozen_specialization,
    )

    profile = profiles[0]
    expected_profile_fields = {
        "builder_kwargs",
        "concrete_specialization_id",
        "entry_id",
        "overall_status",
        "primfunc_digest",
        "primfunc_symbol",
        "semantic_access_audit",
        "semantic_universe",
        "source_surface_id",
        "stages",
    }
    if not isinstance(profile, Mapping) or set(profile) != expected_profile_fields:
        raise ValueError(f"{kernel_class}: candidate profile fields drifted")
    if (
        candidate.get("entry_id") != profile.get("entry_id")
        or candidate.get("concrete_specialization_id")
        != profile.get("concrete_specialization_id")
        or candidate.get("source_surface_id") != profile.get("source_surface_id")
        or candidate.get("builder_kwargs") != profile.get("builder_kwargs")
    ):
        raise ValueError(f"{kernel_class}: entry and profile identities disagree")
    identity = candidate.get("identity_payload")
    if not isinstance(identity, Mapping) or identity.get(
        "canonical_script_digest"
    ) != profile.get("primfunc_digest"):
        raise ValueError(f"{kernel_class}: provider and PrimFunc digest disagree")
    primfunc_symbol = profile.get("primfunc_symbol")
    primfunc_digest = profile.get("primfunc_digest")
    _require_text(f"{kernel_class} PrimFunc symbol", primfunc_symbol)
    _require_digest(f"{kernel_class} PrimFunc digest", primfunc_digest)
    stages = profile.get("stages")
    expected_stage_statuses = {
        "request": "complete",
        "semantic": "complete",
        "compilation": "skipped",
        "device": "skipped",
        "calibration": "skipped",
        "readiness": "partial",
        "model": "skipped",
    }
    if not isinstance(stages, list) or len(stages) != len(expected_stage_statuses):
        raise ValueError(f"{kernel_class}: Stage-F profile stage inventory drifted")
    if (
        tuple(
            stage.get("stage") if isinstance(stage, Mapping) else None
            for stage in stages
        )
        != STAGEF_PIPELINE_STAGE_ORDER
    ):
        raise ValueError(f"{kernel_class}: Stage-F profile stage order drifted")
    stage_by_name: dict[str, Mapping[str, Any]] = {}
    for stage in stages:
        if (
            not isinstance(stage, Mapping)
            or set(stage) != {"stage", "status"}
            or type(stage.get("stage")) is not str
            or stage["stage"] in stage_by_name
        ):
            raise ValueError(f"{kernel_class}: Stage-F profile stage is malformed")
        stage_by_name[stage["stage"]] = stage
    if {
        name: stage_by_name.get(name, {}).get("status")
        for name in expected_stage_statuses
    } != expected_stage_statuses or set(stage_by_name) != set(expected_stage_statuses):
        raise ValueError(f"{kernel_class}: Stage-F profile stage status drifted")
    if profile.get("overall_status") != "partial":
        raise ValueError(f"{kernel_class}: Stage-F profile status drifted")
    universe = profile.get("semantic_universe")
    audit = profile.get("semantic_access_audit")
    if (
        not isinstance(universe, Mapping)
        or universe.get("status") != "complete"
        or not isinstance(audit, Mapping)
        or audit.get("status") != "complete"
    ):
        raise ValueError(f"{kernel_class}: structural semantic evidence is incomplete")

    compiled = CompiledKernelKey(
        entry_attempt=failure.attempt,
        primfunc_symbol=primfunc_symbol,
        primfunc_digest=primfunc_digest,
    )
    if failure.compiled is not None and compiled != failure.compiled:
        raise ValueError(f"{kernel_class}: already-concrete identity drifted")
    replacement = (
        EntryDispositionRecord(
            attempt=failure.attempt,
            disposition=EntryDisposition.CONCRETE_PRIMFUNC,
            adapter_attempted=True,
            compiled=compiled,
        )
        if failure.compiled is None
        else None
    )
    product = LoweringRequestKey.build(
        kernel=compiled,
        contract_id=KERNEL_LATENCY_CONTRACT.contract_id,
        contract_version=KERNEL_LATENCY_CONTRACT.version,
        subject_selector_key=CANONICAL_NATIVE_ROOT_SELECTOR_KEY,
        selector_policy_contract_digest=CANONICAL_NATIVE_ROOT_POLICY_DIGEST,
    )
    if failure.compiled is None:
        if compiled.digest in old_requests:
            raise ValueError(f"{kernel_class}: new compiled identity already exists")
    elif old_requests.get(compiled.digest) != product:
        raise ValueError(f"{kernel_class}: retained product request drifted")

    facts = _semantic_facts(compiled, universe, audit)
    added_launch = None
    added_resolution = None
    if failure.compiled is None:
        launch_payload = universe.get("launch")
        if not isinstance(launch_payload, Mapping) or set(launch_payload) != {
            "launch",
            "block_axes",
            "topology_kind",
        }:
            raise ValueError(f"{kernel_class}: launch evidence is malformed")
        block_axes = launch_payload.get("block_axes")
        if not isinstance(block_axes, list):
            raise TypeError(f"{kernel_class}: launch block axes are not a list")
        domains = project_repeated_block_binding_domains(block_axes)
        expected_topology = (
            "review_candidate_multi" if len(domains) > 1 else "single_candidate"
        )
        if launch_payload.get("topology_kind") != expected_topology:
            raise ValueError(f"{kernel_class}: serialized launch topology is stale")
        if len(domains) != 1:
            raise ValueError(
                f"{kernel_class}: Stage F cannot publish unreviewed multi-launch"
            )
        launch_evidence = {
            "projector_id": LAUNCH_PROJECTOR_ID,
            "projector_version": STAGEF_LAUNCH_PROJECTOR_VERSION,
            "block_axes": block_axes,
            "launch_domains": domains,
            "semantic_launch": launch_payload.get("launch"),
        }
        added_launch = LaunchCardinalityRecord(
            kernel=compiled,
            disposition=LaunchDisposition.SINGLE,
            launch_domain_ids=("launch-domain:canonical-native-root",),
            evidence_digest=content_digest(launch_evidence),
        )
        launch = added_launch
        added_resolution = _project_subject_resolution(
            request=product,
            semantic_universe=universe,
        )
    else:
        launch = stage0_launches.get(compiled.digest)
        if launch is None:
            raise ValueError(f"{kernel_class}: retained launch evidence disappeared")

    projections = []
    if failure.compiled is None:
        projections.append(
            LaunchProjectionRecord(
                owner_kind=LaunchProjectionOwnerKind.REQUEST,
                owner_digest=product.digest,
                kernel=compiled,
                disposition=launch.disposition,
                launch_evidence_digest=launch.evidence_digest,
            )
        )
    projections.extend(
        LaunchProjectionRecord(
            owner_kind=fact.owner.kind,
            owner_digest=fact.owner.occurrence_digest,
            kernel=compiled,
            disposition=launch.disposition,
            launch_evidence_digest=launch.evidence_digest,
        )
        for fact in facts
    )
    membership = StageFRequestSemanticMembership.build(product, facts)
    repair = StageFRepairRecord(
        failure_digest=failure.digest,
        capture_record_digest=content_digest(row),
        repair_kind=_repair_kind(failure),
        prior_compiled=failure.compiled,
        compiled=compiled,
        replacement_entry=replacement,
        entry_id=str(profile["entry_id"]),
        concrete_specialization_id=str(profile["concrete_specialization_id"]),
        frozen_specialization_payload=_canonical_json(frozen_specialization),
        frozen_specialization_digest=content_digest(frozen_specialization),
        catalog_candidate_payload=_canonical_json(catalog_candidate),
        catalog_candidate_digest=content_digest(catalog_candidate),
        entry_resolution_payload=_canonical_json(resolution),
        entry_resolution_digest=content_digest(resolution),
        product_request=product,
        semantic_universe_payload=_canonical_json(universe),
        semantic_universe_digest=content_digest(universe),
        semantic_access_audit_payload=_canonical_json(audit),
        semantic_access_audit_digest=content_digest(audit),
        overall_status=str(profile["overall_status"]),
        semantic_facts=facts,
        request_membership=membership,
    )
    return _StageFProjectedRecord(
        repair=repair,
        added_launch=added_launch,
        added_subject_resolution=added_resolution,
        launch_projections=tuple(projections),
    )


def build_stagef_delta(
    *,
    stage0: Stage0Baseline,
    captures: Sequence[Mapping[str, Any]],
    entry_provider_observation: Mapping[str, Any],
    source_file_digests: Sequence[tuple[str, str]],
) -> StageFUniverseDelta:
    """Build and cross-check Stage F from two independent raw captures."""

    if len(captures) != 2:
        raise ValueError("Stage F requires two independent captures")
    authority_digest, authority_rows = entry_provider_catalog_index(
        entry_provider_observation,
        tileops_revision=stage0.tileops_revision,
    )
    if authority_digest != stage0.entry_provider_snapshot_digest:
        raise ValueError("Stage-F entry-provider observation is not Stage-0 authority")
    normalized = [stagef_capture_contract_projection(item) for item in captures]
    if normalized[0] != normalized[1]:
        raise ValueError("Stage-F captures disagree after identity projection")
    capture_digest = content_digest(normalized[0])
    records = normalized[0].get("records")
    _validate_capture_contract_projection(normalized[0])
    if not isinstance(records, list):
        raise TypeError("capture validator did not enforce a record list")
    failures_by_class = {
        item.attempt.kernel_class: item for item in stage0.adapter_hard_failures
    }
    if len(failures_by_class) != 13:
        raise ValueError("Stage-0 R_F_pending is not the frozen 13-class set")
    records_by_class = {item.get("kernel_class"): item for item in records}
    if set(records_by_class) != set(failures_by_class) or len(records_by_class) != 13:
        raise ValueError("Stage-F capture does not exactly cover R_F_pending")

    repairs = []
    added_launches = []
    added_resolutions = []
    added_projections = []
    old_requests = {
        item.kernel.digest: item
        for item in stage0.requests
        if item.request_role is RequestRole.KERNEL_LATENCY
    }
    stage0_launches = {item.kernel.digest: item for item in stage0.launches}
    added_requests = []
    retained_requests = []
    added_fact_keys: dict[LaunchProjectionOwnerKind, set[str]] = {
        LaunchProjectionOwnerKind.CALL_OCCURRENCE: set(),
        LaunchProjectionOwnerKind.ACCESS_OCCURRENCE: set(),
        LaunchProjectionOwnerKind.EFFECT_OCCURRENCE: set(),
    }
    for kernel_class in sorted(records_by_class):
        row = records_by_class[kernel_class]
        failure = failures_by_class[kernel_class]
        projected = _project_capture_record(
            row=row,
            failure=failure,
            catalog_row=authority_rows[kernel_class],
            stage0=stage0,
            old_requests=old_requests,
            stage0_launches=stage0_launches,
        )
        repair = projected.repair
        for fact in repair.semantic_facts:
            if fact.owner.occurrence_digest in added_fact_keys[fact.owner.kind]:
                raise ValueError(
                    "Stage-F semantic occurrence is cross-kernel duplicated"
                )
            added_fact_keys[fact.owner.kind].add(fact.owner.occurrence_digest)
        if projected.added_launch is not None:
            added_launches.append(projected.added_launch)
        if projected.added_subject_resolution is not None:
            added_resolutions.append(projected.added_subject_resolution)
        added_projections.extend(projected.launch_projections)
        if failure.compiled is None:
            added_requests.append(repair.product_request.digest)
        else:
            retained_requests.append(repair.product_request.digest)
        repairs.append(repair)
    delta = StageFUniverseDelta(
        source_stage0_payload_digest=stage0.payload_digest,
        entry_provider_authority_payload=_canonical_json(entry_provider_observation),
        entry_provider_authority_digest=authority_digest,
        capture_identity_projection_payload=_canonical_json(normalized[0]),
        capture_identity_projection_digest=capture_digest,
        launch_projector_id=LAUNCH_PROJECTOR_ID,
        launch_projector_version=STAGEF_LAUNCH_PROJECTOR_VERSION,
        occurrence_projector_id=STAGEF_OCCURRENCE_PROJECTOR_ID,
        occurrence_projector_version=STAGEF_OCCURRENCE_PROJECTOR_VERSION,
        call_registry_projector_id=STAGEF_CALL_REGISTRY_PROJECTOR_ID,
        call_registry_projector_version=STAGEF_CALL_REGISTRY_PROJECTOR_VERSION,
        call_registry_snapshot_digest=stagef_call_registry_snapshot_digest(),
        source_file_digests=tuple(sorted(source_file_digests)),
        repairs=tuple(sorted(repairs, key=lambda item: item.failure_digest)),
        added_launches=tuple(
            sorted(added_launches, key=lambda item: item.kernel.digest)
        ),
        added_subject_resolutions=tuple(
            sorted(added_resolutions, key=lambda item: item.request.digest)
        ),
        added_launch_projections=tuple(
            sorted(added_projections, key=lambda item: item.owner_digest)
        ),
        added_request_digests=tuple(sorted(added_requests)),
        retained_request_digests=tuple(sorted(retained_requests)),
        latest_observed_call_occurrence_keys=tuple(
            sorted(
                set(stage0.observed_call_occurrence_keys)
                | added_fact_keys[LaunchProjectionOwnerKind.CALL_OCCURRENCE]
            )
        ),
        latest_semantic_access_occurrence_keys=tuple(
            sorted(
                set(stage0.semantic_access_occurrence_keys)
                | added_fact_keys[LaunchProjectionOwnerKind.ACCESS_OCCURRENCE]
            )
        ),
        latest_semantic_effect_occurrence_keys=tuple(
            sorted(
                set(stage0.semantic_effect_occurrence_keys)
                | added_fact_keys[LaunchProjectionOwnerKind.EFFECT_OCCURRENCE]
            )
        ),
    )
    delta.validate_against_stage0(stage0)
    return delta


def _decode_attempt(value: Mapping[str, Any]) -> EntryAttemptKey:
    return EntryAttemptKey(
        tileops_revision=str(value["tileops_revision"]),
        entry_surface_id=str(value["entry_surface_id"]),
        kernel_class=str(value["kernel_class"]),
        specialization_digest=str(value["specialization_digest"]),
    )


def _decode_compiled(value: Mapping[str, Any]) -> CompiledKernelKey:
    attempt = value.get("entry_attempt")
    if not isinstance(attempt, Mapping):
        raise TypeError("Stage-F compiled kernel has no typed entry attempt")
    return CompiledKernelKey(
        entry_attempt=_decode_attempt(attempt),
        primfunc_symbol=str(value["primfunc_symbol"]),
        primfunc_digest=str(value["primfunc_digest"]),
    )


def _decode_request(value: Mapping[str, Any]) -> LoweringRequestKey:
    kernel = value.get("kernel")
    if not isinstance(kernel, Mapping):
        raise TypeError("Stage-F request has no compiled owner")
    return LoweringRequestKey(
        kernel=_decode_compiled(kernel),
        request_contract_id=str(value["request_contract_id"]),
        request_contract_version=str(value["request_contract_version"]),
        request_role=RequestRole(value["request_role"]),
        request_scope=RequestScope(value["request_scope"]),
        subject_selector_kind=SubjectSelectorKind(value["subject_selector_kind"]),
        subject_selector_key=str(value["subject_selector_key"]),
        selector_policy_contract_digest=str(value["selector_policy_contract_digest"]),
        modeling_intent_digest=str(value["modeling_intent_digest"]),
        contract_registry_digest=str(value["contract_registry_digest"]),
    )


def _decode_entry(value: Mapping[str, Any]) -> EntryDispositionRecord:
    attempt = value.get("attempt")
    compiled = value.get("compiled")
    if not isinstance(attempt, Mapping) or not isinstance(compiled, Mapping):
        raise TypeError("Stage-F replacement entry is incomplete")
    return EntryDispositionRecord(
        attempt=_decode_attempt(attempt),
        disposition=EntryDisposition(value["disposition"]),
        adapter_attempted=value["adapter_attempted"],
        compiled=_decode_compiled(compiled),
        diagnostic_code=value.get("diagnostic_code"),
        diagnostic_boundary=value.get("diagnostic_boundary"),
    )


def _decode_owner(value: Mapping[str, Any]) -> SemanticOccurrenceOwnerRecord:
    kernel = value.get("kernel")
    if not isinstance(kernel, Mapping):
        raise TypeError("Stage-F semantic owner has no compiled kernel")
    return SemanticOccurrenceOwnerRecord(
        kernel=_decode_compiled(kernel),
        kind=LaunchProjectionOwnerKind(value["kind"]),
        occurrence_digest=str(value["occurrence_digest"]),
        local_occurrence_id=str(value["local_occurrence_id"]),
        source_occurrence_ids=tuple(value.get("source_occurrence_ids", ())),
    )


def _decode_launch(value: Mapping[str, Any]) -> LaunchCardinalityRecord:
    kernel = value.get("kernel")
    if not isinstance(kernel, Mapping):
        raise TypeError("Stage-F launch has no compiled owner")
    return LaunchCardinalityRecord(
        kernel=_decode_compiled(kernel),
        disposition=LaunchDisposition(value["disposition"]),
        launch_domain_ids=tuple(value.get("launch_domain_ids", ())),
        evidence_digest=str(value["evidence_digest"]),
        review_rule_id=value.get("review_rule_id"),
    )


def _decode_resolution(value: Mapping[str, Any]) -> RequestSubjectResolution:
    request = value.get("request")
    if not isinstance(request, Mapping):
        raise TypeError("Stage-F subject resolution has no request")
    return RequestSubjectResolution(
        request=_decode_request(request),
        status=SubjectResolutionStatus(value["status"]),
        actual_subject_keys=tuple(value.get("actual_subject_keys", ())),
        occurrence_evidence_digests=tuple(value.get("occurrence_evidence_digests", ())),
        actual_subject_digests=tuple(value.get("actual_subject_digests", ())),
        evidence_digest=str(value["evidence_digest"]),
    )


def _decode_projection(value: Mapping[str, Any]) -> LaunchProjectionRecord:
    kernel = value.get("kernel")
    if not isinstance(kernel, Mapping):
        raise TypeError("Stage-F launch projection has no compiled owner")
    return LaunchProjectionRecord(
        owner_kind=LaunchProjectionOwnerKind(value["owner_kind"]),
        owner_digest=str(value["owner_digest"]),
        kernel=_decode_compiled(kernel),
        disposition=LaunchDisposition(value["disposition"]),
        launch_evidence_digest=str(value["launch_evidence_digest"]),
    )


def _decode_membership(value: Mapping[str, Any]) -> StageFRequestSemanticMembership:
    return StageFRequestSemanticMembership(
        request_digest=str(value["request_digest"]),
        call_occurrence_digests=tuple(value.get("call_occurrence_digests", ())),
        access_occurrence_digests=tuple(value.get("access_occurrence_digests", ())),
        effect_occurrence_digests=tuple(value.get("effect_occurrence_digests", ())),
        support_status=str(value["support_status"]),
        evidence_digest=str(value["evidence_digest"]),
    )


def stagef_delta_from_payload(
    payload: Mapping[str, Any], stage0: Stage0Baseline
) -> StageFUniverseDelta:
    """Decode an envelope payload and rerun all Stage-F conservation checks."""

    if payload.get("schema_version") != STAGEF_DELTA_SCHEMA_VERSION:
        raise ValueError("unsupported Stage-F delta schema")
    repairs = []
    for value in payload.get("repairs", ()):
        if not isinstance(value, Mapping):
            raise TypeError("Stage-F repair payload is not a mapping")
        prior = value.get("prior_compiled")
        compiled = value.get("compiled")
        replacement = value.get("replacement_entry")
        request = value.get("product_request")
        membership = value.get("request_membership")
        if (
            not isinstance(compiled, Mapping)
            or not isinstance(request, Mapping)
            or not isinstance(membership, Mapping)
        ):
            raise TypeError("Stage-F repair lacks compiled/request identity")
        facts = []
        for fact in value.get("semantic_facts", ()):
            if not isinstance(fact, Mapping) or not isinstance(
                fact.get("owner"), Mapping
            ):
                raise TypeError("Stage-F semantic fact payload is malformed")
            facts.append(
                StageFSemanticFact(
                    owner=_decode_owner(fact["owner"]),
                    canonical_payload=str(fact["canonical_payload"]),
                    payload_digest=str(fact["payload_digest"]),
                )
            )
        repairs.append(
            StageFRepairRecord(
                failure_digest=str(value["failure_digest"]),
                capture_record_digest=str(value["capture_record_digest"]),
                repair_kind=StageFRepairKind(value["repair_kind"]),
                prior_compiled=(
                    _decode_compiled(prior) if isinstance(prior, Mapping) else None
                ),
                compiled=_decode_compiled(compiled),
                replacement_entry=(
                    _decode_entry(replacement)
                    if isinstance(replacement, Mapping)
                    else None
                ),
                entry_id=str(value["entry_id"]),
                concrete_specialization_id=str(value["concrete_specialization_id"]),
                frozen_specialization_payload=str(
                    value["frozen_specialization_payload"]
                ),
                frozen_specialization_digest=str(value["frozen_specialization_digest"]),
                catalog_candidate_payload=str(value["catalog_candidate_payload"]),
                catalog_candidate_digest=str(value["catalog_candidate_digest"]),
                entry_resolution_payload=str(value["entry_resolution_payload"]),
                entry_resolution_digest=str(value["entry_resolution_digest"]),
                product_request=_decode_request(request),
                semantic_universe_payload=str(value["semantic_universe_payload"]),
                semantic_universe_digest=str(value["semantic_universe_digest"]),
                semantic_access_audit_payload=str(
                    value["semantic_access_audit_payload"]
                ),
                semantic_access_audit_digest=str(value["semantic_access_audit_digest"]),
                overall_status=str(value["overall_status"]),
                semantic_facts=tuple(facts),
                request_membership=_decode_membership(membership),
            )
        )
    delta = StageFUniverseDelta(
        source_stage0_payload_digest=str(payload["source_stage0_payload_digest"]),
        entry_provider_authority_payload=str(
            payload["entry_provider_authority_payload"]
        ),
        entry_provider_authority_digest=str(payload["entry_provider_authority_digest"]),
        capture_identity_projection_payload=str(
            payload["capture_identity_projection_payload"]
        ),
        capture_identity_projection_digest=str(
            payload["capture_identity_projection_digest"]
        ),
        launch_projector_id=str(payload["launch_projector_id"]),
        launch_projector_version=str(payload["launch_projector_version"]),
        occurrence_projector_id=str(payload["occurrence_projector_id"]),
        occurrence_projector_version=str(payload["occurrence_projector_version"]),
        call_registry_projector_id=str(payload["call_registry_projector_id"]),
        call_registry_projector_version=str(payload["call_registry_projector_version"]),
        call_registry_snapshot_digest=str(payload["call_registry_snapshot_digest"]),
        source_file_digests=tuple(
            (str(item[0]), str(item[1]))
            for item in payload.get("source_file_digests", ())
        ),
        repairs=tuple(repairs),
        added_launches=tuple(
            _decode_launch(item)
            for item in payload.get("added_launches", ())
            if isinstance(item, Mapping)
        ),
        added_subject_resolutions=tuple(
            _decode_resolution(item)
            for item in payload.get("added_subject_resolutions", ())
            if isinstance(item, Mapping)
        ),
        added_launch_projections=tuple(
            _decode_projection(item)
            for item in payload.get("added_launch_projections", ())
            if isinstance(item, Mapping)
        ),
        added_request_digests=tuple(payload.get("added_request_digests", ())),
        retained_request_digests=tuple(payload.get("retained_request_digests", ())),
        latest_observed_call_occurrence_keys=tuple(
            payload.get("latest_observed_call_occurrence_keys", ())
        ),
        latest_semantic_access_occurrence_keys=tuple(
            payload.get("latest_semantic_access_occurrence_keys", ())
        ),
        latest_semantic_effect_occurrence_keys=tuple(
            payload.get("latest_semantic_effect_occurrence_keys", ())
        ),
    )
    delta.validate_against_stage0(stage0)
    if delta.to_payload() != dict(payload):
        raise ValueError("Stage-F payload contains stale or non-canonical fields")
    return delta


__all__ = [
    "STAGEF_CALL_REGISTRY_PROJECTOR_ID",
    "STAGEF_CALL_REGISTRY_PROJECTOR_VERSION",
    "STAGEF_CAPTURE_PROJECTION_SCHEMA_VERSION",
    "STAGEF_CAPTURE_SCHEMA_VERSION",
    "STAGEF_DELTA_SCHEMA_VERSION",
    "STAGEF_LAUNCH_PROJECTOR_VERSION",
    "STAGEF_OCCURRENCE_PROJECTOR_ID",
    "STAGEF_OCCURRENCE_PROJECTOR_VERSION",
    "STAGEF_REQUIRED_PRODUCER_PATHS",
    "StageFRepairKind",
    "StageFRepairRecord",
    "StageFRequestSemanticMembership",
    "StageFSemanticFact",
    "StageFUniverseDelta",
    "build_stagef_delta",
    "stagef_call_registry_snapshot_digest",
    "stagef_capture_contract_projection",
    "stagef_delta_from_payload",
    "without_process_local_stable_ids",
]
