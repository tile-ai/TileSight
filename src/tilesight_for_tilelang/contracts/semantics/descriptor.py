"""Canonical contracts semantics descriptor definitions."""
from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from enum import Enum
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.schema.semantic import CallEffect
from tilesight_for_tilelang.contracts.semantics.common import CALL_EFFECT_PROJECTOR_ID
from tilesight_for_tilelang.contracts.semantics.common import CALL_EFFECT_PROJECTOR_VERSION
from tilesight_for_tilelang.contracts.semantics.common import CALL_HISTOGRAM_PROJECTOR_ID
from tilesight_for_tilelang.contracts.semantics.common import CALL_HISTOGRAM_PROJECTOR_VERSION
from tilesight_for_tilelang.contracts.semantics.common import CALL_MATCHER_ID
from tilesight_for_tilelang.contracts.semantics.common import CALL_MATCHER_VERSION
from tilesight_for_tilelang.contracts.semantics.common import CALL_SEMANTIC_REGISTRY_SCHEMA_VERSION
from tilesight_for_tilelang.contracts.semantics.common import _canonical_json
from tilesight_for_tilelang.contracts.semantics.common import _require_digest
from tilesight_for_tilelang.contracts.semantics.common import _require_text
from tilesight_for_tilelang.contracts.semantics.common import _require_unique_text
from tilesight_for_tilelang.contracts.semantics.common import _wire
from tilesight_for_tilelang.contracts.semantics.effects import canonical_effect_set
from typing import Any
import json


class CallSemanticDisposition(str, Enum):
    MODELED = "modeled"
    CONTROL = "control"
    SYNCHRONIZATION = "synchronization"
    ATOMIC = "atomic"
    TRUE_EXTERN_UNSUPPORTED = "true_extern_unsupported"


@dataclass(frozen=True)
class ExternBoundaryReview:
    contract_id: str
    contract_version: str
    abi_signature_digest: str
    effect_boundary_digest: str
    unsupported_reason_code: str
    review_evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        for label, value in (
            ("contract_id", self.contract_id),
            ("contract_version", self.contract_version),
            ("unsupported_reason_code", self.unsupported_reason_code),
        ):
            _require_text(label, value)
        _require_digest("abi_signature_digest", self.abi_signature_digest)
        _require_digest("effect_boundary_digest", self.effect_boundary_digest)
        _require_unique_text("review_evidence_ids", self.review_evidence_ids)


@dataclass(frozen=True)
class CallSemanticDescriptor:
    surface_id: str
    descriptor_version: str
    registry_schema_version: str
    operator_identity: str
    external_callee: str | None
    matcher_id: str
    matcher_version: str
    signature_policy_id: str
    argument_role_policy_id: str
    result_use_policy_id: str
    accepted_match_context_payloads: tuple[str, ...]
    effect_projector_id: str
    effect_projector_version: str
    result_semantics_id: str
    result_semantics_version: str
    operation_histogram_projector_id: str | None
    operation_histogram_projector_version: str | None
    semantic_disposition: CallSemanticDisposition
    effect_set: tuple[CallEffect, ...]
    semantic_kind: str
    work_kind: str | None
    operation_category: str | None
    semantic_opcode: str | None = None
    extern_boundary_review: ExternBoundaryReview | None = None

    def __post_init__(self) -> None:
        for label, value in (
            ("surface_id", self.surface_id),
            ("descriptor_version", self.descriptor_version),
            ("registry_schema_version", self.registry_schema_version),
            ("operator_identity", self.operator_identity),
            ("matcher_id", self.matcher_id),
            ("matcher_version", self.matcher_version),
            ("signature_policy_id", self.signature_policy_id),
            ("argument_role_policy_id", self.argument_role_policy_id),
            ("result_use_policy_id", self.result_use_policy_id),
            ("effect_projector_id", self.effect_projector_id),
            ("effect_projector_version", self.effect_projector_version),
            ("result_semantics_id", self.result_semantics_id),
            ("result_semantics_version", self.result_semantics_version),
            ("semantic_kind", self.semantic_kind),
        ):
            _require_text(label, value)
        if self.registry_schema_version != CALL_SEMANTIC_REGISTRY_SCHEMA_VERSION:
            raise ValueError("call descriptor uses a foreign registry schema")
        if (self.matcher_id, self.matcher_version) != (
            CALL_MATCHER_ID,
            CALL_MATCHER_VERSION,
        ):
            raise ValueError("call descriptor uses an unsupported matcher")
        if (self.effect_projector_id, self.effect_projector_version) != (
            CALL_EFFECT_PROJECTOR_ID,
            CALL_EFFECT_PROJECTOR_VERSION,
        ):
            raise ValueError("call descriptor uses an unsupported effect projector")
        if self.external_callee is not None:
            _require_text("external_callee", self.external_callee)
        if tuple(
            sorted(self.accepted_match_context_payloads)
        ) != self.accepted_match_context_payloads or len(
            self.accepted_match_context_payloads
        ) != len(set(self.accepted_match_context_payloads)):
            raise ValueError("call match contexts must be sorted and unique")
        for payload_text in self.accepted_match_context_payloads:
            context = json.loads(payload_text)
            if (
                not isinstance(context, dict)
                or context.get("schema_version") != "tilelang-call-match-context/v1"
                or _canonical_json(context) != payload_text
            ):
                raise ValueError("call descriptor has a non-canonical match context")
        if self.effect_set != canonical_effect_set(*self.effect_set):
            raise ValueError("call descriptor effects are not canonical")
        unsupported = (
            self.semantic_disposition is CallSemanticDisposition.TRUE_EXTERN_UNSUPPORTED
        )
        if unsupported != (self.extern_boundary_review is not None):
            raise ValueError(
                "extern boundary review is required exactly for reviewed externs"
            )
        if unsupported:
            if self.work_kind is not None or self.operation_category is not None:
                raise ValueError("reviewed externs cannot claim canonical Work")
        else:
            _require_text("work_kind", self.work_kind)
            _require_text("operation_category", self.operation_category)
        histogram_pair = (
            self.operation_histogram_projector_id,
            self.operation_histogram_projector_version,
        )
        if (histogram_pair[0] is None) != (histogram_pair[1] is None):
            raise ValueError("histogram projector ID/version must be present together")
        if not unsupported and histogram_pair[0] is None:
            raise ValueError("modeled call descriptors require a histogram projector")
        if histogram_pair[0] is not None and histogram_pair != (
            CALL_HISTOGRAM_PROJECTOR_ID,
            CALL_HISTOGRAM_PROJECTOR_VERSION,
        ):
            raise ValueError("call descriptor uses an unsupported histogram projector")

    @property
    def key(self) -> tuple[str, str | None]:
        return self.operator_identity, self.external_callee

    @property
    def digest(self) -> str:
        return content_digest(_wire(asdict(self)))

    @property
    def accepted_match_context_digests(self) -> tuple[str, ...]:
        return tuple(
            content_digest(json.loads(item))
            for item in self.accepted_match_context_payloads
        )


@dataclass(frozen=True)
class ResolvedCallSemantic:
    source_occurrence_digest: str
    descriptor_id: str
    descriptor_version: str
    descriptor_digest: str
    match_context_digest: str
    semantic_disposition: CallSemanticDisposition
    normalized_call_payload: tuple[tuple[str, Any], ...]
    normalized_call_digest: str
    result_semantics_id: str
    semantic_kind: str
    work_kind: str | None
    operation_histogram: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        _require_digest("source_occurrence_digest", self.source_occurrence_digest)
        _require_text("descriptor_id", self.descriptor_id)
        _require_text("descriptor_version", self.descriptor_version)
        _require_digest("descriptor_digest", self.descriptor_digest)
        _require_digest("match_context_digest", self.match_context_digest)
        _require_digest("normalized_call_digest", self.normalized_call_digest)
        _require_text("result_semantics_id", self.result_semantics_id)
        _require_text("semantic_kind", self.semantic_kind)
        if self.semantic_disposition is CallSemanticDisposition.TRUE_EXTERN_UNSUPPORTED:
            if self.work_kind is not None or self.operation_histogram:
                raise ValueError("reviewed extern resolution cannot claim Work")
        else:
            _require_text("work_kind", self.work_kind)
            if len(self.operation_histogram) != 1:
                raise ValueError("modeled call requires one canonical histogram entry")
            category, count = self.operation_histogram[0]
            _require_text("operation histogram category", category)
            if count != 1:
                raise ValueError("call-local histogram count must be one")
        payload = dict(self.normalized_call_payload)
        if content_digest(payload) != self.normalized_call_digest:
            raise ValueError("normalized call digest is stale")
        if payload.get("call_surface_id") != self.descriptor_id:
            raise ValueError("normalized call surface disagrees with descriptor")
        if payload.get("resolution") != "exact":
            raise ValueError("normalized modeled calls must resolve exactly")

    @property
    def digest(self) -> str:
        return content_digest(_wire(asdict(self)))


@dataclass(frozen=True)
class CallSemanticMaintenanceImpact:
    """Non-routing reverse trace for one reviewed call surface."""

    surface_id: str
    descriptor_digest: str
    work_kinds: tuple[str, ...]
    component_schema_ids: tuple[str, ...]
    calibration_contract_ids: tuple[str, ...]
    binding_status: str
    unresolved_reason_code: str | None
    test_symbols: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_text("surface_id", self.surface_id)
        _require_digest("descriptor_digest", self.descriptor_digest)
        for label, values in (
            ("work_kinds", self.work_kinds),
            ("component_schema_ids", self.component_schema_ids),
            ("calibration_contract_ids", self.calibration_contract_ids),
            ("test_symbols", self.test_symbols),
        ):
            if tuple(sorted(values)) != values or len(values) != len(set(values)):
                raise ValueError(f"{label} must be sorted and unique")
            for value in values:
                _require_text(label, value)
        if not self.test_symbols:
            raise ValueError("call maintenance impact requires permanent tests")
        if self.binding_status not in {"bound", "unbound"}:
            raise ValueError("call maintenance binding status is invalid")
        if self.binding_status == "bound":
            if (
                not self.work_kinds
                or not self.component_schema_ids
                or not self.calibration_contract_ids
                or self.unresolved_reason_code is not None
            ):
                raise ValueError("bound call impact has an incomplete chain")
        elif type(self.unresolved_reason_code) is not str:
            raise ValueError("unbound call impact must expose one typed gap")
        elif self.unresolved_reason_code == "WORK_COMPONENT_NOT_REGISTERED":
            if self.component_schema_ids or self.calibration_contract_ids:
                raise ValueError("missing-component impact cannot claim downstream binding")
        elif self.unresolved_reason_code == "CALIBRATION_CONTRACT_NOT_REGISTERED":
            if not self.component_schema_ids or self.calibration_contract_ids:
                raise ValueError(
                    "missing-calibration impact must retain its real component binding"
                )
        elif self.unresolved_reason_code == "CALL_TRUE_EXTERN_HAS_NO_WORK":
            if self.work_kinds or self.component_schema_ids or self.calibration_contract_ids:
                raise ValueError("true-extern impact cannot claim a Work chain")
        else:
            raise ValueError("call maintenance impact uses an unknown gap reason")
