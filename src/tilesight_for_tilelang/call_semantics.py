"""Versioned semantic overlay for canonical TIR/TileLang call occurrences.

The semantic extractor records every call, including calls whose effect was
opaque when the upstream evidence was frozen.  This module resolves that
frozen call universe without rewriting extractor history.  Descriptors own
only semantic meaning and a canonical Work category; component and cost
selection remain downstream responsibilities.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

from .call_match_catalog import CALL_MATCH_CONTEXT_PAYLOADS
from .contracts import content_digest
from .coverage_contracts import CompiledKernelKey
from .semantic_callees import call_surfaces, canonical_effect_set
from .vnext_schema import CallEffect

CALL_SEMANTIC_REGISTRY_SCHEMA_VERSION = "tilelang-call-semantics/v1"
CALL_MATCHER_ID = "tilesight_for_tilelang.call_semantics.exact_identity"
CALL_MATCHER_VERSION = "1"
CALL_EFFECT_PROJECTOR_ID = "tilesight_for_tilelang.call_semantics.effects"
CALL_EFFECT_PROJECTOR_VERSION = "1"
CALL_HISTOGRAM_PROJECTOR_ID = "tilesight_for_tilelang.call_semantics.histogram"
CALL_HISTOGRAM_PROJECTOR_VERSION = "1"
CALL_RESULT_PROJECTOR_ID = "tilesight_for_tilelang.call_semantics.result"
CALL_RESULT_PROJECTOR_VERSION = "1"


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
_CALL_SEMANTIC_TEST_SYMBOLS = tuple(
    sorted(
        {
            "tests.test_call_semantics_stageb.CallSemanticRegistryStageBTests",
            "tests.test_coverage_stageb_contracts.CoverageStageBContractTests",
        }
    )
)


@dataclass(frozen=True)
class CallGuardStep:
    control_fact_id: str
    arm_region_id: str
    predicate_outcome: str

    def __post_init__(self) -> None:
        _require_text("control_fact_id", self.control_fact_id)
        _require_text("arm_region_id", self.arm_region_id)
        if self.predicate_outcome not in {"true", "false", "case"}:
            raise ValueError("call guard predicate outcome is invalid")


@dataclass(frozen=True)
class CallAlternativeKey:
    kernel: CompiledKernelKey
    owner_fact_id: str
    owner_kind: str
    guard_path: tuple[CallGuardStep, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.kernel, CompiledKernelKey):
            raise TypeError("call alternative requires a compiled kernel")
        _require_text("owner_fact_id", self.owner_fact_id)
        if self.owner_kind not in {"operation", "control", "call_local"}:
            raise ValueError("call alternative owner kind is invalid")
        if any(not isinstance(item, CallGuardStep) for item in self.guard_path):
            raise TypeError("call alternative guard path is not typed")
        control_ids = tuple(item.control_fact_id for item in self.guard_path)
        if len(control_ids) != len(set(control_ids)):
            raise ValueError("call alternative repeats a control guard")

    @property
    def digest(self) -> str:
        return content_digest(_wire(asdict(self)))


@dataclass(frozen=True)
class GuardedCallOccurrenceKey:
    kernel: CompiledKernelKey
    semantic_call_id: str
    alternative_key: CallAlternativeKey

    def __post_init__(self) -> None:
        if not isinstance(self.kernel, CompiledKernelKey):
            raise TypeError("guarded call requires a compiled kernel")
        if self.alternative_key.kernel != self.kernel:
            raise ValueError("guarded call and alternative owners disagree")
        _require_text("semantic_call_id", self.semantic_call_id)

    @property
    def digest(self) -> str:
        return content_digest(_wire(asdict(self)))


class CallSemanticRegistry:
    """Order-independent, ambiguity-detecting descriptor registry."""

    def __init__(self, descriptors: Sequence[CallSemanticDescriptor]) -> None:
        self._descriptors = tuple(
            sorted(descriptors, key=lambda item: (item.surface_id, item.digest))
        )
        ids = tuple(item.surface_id for item in self._descriptors)
        if len(ids) != len(set(ids)):
            raise ValueError("call semantic registry repeats a surface ID")
        self._maintenance_impacts = tuple(
            self._maintenance_impact(item) for item in self._descriptors
        )

    @staticmethod
    def _maintenance_impact(
        descriptor: CallSemanticDescriptor,
    ) -> CallSemanticMaintenanceImpact:
        from .lowering.components import builtin_work_component_registry
        if descriptor.work_kind is None:
            components: tuple[str, ...] = ()
            calibrations: tuple[str, ...] = ()
            work_kinds: tuple[str, ...] = ()
            status = "unbound"
            unresolved = "CALL_TRUE_EXTERN_HAS_NO_WORK"
        else:
            work_kinds = (descriptor.work_kind,)
            candidates = tuple(
                item
                for item in builtin_work_component_registry().descriptors()
                if item.accepted_kind == descriptor.work_kind
                and (
                    descriptor.work_kind != "pointwise"
                    or dict(item.required_attr_values).get("tl.work.has_sfu")
                    == (descriptor.operation_category == "sfu")
                )
            )
            components = tuple(sorted(item.component_id for item in candidates))
            calibration_kinds = {
                item.calibration_model_kind for item in candidates
            }
            if len(calibration_kinds) > 1:
                raise ValueError(
                    "call impact candidates disagree on calibration contract: "
                    f"{descriptor.surface_id}"
                )
            model_kind = next(iter(calibration_kinds), None)
            calibrations = () if model_kind is None else (model_kind,)
            if components and model_kind is not None:
                status = "bound"
                unresolved = None
            elif components:
                status = "unbound"
                unresolved = "CALIBRATION_CONTRACT_NOT_REGISTERED"
            else:
                status = "unbound"
                unresolved = "WORK_COMPONENT_NOT_REGISTERED"
        return CallSemanticMaintenanceImpact(
            surface_id=descriptor.surface_id,
            descriptor_digest=descriptor.digest,
            work_kinds=work_kinds,
            component_schema_ids=tuple(sorted(components)),
            calibration_contract_ids=tuple(sorted(calibrations)),
            binding_status=status,
            unresolved_reason_code=unresolved,
            test_symbols=_CALL_SEMANTIC_TEST_SYMBOLS,
        )

    @property
    def descriptors(self) -> tuple[CallSemanticDescriptor, ...]:
        return self._descriptors

    @property
    def maintenance_impacts(self) -> tuple[CallSemanticMaintenanceImpact, ...]:
        return self._maintenance_impacts

    def impact_for_surface(self, surface_id: str) -> CallSemanticMaintenanceImpact:
        matches = tuple(
            item for item in self._maintenance_impacts if item.surface_id == surface_id
        )
        if len(matches) != 1:
            raise KeyError(surface_id)
        return matches[0]

    def matches(
        self,
        operator_identity: str,
        external_callee: str | None,
        match_context: Mapping[str, Any],
    ) -> tuple[CallSemanticDescriptor, ...]:
        context_payload = _canonical_json(match_context)
        return tuple(
            item
            for item in self.identity_matches(operator_identity, external_callee)
            if context_payload in item.accepted_match_context_payloads
        )

    def identity_matches(
        self, operator_identity: str, external_callee: str | None
    ) -> tuple[CallSemanticDescriptor, ...]:
        return tuple(
            item
            for item in self._descriptors
            if item.operator_identity == operator_identity
            and item.external_callee == external_callee
        )

    def resolve(
        self,
        call: Mapping[str, Any],
        *,
        match_context: Mapping[str, Any],
        source_occurrence_digest: str | None = None,
    ) -> ResolvedCallSemantic | None:
        operator = call.get("operator_identity")
        callee = call.get("callee_identity")
        if type(operator) is not str or type(callee) is not str:
            raise TypeError("call occurrence has no canonical operator/callee identity")
        external = callee if callee != operator else None
        if match_context.get("schema_version") != "tilelang-call-match-context/v1":
            raise ValueError("call resolution requires a canonical match context")
        matches = self.matches(operator, external, match_context)
        if not matches:
            return None
        if len(matches) != 1:
            raise ValueError("DAG_CALL_SEMANTIC_AMBIGUOUS")
        descriptor = matches[0]
        if call.get("resolution") == "exact":
            if (
                call.get("call_surface_id") != descriptor.surface_id
                or tuple(call.get("effect_set", ())) != descriptor.effect_set
            ):
                raise ValueError("exact source call contradicts its descriptor")
        elif call.get("resolution") != "opaque" or call.get("effect_set") != ["opaque"]:
            raise ValueError("source call has an invalid resolution/effect contract")
        source_digest = source_occurrence_digest or content_digest(
            canonical_call_identity_payload(call)
        )
        _require_digest("source_occurrence_digest", source_digest)
        normalized = canonical_call_identity_payload(call)
        normalized.update(
            {
                "call_surface_id": descriptor.surface_id,
                "effect_set": list(descriptor.effect_set),
                "resolution": "exact",
            }
        )
        normalized_digest = content_digest(normalized)
        histogram = (
            ()
            if descriptor.operation_category is None
            else ((descriptor.operation_category, 1),)
        )
        return ResolvedCallSemantic(
            source_occurrence_digest=source_digest,
            descriptor_id=descriptor.surface_id,
            descriptor_version=descriptor.descriptor_version,
            descriptor_digest=descriptor.digest,
            match_context_digest=content_digest(match_context),
            semantic_disposition=descriptor.semantic_disposition,
            normalized_call_payload=tuple(sorted(normalized.items())),
            normalized_call_digest=normalized_digest,
            result_semantics_id=descriptor.result_semantics_id,
            semantic_kind=descriptor.semantic_kind,
            work_kind=descriptor.work_kind,
            operation_histogram=histogram,
        )

    def snapshot_payload(self) -> dict[str, Any]:
        payload = {
            "schema_version": CALL_SEMANTIC_REGISTRY_SCHEMA_VERSION,
            "matcher_id": CALL_MATCHER_ID,
            "matcher_version": CALL_MATCHER_VERSION,
            "effect_projector_id": CALL_EFFECT_PROJECTOR_ID,
            "effect_projector_version": CALL_EFFECT_PROJECTOR_VERSION,
            "result_projector_id": CALL_RESULT_PROJECTOR_ID,
            "result_projector_version": CALL_RESULT_PROJECTOR_VERSION,
            "histogram_projector_id": CALL_HISTOGRAM_PROJECTOR_ID,
            "histogram_projector_version": CALL_HISTOGRAM_PROJECTOR_VERSION,
            "descriptors": [_wire(asdict(item)) for item in self._descriptors],
            "maintenance_impacts": [
                _wire(asdict(item)) for item in self._maintenance_impacts
            ],
        }
        payload["snapshot_digest"] = content_digest(payload)
        return payload

    def extern_boundary_catalog_payload(self) -> dict[str, Any]:
        registry = self.snapshot_payload()
        entries = []
        for descriptor in self._descriptors:
            review = descriptor.extern_boundary_review
            if review is None:
                continue
            entries.append(
                {
                    "descriptor_id": descriptor.surface_id,
                    "descriptor_version": descriptor.descriptor_version,
                    "descriptor_digest": descriptor.digest,
                    "review": _wire(asdict(review)),
                }
            )
        payload = {
            "schema_version": "tilelang-extern-support-boundary/v1",
            "source_registry_snapshot_digest": registry["snapshot_digest"],
            "entries": entries,
        }
        payload["catalog_digest"] = content_digest(payload)
        return payload

    def require_exact_extern_boundary_catalog(self, payload: Mapping[str, Any]) -> None:
        if dict(payload) != self.extern_boundary_catalog_payload():
            raise ValueError(
                "extern support-boundary catalog is not the registry projection"
            )

    @property
    def reviewed_extern_descriptor_ids(self) -> frozenset[str]:
        return frozenset(
            item.surface_id
            for item in self._descriptors
            if item.extern_boundary_review is not None
        )


def canonical_call_identity_payload(call: Mapping[str, Any]) -> dict[str, Any]:
    """Project a full or compact semantic call to the frozen occurrence shape."""

    required = {
        "id",
        "occurrence_ids",
        "call_surface_id",
        "operator_identity",
        "callee_identity",
        "effect_set",
        "resolution",
    }
    missing = required - set(call)
    if missing:
        raise ValueError(
            f"call occurrence is missing identity fields: {sorted(missing)}"
        )
    return {
        "id": call["id"],
        "occurrence_ids": list(call["occurrence_ids"]),
        "call_surface_id": call["call_surface_id"],
        "operator_identity": call["operator_identity"],
        "callee_identity": call["callee_identity"],
        "effect_set": list(call["effect_set"]),
        "resolution": call["resolution"],
    }


def _require_text(label: str, value: Any) -> None:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{label} must be a normalized non-empty string")


def _canonical_json(value: Mapping[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _require_digest(label: str, value: Any) -> None:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")


def _require_unique_text(label: str, values: tuple[str, ...]) -> None:
    if not values or len(values) != len(set(values)):
        raise ValueError(f"{label} must be non-empty and unique")
    for value in values:
        _require_text(label, value)


def _wire(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _wire(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_wire(item) for item in value]
    return value


def _disposition_for_effects(
    effects: tuple[CallEffect, ...],
) -> CallSemanticDisposition:
    if "atomic" in effects:
        return CallSemanticDisposition.ATOMIC
    if "sync" in effects:
        return CallSemanticDisposition.SYNCHRONIZATION
    if "control" in effects:
        return CallSemanticDisposition.CONTROL
    return CallSemanticDisposition.MODELED


def _category_for_effects(effects: tuple[CallEffect, ...]) -> tuple[str, str, str]:
    if "atomic" in effects:
        return "atomic", "atomic", "memory_effect"
    if "sync" in effects:
        return "synchronization", "synchronization", "token_or_value"
    if "control" in effects:
        return "control", "control", "token"
    if "sfu" in effects:
        return "pointwise", "sfu", "value"
    if "conversion" in effects:
        return "pointwise", "conversion", "value"
    if "memory_read" in effects or "memory_write" in effects:
        return "transfer", "memory_transfer", "memory_effect"
    return "pointwise", "arithmetic", "value"


def _descriptor(
    surface_id: str,
    operator: str,
    effects: tuple[CallEffect, ...],
    *,
    external_callee: str | None = None,
    semantic_opcode: str | None = None,
    semantic_kind: str | None = None,
    work_kind: str | None = None,
    operation_category: str | None = None,
    result_semantics_id: str | None = None,
) -> CallSemanticDescriptor:
    default_work, default_category, default_result = _category_for_effects(effects)
    return CallSemanticDescriptor(
        surface_id=surface_id,
        descriptor_version="1",
        registry_schema_version=CALL_SEMANTIC_REGISTRY_SCHEMA_VERSION,
        operator_identity=operator,
        external_callee=external_callee,
        matcher_id=CALL_MATCHER_ID,
        matcher_version=CALL_MATCHER_VERSION,
        signature_policy_id="tir.call.signature.current.v1",
        argument_role_policy_id="tir.call.arguments.authoritative.v1",
        result_use_policy_id="semantic.expression.result-use.v1",
        accepted_match_context_payloads=CALL_MATCH_CONTEXT_PAYLOADS.get(surface_id, ()),
        effect_projector_id=CALL_EFFECT_PROJECTOR_ID,
        effect_projector_version=CALL_EFFECT_PROJECTOR_VERSION,
        result_semantics_id=result_semantics_id or default_result,
        result_semantics_version="1",
        operation_histogram_projector_id=CALL_HISTOGRAM_PROJECTOR_ID,
        operation_histogram_projector_version=CALL_HISTOGRAM_PROJECTOR_VERSION,
        semantic_disposition=_disposition_for_effects(effects),
        effect_set=effects,
        semantic_kind=semantic_kind or default_work,
        work_kind=work_kind or default_work,
        operation_category=operation_category or default_category,
        semantic_opcode=semantic_opcode,
    )


def _surface_descriptor(value: Any) -> CallSemanticDescriptor:
    return _descriptor(
        value.surface_id,
        value.operator,
        value.effect_set,
        external_callee=value.external_callee,
        semantic_opcode=value.semantic_opcode,
        semantic_kind=value.semantic_kind,
        work_kind=value.work_kind,
        operation_category=value.operation_category,
        result_semantics_id=value.result_semantics_id,
    )


DEFAULT_CALL_SEMANTIC_REGISTRY = CallSemanticRegistry(
    tuple(_surface_descriptor(item) for item in call_surfaces())
)


__all__ = [
    "CALL_SEMANTIC_REGISTRY_SCHEMA_VERSION",
    "DEFAULT_CALL_SEMANTIC_REGISTRY",
    "CallAlternativeKey",
    "CallGuardStep",
    "CallSemanticDescriptor",
    "CallSemanticDisposition",
    "CallSemanticMaintenanceImpact",
    "CallSemanticRegistry",
    "ExternBoundaryReview",
    "GuardedCallOccurrenceKey",
    "ResolvedCallSemantic",
    "canonical_call_identity_payload",
]
